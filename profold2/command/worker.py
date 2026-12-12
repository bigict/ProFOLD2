"""Wrap distibuted env
"""
import os
import functools
import logging
from logging.handlers import QueueHandler, QueueListener
import re
import resource
import time

import torch
import torch.multiprocessing as mp
from torch import nn

from profold2.model import accelerator, commons, AlphaFold2
from profold2.utils import env, exists, version_cmp


class _WorkerLogRecordFactory(object):
  """Preprocess tensor args before creating a LogRecord
  """
  def __init__(self, record_factory):
    self.record_factory = record_factory

  def __call__(
      self, name, level, fn, lno, msg, args, exc_info, func=None, sinfo=None, **kwargs
  ):
    def _tensor_to_list(x):
      if isinstance(x, torch.Tensor):
        if len(x.shape) > 1 or (len(x.shape) == 1 and x.shape[0] != 1):
          return x.tolist()
        return x.item()
      return x

    if exists(args):
      args = tuple(map(_tensor_to_list, args))
    return self.record_factory(
        name, level, fn, lno, msg, args, exc_info, func=func, sinfo=sinfo, **kwargs
    )


class _WorkerLogFilter(logging.Filter):
  def __init__(self, rank=-1):
    super().__init__()
    self._rank = rank

  def filter(self, record):
    if self._rank != -1:
      record.msg = f'Rank {self._rank} | {record.msg}'
    return True


class _WorkerLogging(object):
  """Initialize distibuted logger
  """
  def __init__(self, work_fn, args):  # pylint: disable=redefined-outer-name
    # logging
    os.makedirs(args.prefix, exist_ok=True)

    local_rank = f'-{args.local_rank}' if exists(args.local_rank) else ''
    handlers = [
        logging.StreamHandler(),
        logging.FileHandler(
            os.path.join(
                args.prefix, f'{work_fn.__name__}_{args.node_rank}{local_rank}.log'
            )
        )
    ]

    level = logging.DEBUG if args.verbose else logging.INFO
    fmt = '%(asctime)-15s [%(levelname)s] (%(filename)s:%(lineno)d) %(message)s'

    logging.basicConfig(format=fmt, level=level, handlers=handlers)

    if exists(args.nnodes):
      self.queue = mp.Queue(-1)
      self.listener = QueueListener(self.queue, *handlers, respect_handler_level=True)
    else:
      self.queue = None
      self.listener = None

  def start(self):
    if exists(self.listener):
      self.listener.start()

  def stop(self):
    if exists(self.listener):
      self.listener.stop()


class WorkerModel(object):
  """Wrap distibuted model
  """
  def __init__(self, xpu, args):  # pylint: disable=redefined-outer-name
    self.xpu = xpu
    self.args = args

  def is_master(self):
    return self.xpu.is_master()

  def device(self):
    return self.xpu.device

  def hook(self, model):
    def _load_state_dict_pre_hook(module, state_dict, *args, **kwargs):  # FIX: pytorch 2.5+
      del module, args, kwargs
      key_modifier_list = [
          ('(.*)impl.token_emb.(.*)', '\\1impl.embedder.to_single_emb.\\2'),
          ('(.*)impl.to_pairwise_repr.(.*)', '\\1impl.embedder.to_pairwise_emb.\\2')
      ]
      key_modifier_list = [
          functools.partial(re.sub, pattern, repl)
          for pattern, repl in key_modifier_list
      ]
      key_list_new = {}
      for key in state_dict.keys():
        key_new = key
        for key_modifier in key_modifier_list:
          key_new = key_modifier(key_new)
        if key_new != key:
          logging.warning('load_state_dict_pre_hook: from <%s> to <%s>', key, key_new)
          key_list_new[key] = key_new
      if key_list_new:
        for key, key_new in key_list_new.items():
          state_dict[key_new] = state_dict[key]
          del state_dict[key]

    if hasattr(model, 'register_load_state_dict_pre_hook'):
      register_hook = model.register_load_state_dict_pre_hook
    else:
      register_hook = model._register_load_state_dict_pre_hook  # pylint: disable=protected-access
      _load_state_dict_pre_hook = functools.partial(_load_state_dict_pre_hook, model)
    return register_hook(_load_state_dict_pre_hook)

  def wrap(self, params_requires_grad=None, warmup_fn=None, **kwargs):
    model = AlphaFold2(**kwargs)

    # NOTE: must freeze before DistributedDataParallel. The Reducer captures
    # requires_grad params at construction and never unregisters their hooks,
    # so freezing afterwards leaves buckets that can never complete.
    if exists(params_requires_grad):
      pattern = re.compile(params_requires_grad)
      for name, param in model.named_parameters():
        param.requires_grad = bool(pattern.match(name))
        if param.requires_grad:
          logging.info('params_requires_grad: name=%s', name)

    if self.xpu.is_available():
      model.to(self.xpu.device)

      # Precompile inductor graphs on the raw (pre-DDP) model BEFORE wrapping:
      # the first real backward would otherwise lazily compile the backward
      # graph inside a NCCL collective, and triton CachingAutotuner's
      # unconditional cuda.synchronize deadlocks with the in-flight allreduce.
      # Running here (no DDP hooks / no NCCL) lets compile finish safely; also
      # avoids the static_graph first-backward-must-sync constraint.
      if exists(warmup_fn):
        warmup_fn(model)

      logging.info('wrap model with nn.parallel.DistributedDataParallel class')
      model = nn.parallel.DistributedDataParallel(
          model,
          device_ids=[self.xpu.device],
          output_device=self.xpu.device,
          find_unused_parameters=False
      )
      model._set_static_graph()  # pylint: disable=protected-access

    self.hook(model)

    return model

  def load(self, f, map_location='cpu'):
    if version_cmp(torch.__version__, '2.0.0') >= 0:  # disable=warning
      checkpoint = torch.load(f, map_location=map_location, weights_only=False)
    else:
      checkpoint = torch.load(f, map_location=map_location)
    model = AlphaFold2.from_config(checkpoint)

    self.hook(model)

    model.load_state_dict(checkpoint['model'])
    if self.xpu.is_available():
      model = model.to(device=self.xpu.device)
    model.eval()

    return checkpoint['feats'], model

  def save(self, f, feats, model):
    if isinstance(model, nn.parallel.DistributedDataParallel):
      model = model.module
    torch.save(dict(feats=feats, model=model.state_dict(), **model.to_config()), f)  # pylint: disable=use-dict-literal)


class WorkerFunction(object):
  """Wrap the distibuted function
  """
  def __init__(self, work_fn, log_queue=None):
    self.work_fn = work_fn
    self.log_queue = log_queue

  def __call__(self, rank, args):  # pylint: disable=redefined-outer-name
    xpu = accelerator.XPU(rank, nnodes=args.nnodes, node_rank=args.node_rank)

    # logger for Tensors
    record_factory = _WorkerLogRecordFactory(logging.getLogRecordFactory())
    logging.setLogRecordFactory(record_factory)

    # logging
    if self.log_queue:
      root = logging.getLogger()
      ctx_handler = QueueHandler(self.log_queue)
      if xpu.is_available():
        ctx_filter = _WorkerLogFilter(xpu.rank)
        ctx_handler.addFilter(ctx_filter)
      root.addHandler(ctx_handler)

      level = logging.DEBUG if args.verbose else logging.INFO
      root.setLevel(level)

    #--------------
    # setup distributed env if needed
    #--------------
    xpu.init_process_group(args.init_method)

    # Starting in PyTorch 1.7, there is a new flag called allow_tf32.
    # This flag defaults to True in PyTorch 1.7 to PyTorch 1.11, and
    # False in PyTorch 1.12 and later. This flag controls whether
    # PyTorch is allowed to use the TensorFloat32 (TF32) tensor cores,
    # available on new NVIDIA GPUs since Ampere, internally to compute
    # matmul (matrix multiplies and batched matrix multiplies) and
    # convolutions.
    try:
      with commons.torch_allow_tf32(allow=True):
        with commons.torch_allow_fp16_reduced_precision_reduction(
            env(
                'profold2_allow_fp16_reduced_precision_reduction',
                dtype=bool,
                defval=False
            )
        ):
          with torch.autograd.set_detect_anomaly(
            env('profold2_autograd_detect_anomaly', defval=False, dtype=bool)
          ):
            self.work_fn(xpu, args)
    finally:
      #--------------
      # cleanup
      #--------------
      # Sync ranks before teardown: with tcp:// init rank-0 hosts the TCPStore
      # server, so exiting first while peers are still finishing makes their
      # NCCL teardown query a dead store ("should dump" flag -> Broken pipe).
      # Generic to predict/eval/train (trainer eval is master-only, so ranks
      # finish especially unevenly). A hard-crashed peer bounds the wait by
      # NCCL_TIMEOUT, same as the collectives it would otherwise block in.
      xpu.barrier()
      # Also on KeyboardInterrupt: leaving the group alive keeps peer ranks
      # blocked in NCCL collectives until NCCL_TIMEOUT.
      xpu.destroy_process_group()


def main(args, fn):  # pylint: disable=redefined-outer-name
  if exists(args.nnodes):
    mp.set_start_method('spawn', force=True)

  # The compile warmup precompiles the max-crop graph pre-DDP; its depth-64
  # compile+autotune working memory OOMs the native caching allocator at the
  # longest crop. expandable_segments bounds that fragmentation so the warmup
  # fits. Set it here before CUDA init (spawned ranks inherit the env) so ALL
  # segments are expandable — a runtime _set_allocator_settings after the model
  # is on-device leaves earlier native segments fragmented and still OOMs.
  # Curve-preserving: allocator layout only, no numerics change.
  if env('profold2_compile_warmup', defval=0, dtype=int) > 0:
    alloc = os.environ.get('PYTORCH_CUDA_ALLOC_CONF', '')
    if 'expandable_segments' not in alloc:
      os.environ['PYTORCH_CUDA_ALLOC_CONF'] = (
          alloc + ',expandable_segments:True' if alloc else 'expandable_segments:True'
      )

  #--------------
  # setup logging
  #--------------
  work_log = _WorkerLogging(fn, args)
  work_log.start()

  logging.info('-----------------')
  logging.info('Arguments: %s', args)
  logging.info('-----------------')

  #--------------
  # run fn with args
  #--------------
  if hasattr(fn, 'preprocess'):
    fn.preprocess(args)

  work_fn = WorkerFunction(fn, work_log.queue)
  if exists(args.nnodes):
    #mp.set_start_method('spawn', force=True)
    context = mp.spawn(
        work_fn,
        args=(args, ),
        nprocs=accelerator.device_count() if accelerator.device_count() > 0 else 1,
        join=False
    )
    try:
      while not context.join():
        pass
    except KeyboardInterrupt:
      # torch's spawn does not kill children when the parent is interrupted;
      # escalate like torchrun (SIGTERM -> grace -> SIGKILL) so no rank is
      # left behind on Ctrl+C.
      logging.warning(
          'KeyboardInterrupt: terminating %d worker process(es)',
          len(context.processes)
      )
      for p in context.processes:
        if p.is_alive():
          p.terminate()
      deadline = time.monotonic() + 10
      for p in context.processes:
        p.join(timeout=max(0., deadline - time.monotonic()))
      for p in context.processes:
        if p.is_alive():
          logging.warning('worker %s ignored SIGTERM, killing', p.pid)
          p.kill()
          p.join(timeout=10)
      raise
  else:
    work_fn(args.local_rank, args)

  if hasattr(fn, 'postprocess'):
    fn.postprocess(args)

  logging.info('-----------------')
  logging.info('Resources(myself): %s', resource.getrusage(resource.RUSAGE_SELF))
  logging.info('Resources(children): %s', resource.getrusage(resource.RUSAGE_CHILDREN))
  logging.info('-----------------')

  #--------------
  # cleanup logging
  #--------------
  work_log.stop()
