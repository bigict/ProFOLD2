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
from profold2.utils import env, exists, sigignore, version_cmp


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

  def wrap(self, params_requires_grad=None, **kwargs):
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

      logging.info('wrap model with nn.parallel.DistributedDataParallel class')
      model = nn.parallel.DistributedDataParallel(
          model,
          device_ids=[self.xpu.device],
          output_device=self.xpu.device,
          static_graph=True,
          find_unused_parameters=False
      )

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


def compile_setup(args):  # pylint: disable=redefined-outer-name
  """Budget the dynamo cache so every length bucket stays compiled.

  Shared by train/predict/eval (called per-rank from WorkerFunction, so spawn
  children get it too). The compile calls live in the model and length
  bucketing in dataset._collate_fn; this only sizes the cache. Without it the
  default recompile_limit (8) silently falls back to eager once #buckets
  exceeds it, negating the compile speedup. Each bucket is compiled several
  times (recycling runs the trunk under no_grad for intermediate recycles and
  grad-enabled for the final one, plus the random recycle count), so budget
  #buckets x 4 (the +8 leaves headroom).
  """
  bucket_step = env('profold2_compile_bucket_step', defval=0, dtype=int)
  if bucket_step > 0:
    # train/eval cap lengths at max_crop_len; predict has neither crop arg, so
    # fall back to the dataset length filter (max_protein_len), then a default.
    max_len = (
        getattr(args, 'max_crop_len', None) or
        getattr(args, 'max_protein_len', None) or 1024
    )
    buckets = (max_len + bucket_step - 1) // bucket_step
    logging.info(
        'compile length buckets: %s',
        list(range(bucket_step, buckets * bucket_step + 1, bucket_step))
    )
    from torch import _dynamo  # pylint: disable=import-outside-toplevel
    _dynamo.config.recompile_limit = max(
        _dynamo.config.recompile_limit, buckets * 4 + 8
    )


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

    # Size the dynamo cache for length-bucketed compile (train/predict/eval).
    # Per-rank: spawn children re-run this, not main(), so it must live here.
    compile_setup(args)

    # Starting in PyTorch 1.7, there is a new flag called allow_tf32.
    # This flag defaults to True in PyTorch 1.7 to PyTorch 1.11, and
    # False in PyTorch 1.12 and later. This flag controls whether
    # PyTorch is allowed to use the TensorFloat32 (TF32) tensor cores,
    # available on new NVIDIA GPUs since Ampere, internally to compute
    # matmul (matrix multiplies and batched matrix multiplies) and
    # convolutions.
    success = False
    try:
      with commons.torch_allow_tf32(allow=True):
        with commons.torch_allow_fp16_reduced_precision_reduction(
            env('profold2_allow_fp16_reduced_precision_reduction', defval=False)
        ):
          with torch.autograd.set_detect_anomaly(
            env('profold2_autograd_detect_anomaly', defval=False)
          ):
            self.work_fn(xpu, args)
        success = True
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
      if success:
        xpu.barrier()
      # Also on KeyboardInterrupt: leaving the group alive keeps peer ranks
      # blocked in NCCL collectives until NCCL_TIMEOUT.
      xpu.destroy_process_group()


def main(args, fn):  # pylint: disable=redefined-outer-name
  if exists(args.nnodes):
    mp.set_start_method('spawn', force=True)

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

  def kill_children(context):
    with sigignore():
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

      stuck = [p.pid for p in context.processes if p.is_alive()]
      if stuck:
        logging.error('workers alive after SIGKILL: %s', stuck)
      return stuck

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
      if kill_children(context):
        # SystemExit/raise still run atexit, which joins non-daemon children
        os._exit(130)
      raise
    except Exception:
      if kill_children(context):
        # os._exit skips the interpreter's traceback printing, so log it first.
        logging.exception('worker failed; children unreapable')
        os._exit(1)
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
