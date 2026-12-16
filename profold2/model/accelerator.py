"""Wrap GPU, MLU etc
"""
import contextlib
from datetime import timedelta
import functools
import logging
from typing import Generator, Literal, Optional

import torch

from profold2.utils import default, env, exists, version_cmp


def device_count() -> int:
  return torch.cuda.device_count()


def device_type() -> str:
  if torch.cuda.is_available():
    return 'cuda'
  return 'cpu'


def world_size(nnodes: Optional[int] = None) -> int:
  return env('WORLD_SIZE', defval=device_count() * default(nnodes, 1), dtype=int)


def all_reduce_sum(value, device=None):
  """Sum a tensor/scalar across distributed ranks; no-op single-process.

  Tensors are reduced in-place and returned; scalars are returned as the reduced
  python value. NCCL requires CUDA tensors, so pass the rank device for scalars.
  """
  if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
    return value
  if isinstance(value, torch.Tensor):
    torch.distributed.all_reduce(value, op=torch.distributed.ReduceOp.SUM)
    return value
  if device is None:
    device = torch.cuda.current_device() if torch.cuda.is_available() else 'cpu'
  t = torch.tensor(value, device=device, dtype=torch.float64)
  torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.SUM)
  return t.item()


def dtype_from_string(
    dtype: Literal['float16', 'fp16', 'bfloat16', 'bf16', 'float32', 'fp32']
) -> torch.dtype:
  if dtype in ('float16', 'fp16'):
    return torch.float16
  elif dtype in ('bfloat16', 'bf16'):
    return torch.bfloat16
  elif dtype in ('float32', 'fp32'):
    return torch.float32
  return None


def autocast_dtype(env_key: Optional[str] = 'profold2_amp_dtype') -> torch.dtype:
  if exists(env_key):
    if exists(dtype := dtype_from_string(env(env_key))):
      return dtype

  if hasattr(torch.cuda, 'is_bf16_supported'):
    if torch.cuda.is_bf16_supported():
      return torch.bfloat16
  return torch.float16


autocast = functools.partial(torch.amp.autocast, device_type())


class GradScaler(torch.amp.GradScaler):
  def __init__(self, enabled: bool = True, **kwargs) -> None:
    super().__init__(
        device_type(), **kwargs, enabled=(enabled and autocast_dtype() == torch.float16)
    )


@contextlib.contextmanager
def amp(enabled: bool = True) -> Generator:
  if enabled:
    ctx = functools.partial(autocast, dtype=autocast_dtype())
    # FIXED ME: cache_enabled=True will crash :(
    if version_cmp(torch.__version__, '1.10.0') >= 0:
      ctx = functools.partial(ctx, cache_enabled=False)
    with ctx():
      yield
  else:
    yield


class XPU(object):
  """Wrap distibuted XPU(GPU,MLU etc)
  """
  def __init__(self, rank: int, nnodes: Optional[int] = None, node_rank: int = 0):
    self.local_rank = rank
    self.nnodes = nnodes
    self.node_rank = node_rank

  def is_available(self):
    if self.local_rank != -1:
      return torch.cuda.is_available()
    return False

  def is_master(self):
    if self.is_available():
      return self.node_rank == 0 and self.local_rank == 0
    return True

  @property
  def device(self):
    if self.is_available():
      return self.local_rank
    return torch.device('cpu')

  @property
  def rank(self):
    return env(
        'RANK', defval=device_count() * self.node_rank + self.local_rank, dtype=int
    )

  def memory_summary(self):
    if self.is_available() and hasattr(torch.cuda, 'memory_summary'):
      return torch.cuda.memory_summary()
    return 'only cuda supported.'

  def init_process_group(self, init_method: str):
    if self.is_available():
      timeout = env('NCCL_TIMEOUT', defval=1800, dtype=int)
      logging.info(
          'distributed.init_process_group: rank=%s@%s, world_size=%s@%s, '
          'init_method=%s, timeout=%s(s)',
          self.device, device_count(), self.rank,
          world_size(self.nnodes), init_method, timeout
      )
      torch.distributed.init_process_group(
          backend='nccl',
          init_method=init_method,
          timeout=timedelta(seconds=timeout),
          rank=self.rank,
          world_size=world_size(self.nnodes)
      )
      torch.cuda.set_device(self.local_rank)

  def destroy_process_group(self):
    if self.is_available():
      torch.distributed.destroy_process_group()

  def barrier(self):
    # Synchronize ranks before teardown: with tcp:// init the rank-0 process
    # hosts the TCPStore server, so if it exits first the peers' NCCL teardown
    # queries a dead store ("should dump" flag -> Broken pipe warning).
    if self.is_available() and torch.distributed.is_initialized():
      torch.distributed.barrier(device_ids=[self.local_rank])
