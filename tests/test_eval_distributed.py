"""Regression tests for distributed eval sharding + metric aggregation.

The eval loops shard samples across ranks via DistributedSamplerWrapper (stride
slice of a padded stream) and skip padding repeats by sampler position, then sum
metrics + counts across ranks. These tests pin the counting math (full coverage,
no duplicate) and the single-process no-op path. Multi-process aggregation was
verified separately under gloo (W=1..4) and NCCL+DDP (forward-lockstep).
"""
import torch

from profold2.data.sampler import DistributedSamplerWrapper
from torch.utils.data import SequentialSampler

from profold2.model.head import MetricDict


def _real_indices(n, world, rank):
  sampler = DistributedSamplerWrapper(
      SequentialSampler(range(n)), num_replicas=world, rank=rank, drop_last=False
  )
  real_n = len(range(rank, n, world))
  return [idx for jt, idx in enumerate(sampler) if jt < real_n]


def test_stride_shard_full_coverage_no_dup():
  for n in (1, 2, 7, 8, 10, 100, 968):
    for world in (1, 2, 3, 4):
      union = []
      for rank in range(world):
        union.extend(_real_indices(n, world, rank))
      assert sorted(union) == list(range(n)), (n, world, sorted(union))


def test_real_n_matches_sampler_position_skip():
  # the eval loops skip jt >= real_n; real_n must equal the count of real draws
  for n in (10, 968):
    for world in (2, 3, 4):
      for rank in range(world):
        real_n = len(range(rank, n, world))
        assert len(_real_indices(n, world, rank)) == real_n


def test_all_reduce_noop_single_process():
  md = MetricDict({'a': torch.tensor(1.5), 'b': MetricDict({'c': torch.tensor(2.0)})})
  md.all_reduce_sum()  # no process group -> unchanged
  assert md['a'].item() == 1.5
  assert md['b']['c'].item() == 2.0
