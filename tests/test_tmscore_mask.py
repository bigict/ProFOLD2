"""Regression tests for tmscore padding-dilution fix (length bucketing).

With length bucketing the batch is padded to a bucket boundary; the structure
module emits nonzero coords at pads while true coords are 0 there. An unmasked
mean over (i c) dilutes the score. functional.tmscore(mask=...) must average
over real residues only, recovering the unpadded score.
"""
import torch
from einops import rearrange

from profold2.model import functional


def _head_tmscore(pred, true, coord_mask, residue_mask, mask=None):
  """Mirror TMscoreHead.forward (head.py): kabsch_align + tmscore(n=sum(mask))."""
  pred_points = rearrange(pred, '... i c d -> ... (i c) d')
  true_points = rearrange(true, '... i c d -> ... (i c) d')
  cm = rearrange(coord_mask, '... i c -> ... (i c)')
  pred_a, true_a = functional.kabsch_align(
      pred_points.float(), true_points.float(), mask=cm
  )
  n = torch.sum(residue_mask, dim=-1, keepdim=True)
  # tmscore operates on the flattened (i c) axis, so the mask must be cm too
  # (TMscoreHead passes its already-rearranged coord_mask).
  return functional.tmscore(pred_a, true_a, n=n, mask=cm if mask is not None else None)


def _setup(n_real=400, bucket=448, num_atoms=3):
  torch.manual_seed(0)
  n_pad = bucket - n_real
  true_real = torch.randn(n_real, num_atoms, 3) * 8.0
  pred_real = true_real + torch.randn(n_real, num_atoms, 3) * 6.0
  pred_pad = torch.randn(n_pad, num_atoms, 3) * 20.0
  true_pad = torch.zeros(n_pad, num_atoms, 3)
  pred_full = torch.cat([pred_real, pred_pad], dim=0)[None]
  true_full = torch.cat([true_real, true_pad], dim=0)[None]
  res_mask = torch.cat([torch.ones(1, n_real), torch.zeros(1, n_pad)], dim=-1)
  coord_mask = res_mask[..., None].expand(1, bucket, num_atoms).clone()
  return pred_real, true_real, pred_full, true_full, res_mask, coord_mask


def test_no_mask_matches_nanmean():
  """Backward compat: without mask, tmscore is the original unmasked nanmean."""
  x = torch.randn(2, 50, 3)
  y = x + torch.randn(2, 50, 3)
  n = torch.tensor([[50], [50]])
  got = functional.tmscore(x, y, n=n)
  d0 = 1.24 * (torch.clamp(n, min=21) - 15)**(1.0 / 3.0) - 1.8
  dist = torch.sqrt(torch.sum((x - y)**2, dim=-1))
  want = torch.nanmean(1.0 / (1.0 + (dist / d0)**2), dim=-1)
  assert torch.allclose(got, want, atol=1e-6)


def test_mask_recovers_unpadded_score():
  """Masked tmscore on a padded batch == tmscore on the real residues alone."""
  pred_real, true_real, pred_full, true_full, res_mask, coord_mask = _setup()
  rm = torch.ones(1, pred_real.shape[0])
  cm = rm[..., None].expand(1, pred_real.shape[0], 3).clone()
  real_only = _head_tmscore(pred_real[None], true_real[None], cm, rm)
  fixed = _head_tmscore(pred_full, true_full, coord_mask, res_mask, mask=coord_mask)
  assert torch.allclose(fixed, real_only, atol=1e-5), (fixed.item(), real_only.item())


def test_unmasked_padding_dilutes():
  """Demonstrates the bug: unmasked mean over a padded batch is depressed."""
  pred_real, true_real, pred_full, true_full, res_mask, coord_mask = _setup()
  rm = torch.ones(1, pred_real.shape[0])
  cm = rm[..., None].expand(1, pred_real.shape[0], 3).clone()
  real_only = _head_tmscore(pred_real[None], true_real[None], cm, rm)
  diluted = _head_tmscore(pred_full, true_full, coord_mask, res_mask)  # no mask
  assert diluted.item() < real_only.item() - 0.01
