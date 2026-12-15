"""Regression tests for contact_precision padding-dilution fix (length bucketing).

contact_precision filters the candidate pairs by the residue mask (boolean
index), but the top-L/k count num_tops = min(num_corrects, int(L*ratio)) must
use the REAL sequence length. Under length bucketing the tensor is padded to a
bucket boundary; using the padded length inflates num_tops and dilutes precision.
"""
import torch

from profold2.model import functional

CUTOFF = 8.0


def _make(n_real, n_pad):
  torch.manual_seed(0)
  coords_real = torch.randn(n_real, 3) * 6.0
  truth_real = torch.cdist(coords_real, coords_real, p=2)
  pred_real = torch.sigmoid((CUTOFF - truth_real) / 2.0)
  pred_real = (pred_real + torch.randn(n_real, n_real) * 0.05).clamp(0, 1)
  if n_pad:
    coords_full = torch.cat([coords_real, torch.zeros(n_pad, 3)], dim=0)
    pred_full = torch.cat([
        torch.cat([pred_real, torch.rand(n_real, n_pad) * 0.3], dim=1),
        torch.rand(n_pad, n_real + n_pad) * 0.3
    ], dim=0)
  else:
    coords_full, pred_full = coords_real, pred_real
  truth_full = torch.cdist(coords_full, coords_full, p=2)
  mask = torch.cat([torch.ones(n_real), torch.zeros(n_pad)])
  return pred_full, truth_full, mask, pred_real, truth_real


def _dict(precision_list):
  return {(i, j, r): p.item() for (i, j), r, p in precision_list}


def test_mask_recovers_unpadded_precision():
  """Padded batch + mask == real residues alone (the pre-bucketing case)."""
  for n_real, bucket in ((400, 448), (450, 512), (600, 640)):
    n_pad = bucket - n_real
    pred_f, truth_f, mask, pred_r, truth_r = _make(n_real, n_pad)
    ref = _dict(functional.contact_precision(
        pred_r, truth_r, mask=torch.ones(n_real), cutoff=CUTOFF))
    got = _dict(functional.contact_precision(
        pred_f, truth_f, mask=mask, cutoff=CUTOFF))
    assert ref.keys() == got.keys()
    for k in ref:
      assert abs(got[k] - ref[k]) < 1e-6, (n_real, k, got[k], ref[k])


def test_no_mask_uses_full_length():
  """Without a mask, real_len falls back to the tensor length (unchanged)."""
  pred, truth, _, _, _ = _make(120, 0)
  got = _dict(functional.contact_precision(pred, truth, cutoff=CUTOFF))
  # sanity: all precisions in [0, 1] and finite
  for v in got.values():
    assert 0.0 <= v <= 1.0
