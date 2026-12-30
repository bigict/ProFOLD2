import sys
import functools
import logging
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from einops import rearrange, repeat

from profold2.common import residue_constants
from profold2.model import (
    accelerator, atom_layout, commons, functional, diffusion, folding, evoformer
)
from profold2.utils import default, env, exists

logger = logging.getLogger(__name__)


def binary_focal_loss_weight(probs, labels, gammar, epsilon=1e-7):
  assert gammar > 0
  probs = torch.clamp(probs, min=epsilon, max=1. - epsilon)
  p = probs * labels + (1. - probs) * (1. - labels)
  return (1. - p)**gammar


def sigmoid_cross_entropy(probs, labels, gammar=0, epsilon=1e-7):
  errors = F.binary_cross_entropy(probs, labels, reduction='none')
  if gammar > 0:  # focal loss enabled.
    errors = errors * binary_focal_loss_weight(probs, labels, gammar, epsilon=epsilon)
  return errors


def sigmoid_cross_entropy_with_logits(
    logits, labels, alpha=None, gammar=0, epsilon=1e-7
):
  errors = F.binary_cross_entropy_with_logits(
      logits, labels, reduction='none', pos_weight=alpha
  )
  if gammar > 0:  # focal loss enabled.
    errors = errors * binary_focal_loss_weight(
        F.sigmoid(logits), labels, gammar, epsilon=epsilon
    )
  return errors


def softmax_cross_entropy(logits, labels, mask=None, gammar=0):
  """Computes softmax cross entropy given logits and one-hot class labels."""
  if not exists(mask):
    mask = 1.0
  if gammar > 0:  # focal loss enabled.
    prob = F.softmax(logits, dim=-1)
    labels = labels.float() * ((1 - prob)**gammar)
  loss = -torch.sum(labels * F.log_softmax(logits, dim=-1) * mask, dim=-1)
  return loss


def softmax_kl_diversity(logits, labels, mask=None):
  if not exists(mask):
    mask = 1.0
  loss = torch.sum(
      F.kl_div(F.log_softmax(logits, dim=-1), labels, reduction='none') * mask, dim=-1
  )
  return loss


def softmax_cosine_similarity(logits, labels, mask=None):
  if not exists(mask):
    mask = 1.0
  pred = F.softmax(logits, dim=-1)
  return F.cosine_similarity(pred * mask, labels * mask, dim=-1)


def _make_dynamic_errors(errors, batch, num_pivot, alpha=0.3):
  if exists(num_pivot) and num_pivot > 0 and 'num_msa' in batch:
    w = torch.clamp(batch['num_msa'], max=num_pivot) / num_pivot
    w = torch.pow(w, alpha)
    errors = torch.einsum('b ...,b -> b ...', errors, w)
    return errors, w
  return errors, [1.0] * errors.shape[0]


def lddt_cutoff(seq, prot_cutoff=15., na_cutoff=30.):
  is_prot = residue_constants.is_prot(seq)
  return torch.where(is_prot[..., None, :], prot_cutoff, na_cutoff)


def lddt_mask(points_mask):
  m = 1.0 - torch.eye(
      points_mask.shape[-1], device=points_mask.device
  )  # Exclude self-interaction
  return points_mask[..., :, None] * points_mask[..., None, :] * m


class ConfidenceHead(nn.Module):
  """Head to predict confidence.
    """
  def __init__(self, dim):
    super().__init__()

  def forward(self, headers, representations, batch):
    metrics = {}
    with torch.no_grad():
      mask = batch['mask']
      if 'lddt' in headers and 'logits' in headers['lddt']:
        metrics['plddt'] = functional.plddt(headers['lddt']['logits']) * 100
      if 'plddt' in metrics:
        # metrics['loss'] = functional.masked_mean(value=metrics['plddt'], mask=mask)
        metrics['loss'] = functional.masked_mean(
            value=metrics['plddt'], mask=mask, dim=-1
        )
        logger.debug('ConfidenceHead.loss: %s', metrics['loss'])
      if 'pae' in headers and 'logits' in headers['pae']:
        logits, breaks = headers['pae']['logits'], headers['pae']['breaks']
        metrics['pae'], metrics['mae'] = functional.pae(
            logits, breaks, mask=mask, return_mae=True
        )
        metrics['ptm'] = functional.ptm(logits, breaks, mask=mask)
        metrics['iptm'] = functional.ptm(
            logits, breaks, mask=mask, seq_color=batch.get('seq_color')
        )
    return metrics


class ContactHead(nn.Module):
  """Head to predict a contact.
    """
  def __init__(self, dim, diagonal=1, cutoff=8., loss_min=None, loss_max=None):
    super().__init__()

    self.diagonal = diagonal
    self.cutoff = cutoff
    self.loss_min = loss_min
    self.loss_max = loss_max

  def forward(self, headers, representations, batch):
    assert not self.training or (
        'mlm' in representations and 'contacts' in representations['mlm']
    )
    if 'mlm' in representations and 'contacts' in representations['mlm'] and exists(
        representations['mlm']['contacts']
    ):
      return dict(logits=representations['mlm']['contacts'])
    return None

  def loss(self, value, batch):
    assert 'logits' in value
    logits = value['logits']
    assert len(logits.shape) == 3
    if 'pseudo_beta' in batch:
      positions = batch['pseudo_beta']
      mask = batch['pseudo_beta_mask']

      assert positions.shape[-1] == 3

      dist2 = torch.cdist(positions, positions, p=2)

      targets = (dist2 <= self.cutoff).float()

      with accelerator.autocast(enabled=False):
        errors = F.binary_cross_entropy(
            logits.float(), targets.float(), reduction='none'
        )

      square_mask, square_weight = mask[..., :, None] * mask[..., None, :], 1.0
      square_mask = torch.triu(square_mask, diagonal=self.diagonal
                              ) + torch.tril(square_mask, diagonal=-self.diagonal)
      if 'coord_plddt' in batch:
        ca_idx = residue_constants.atom_order['CA']
        plddt_weight = torch.minimum(
            batch['coord_plddt'][..., :, None, ca_idx],
            batch['coord_plddt'][..., None, :, ca_idx]
        )
        if batch.get('coord_plddt_use_weighted_mask', True):
          square_mask *= plddt_weight
        else:
          square_weight = plddt_weight

      avg_error = functional.masked_mean(
          value=errors * square_weight, mask=square_mask, epsilon=1e-6
      )
      logger.debug('ContactHead.loss: %s', avg_error)
      if exists(self.loss_min) or exists(self.loss_max):
        avg_error = torch.clamp(avg_error, min=self.loss_min, max=self.loss_max)
      return dict(loss=avg_error)
    return None


class CoevolutionHead(nn.Module):
  """Head to predict Co-evolution.
    """
  def __init__(
      self,
      dim,
      gating=True,
      mask='-',
      num_states=None,
      apc=False,
      num_pivot=1024,
      focal_loss=0,
      dij_guidance=0,
      dij_cutoff=8,
      dij_diagonal=1,
      dij_breaks_first=2.3125,
      dij_breaks_last=21.6875,
      dij_breaks_num=64,
      loss_min=None,
      loss_max=None
  ):
    super().__init__()
    dim_single, dim_pairwise = commons.embedd_dim_get(dim)

    num_class = len(residue_constants.restypes_with_x_and_gap)
    self.single = nn.Sequential(
        nn.Linear(dim_single, dim_single), nn.GELU(), nn.LayerNorm(dim_single),
        nn.Linear(dim_single, num_class)
    )
    if gating:
      if exists(num_states):
        assert num_states >= 1
        self.states = nn.Parameter(torch.randn(num_states, num_class, num_class))
      else:
        num_states = 1
        self.states = nn.Parameter(torch.randn(num_class, num_class))
      self.pairwise = nn.Sequential(
          nn.LayerNorm(dim_pairwise), nn.Linear(dim_pairwise, num_states)
      )

      commons.init_linear_(self.pairwise[1], b=1.)
    else:
      self.states = None
      self.pairwise = nn.Sequential(
          nn.LayerNorm(dim_pairwise), nn.Linear(dim_pairwise, num_class**2), nn.ReLU()
      )
    m = functional.make_mask(residue_constants.restypes_with_x_and_gap, mask)
    self.register_buffer('mask', m, persistent=False)

    self.apc = apc
    self.num_pivot = num_pivot

    # recover sequence guided by contact
    self.dij_guidance = dij_guidance
    self.dij_cutoff = dij_cutoff
    self.dij_diagonal = dij_diagonal
    self.register_buffer(
        'dij_breaks',
        torch.linspace(dij_breaks_first, dij_breaks_last, steps=dij_breaks_num - 1),
        persistent=False,
    )

    self.focal_loss = focal_loss
    self.loss_min = loss_min
    self.loss_max = loss_max

  def forward(self, headers, representations, batch):
    """Builds CoevolutionHead module.

        Arguments:
         representations: Dictionary of representations, must contain:
           * 'pair': pair representation, shape [N_res, N_res, c_z].
         batch: Batch, unused.

        Returns:
         Dictionary containing:
           * logits: logits for co-evolution, shape [N_res, N_res, N_bins^2].
        """
    num_class = self.mask.shape[0]

    si, zij = representations['single'], representations['pair']
    zij = (zij + rearrange(zij, '... i j d -> ... j i d')) * 0.5  # symmetrize

    ei, eij = self.single(si), self.pairwise(zij)

    # FIX: batch_size > 1
    mij = batch['mask'][..., :, None, None] * batch['mask'][..., None, :, None]
    if exists(self.states):  # Average Product Correction
      if self.apc:
        eij = functional.apc(eij * mij, dim=(-3, -2))
      eij = F.sigmoid(eij)
    eij = eij * mij * rearrange(
        1 - torch.eye(zij.shape[-2], device=zij.device), 'i j -> i j ()'
    )  # eii = 0

    # pseudo msa if not exists
    if 'msa' in batch:
      msa = F.one_hot(batch['msa'].long(), num_class).float()
    else:
      assert 'seq' in batch
      msa = rearrange(
          F.one_hot(batch['seq'].long(), num_class).float(), '... i d -> ... () i d'
      )
    ret = dict(bi=ei)
    if exists(self.states):  # multi-state potts model
      states = self.states
      if len(states.shape) == 2:  # back compatible
        states = rearrange(states, 'c d -> () c d')
      states = (states + rearrange(states, 'q c d -> q d c')) * 0.5
      hi = torch.einsum(
          '... m j d,b i j q,q c d,d -> ... m i c', msa, eij, states, self.mask
      )
      ret.update(wab=states)
      # eij = torch.einsum('... i j q,q c d -> ... i j c d', eij, states)
    else:  # native potts model
      eij = rearrange(eij, '... i j (c d) -> ... i j c d', c=num_class, d=num_class)
      hi = torch.einsum('... m j d,b i j c d,d -> ... m i c', msa, eij, self.mask)
    ret.update(wij=eij)

    logits = rearrange(ei, '... i c -> ... () i c') + hi
    ret.update(logits=logits, mask=self.mask)
    return ret

  def loss(self, value, batch):
    """Log loss of a msa rebuilding."""
    num_class = self.mask.shape[0]

    logits = value['logits']
    if 'msa' in batch:
      msa = batch['msa']
    else:
      assert 'seq' in batch and not self.training
      msa = rearrange(batch['seq'], '... i -> ... () i')
    labels = F.one_hot(msa.long(), num_class)
    logger.debug('CoevolutionHead.loss.logits: %s, %s', logits.shape, self.focal_loss)

    assert len(logits.shape) == 4
    assert 'msa' in batch or not self.training
    errors = softmax_cross_entropy(
        labels=labels, logits=logits, mask=self.mask, gammar=self.focal_loss
    )
    mask = torch.einsum(
        '... i,... m i c,c -> ... m i', batch['mask'].float(), labels.float(), self.mask
    )
    if 'msa_mask' in batch:
      mask = mask * batch['msa_mask']  # (b m i)

    loss = MetricDict()

    errors, w = _make_dynamic_errors(errors, batch, self.num_pivot)
    loss['trunk'] = functional.masked_mean(value=errors, mask=mask, epsilon=1e-6)
    logger.debug('CoevolutionHead.loss(%s): %s', w, loss['trunk'])

    if self.dij_guidance > 0 and 'pseudo_beta' in batch:
      positions = batch['pseudo_beta']
      mask = batch['pseudo_beta_mask']
      assert positions.shape[-1] == 3

      if self.dij_cutoff > 0:
        dij = F.sigmoid(self.dij_cutoff - torch.cdist(positions, positions))
      else:
        sq_breaks = torch.square(self.dij_breaks)
        dist2 = functional.squared_cdist(positions, positions, keepdim=True)
        dij = 1. - torch.mean((dist2 > sq_breaks).float(), dim=-1)

      # wij = 1. - torch.exp(
      #     torch.sum(
      #         torch.log(torch.clamp(1 - value['wij'], min=1e-8, max=1.)), dim=-1
      #     )
      # )
      wij = torch.mean(value['wij'], dim=-1)

      errors = sigmoid_cross_entropy(wij, dij, gammar=self.focal_loss)

      mask = mask[..., :, None] * mask[..., None, :]
      mask = torch.triu(mask, diagonal=self.dij_diagonal
                       ) + torch.tril(mask, diagonal=-self.dij_diagonal)

      loss['dij'] = functional.masked_mean(value=errors, mask=mask, epsilon=1e-6)
      logger.debug('CoevolutionHead.dij.loss: %s', loss['dij'])

    loss['main'] = loss['trunk'] + self.dij_guidance * loss.get('dij', 0)

    if exists(self.loss_min) or exists(self.loss_max):
      loss['main'] = torch.clamp(loss['main'], min=self.loss_min, max=self.loss_max)
    return dict(loss=loss)


class DistogramHead(nn.Module):
  """Head to predict a distogram.
    """
  def __init__(
      self, dim, buckets_first_break, buckets_last_break, buckets_num, focal_loss=0
  ):
    super().__init__()
    _, dim = commons.embedd_dim_get(dim)

    self.num_buckets = buckets_num
    buckets = torch.linspace(
        buckets_first_break, buckets_last_break, steps=buckets_num - 1
    )
    self.register_buffer('buckets', buckets, persistent=False)
    self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, buckets_num))
    self.focal_loss = focal_loss

  def forward(self, headers, representations, batch):
    """Builds DistogramHead module.

        Arguments:
         representations: Dictionary of representations, must contain:
           * 'pair': pair representation, shape [N_res, N_res, c_z].
         batch: Batch, unused.

        Returns:
         Dictionary containing:
           * logits: logits for distogram, shape [N_res, N_res, N_bins].
        """
    x = representations['pair']
    trunk_embeds = (x + rearrange(x, '... i j d -> ... j i d')) * 0.5  # symmetrize
    return dict(logits=self.net(trunk_embeds), breaks=self.buckets)

  def loss(self, value, batch):
    """Log loss of a distogram."""
    logits, breaks = value['logits'], value['breaks']
    assert len(logits.shape) == 4
    if 'pseudo_beta' in batch:
      positions = batch['pseudo_beta']
      mask = batch['pseudo_beta_mask']

      assert positions.shape[-1] == 3

      sq_breaks = torch.square(breaks)
      dist2 = functional.squared_cdist(positions, positions, keepdim=True)

      true_bins = torch.sum(dist2 > sq_breaks, dim=-1)
      errors = softmax_cross_entropy(
          labels=F.one_hot(true_bins, self.num_buckets),
          logits=logits,
          gammar=self.focal_loss
      )
    else:
      mask = torch.zeros_like(batch['seq'], dtype=torch.bool)
      with torch.no_grad():
        labels = F.softmax(logits, dim=-1)
      errors = softmax_kl_diversity(labels=labels, logits=logits)

    square_mask, square_weight = mask[..., :, None] * mask[..., None, :], 1.0
    if 'coord_plddt' in batch:
      ca_idx = residue_constants.atom_order['CA']
      plddt_weight = torch.minimum(
          batch['coord_plddt'][..., :, None, ca_idx],
          batch['coord_plddt'][..., None, :, ca_idx]
      )
      if batch.get('coord_plddt_use_weighted_mask', True):
        square_mask *= plddt_weight
      else:
        square_weight = plddt_weight

    if 'loss.distogram.w' in batch:
      logger.debug('DistogramHead.loss.w: %s', batch['loss.distogram.w'])
      errors = torch.einsum('b ...,b -> b ...', errors, batch['loss.distogram.w'])
    avg_error = functional.masked_mean(
        value=errors * square_weight, mask=square_mask, epsilon=1e-6
    )
    logger.debug('DistogramHead.loss: %s', avg_error)
    return dict(loss=avg_error)


class DonfidenceHead(nn.Module):
  """Head to predict diffusion generation confidence.
    """
  def __init__(
      self,
      dim,
      dim_inputs=None,
      pairformer_depth=4,
      pairformer_head_num=(16, 4),
      pairformer_head_dim=(24, 32),
      pairformer_attn_dropout=0.,
      pairformer_ff_dropout=0.,
      pairformer_shard_size=None,
      max_atoms_per_token=20,
      pae_bin_min=0,
      pae_bin_max=32,
      pae_bin_num=64,
      pae_weight=0.0,
      pde_bin_min=0,
      pde_bin_max=32,
      pde_bin_num=64,
      pde_weight=1.0,
      plddt_bin_num=50,
      plddt_weight=1.0,
      dgram_bin_min=3.25,
      dgram_bin_max=50.75,
      dgram_bin_num=39,
      min_resolution=.0,
      max_resolution=sys.float_info.max
  ):
    super().__init__()

    dim_single, dim_pairwise = commons.embedd_dim_get(dim)

    dgram_breaks = torch.linspace(dgram_bin_min, dgram_bin_max, steps=dgram_bin_num)
    self.register_buffer('dgram_breaks', dgram_breaks, persistent=False)

    self.from_inputs = nn.Linear(
        dim_inputs, dim_pairwise * 2, bias=False
    ) if exists(dim_inputs) else None
    self.from_dij = nn.Linear(dgram_bin_num, dim_pairwise, bias=False)

    self.pairformer = evoformer.Pairformer(
        depth=pairformer_depth,
        dim_single=dim_single,
        dim_pairwise=dim_pairwise,
        heads=pairformer_head_num,
        dim_head=pairformer_head_dim,
        attn_dropout=pairformer_attn_dropout,
        ff_dropout=pairformer_ff_dropout
    )
    self.pairformer_shard_size = pairformer_shard_size

    self.to_pae = PAEHead(
        dim,
        buckets_num=pae_bin_num,
        buckets_first_break=pae_bin_min,
        buckets_last_break=pae_bin_max,
        min_resolution=min_resolution,
        max_resolution=max_resolution
    )
    self.to_pde = PDEHead(
        dim,
        buckets_num=pde_bin_num,
        buckets_first_break=pde_bin_min,
        buckets_last_break=pde_bin_max,
        min_resolution=min_resolution,
        max_resolution=max_resolution
    )

    self.to_plddt = PLDDTHead(
        dim, buckets_num=plddt_bin_num, atoms_per_token=max_atoms_per_token
    )

    self.pae_weight = pae_weight
    self.pde_weight = pde_weight
    self.plddt_weight = plddt_weight

  def forward(self, headers, representations, batch):
    assert 'diffusion' in headers and 'coords' in headers['diffusion']

    inputs, single_repr, pairwise_repr = map(
        lambda key: representations[key].detach(), ('inputs', 'single', 'pair')
    )

    s_i, s_j = torch.chunk(self.from_inputs(inputs), 2, dim=-1)
    pairwise_repr = commons.tensor_add(
        s_i[..., :, None, :] + s_j[..., None, :, :], pairwise_repr
    )

    # embed pair distance of representative atoms
    with torch.no_grad():
      ca_idx = residue_constants.atom_order['CA']
      dij = functional.distogram_from_positions(
          self.dgram_breaks, headers['diffusion']['coords'][..., ca_idx, :]
      )
    pairwise_repr = commons.tensor_add(pairwise_repr, self.from_dij(dij))

    pairwise_repr, single_repr = self.pairformer(
        pairwise_repr,
        single_repr,
        mask=batch['mask'][..., :, None] * batch['mask'][..., None, :],
        seq_mask=batch['mask'],
        shard_size=self.pairformer_shard_size
    )

    # NOTE: faked headers & representations ^_~
    headers = {
        'folding': {
            'frames': None,
            'batch_size': headers['diffusion'].get('batch_size'),
            'coords': headers['diffusion']['coords'],
        }
    }
    representations = {'single': single_repr, 'pair': pairwise_repr}
    pae = self.to_pae(headers, representations, batch)
    pde = self.to_pde(headers, representations, batch)
    plddt = self.to_plddt(headers, representations, batch)

    return dict(pae=pae, pde=pde, plddt=plddt)

  def loss(self, value, batch):
    # pae_loss = self.to_pae.loss(value['pae'], batch)
    # logger.debug('DonfidenceHead.pae.loss: %s', pae_loss)
    pde_loss = self.to_pde.loss(value['pde'], batch)
    logger.debug('DonfidenceHead.pde.loss: %s', pde_loss)
    plddt_loss = self.to_plddt.loss(value['plddt'], batch)
    logger.debug('DonfidenceHead.plddt.loss: %s', plddt_loss)

    loss = sum(
        [
            # self.pae_weight * pae_loss,
            self.pde_weight * pde_loss['loss'],
            self.plddt_weight * plddt_loss['loss']
        ]
    )
    return dict(loss=loss)


class DiffusionHead(nn.Module):
  """Head to generate 3d struct.
    """
  def __init__(
      self,
      dim,
      has_inputs=True,
      diffuser_batch_size=None,
      diffuser_shard_size=None,
      padding_atom_weight=0.,
      **kwargs
  ):
    super().__init__()

    if has_inputs:
      dim_token = kwargs.pop('inputs_dim_token', 384)
      num_tokens = kwargs.pop(
          'inputs_num_tokens',
          len(residue_constants.restypes_with_x) + 1
      )

      self.embedder = diffusion.InputFeatureEmbedder(
          dim_token=dim_token, num_tokens=num_tokens
      )

      kwargs['dim_inputs'] = dim_token + num_tokens + 1
    self.diffuser_module = diffusion.DiffusionSampler(dim=dim, **kwargs)
    self.diffuser_batch_size = env(
        'profold2_diffusion_batch_size', defval=diffuser_batch_size, dtype=int
    )
    self.diffuser_shard_size = env(
        'profold2_diffusion_shard_size', defval=diffuser_shard_size, dtype=int
    )
    assert not exists(self.diffuser_shard_size) or self.diffuser_shard_size > 0

    assert 0 <= padding_atom_weight <= 1
    self.padding_atom_weight = padding_atom_weight

  def forward(self, headers, representations, batch):
    assert hasattr(self, 'embedder') ^ ('inputs' in representations)
    if hasattr(self, 'embedder'):
      inputs = self.embedder(batch)
    else:
      inputs = representations['inputs']
    use_conditioning = batch.get('diffuser_use_conditioning', True)

    if not self.training:  # inference
      diffuser_steps = env('profold2_diffusion_steps', defval=200, dtype=int)
      step_scale_eta = env('profold2_diffusion_step_scale_eta', defval=1.5, dtype=float)
      x = self.diffuser_module.sample(
          batch,
          inputs=inputs,
          trunk_single_cond=representations['single'],
          trunk_pair_cond=representations['pair'],
          steps=diffuser_steps,
          step_scale_eta=step_scale_eta,
          use_conditioning=use_conditioning,
          diffuser_batch_size=self.diffuser_batch_size,
          shard_size=self.diffuser_shard_size
      )
      return dict(
          coords=x,
          batch_size=self.diffuser_batch_size,
          use_conditioning=use_conditioning
      )

    # training
    x_true, x_mask, x_noisy, x_denoised, noise_level = self.diffuser_module(
        batch,
        inputs=inputs,
        trunk_single_cond=representations['single'],
        trunk_pair_cond=representations['pair'],
        use_conditioning=use_conditioning,
        diffuser_batch_size=self.diffuser_batch_size,
        shard_size=self.diffuser_shard_size
    )
    return dict(
        x_true=x_true,
        x_mask=x_mask,
        x_noisy=x_noisy,
        x_denoised=x_denoised,
        noise_level=noise_level,
        batch_size=self.diffuser_batch_size,
        use_conditioning=use_conditioning
    )

  def loss(self, value, batch):
    if not self.training:  # inference
      return None

    use_conditioning = value.get('use_conditioning')
    # training
    noise_level = value['noise_level']
    x_true, x_pred, x_mask = value['x_true'], value['x_denoised'], value['x_mask']
    x_mask = x_mask * torch.where(
        batch['atom_within_token_mask'], 1.0, self.padding_atom_weight
    )

    if exists(value.get('batch_size')):
      x_true, x_mask = x_true[..., None, :, :], x_mask[..., None, :]

    with accelerator.autocast(enabled=False):
      x_pred, x_true, x_mask = x_pred.float(), x_true.float(), x_mask.float()

      # weighted_align
      with torch.no_grad():
        # TODO: change x_mask to weight
        R, t = functional.kabsch_transform(x_pred, x_true, x_mask)
        x_true = functional.rigids_apply((R[..., None, :, :], t[..., None, :]), x_true)

      # loss weight on every noise scale
      sigma_scale = self.diffuser_module.loss_scale(noise_level.float())
      errors = sigma_scale[..., None] * torch.sum((x_pred - x_true)**2, dim=-1)

      loss = torch.mean(functional.masked_mean(value=errors, mask=x_mask, dim=-1)) / 3.
    logger.debug('DiffusionHead.loss(use_conditioning=%s): %s', use_conditioning, loss)
    return dict(loss=loss)


class FoldingHead(nn.Module):
  """Head to predict 3d struct.
    """
  def __init__(
      self,
      dim,
      structure_module_depth,
      structure_module_heads,
      point_value_dim=8,
      qkv_use_bias=False,
      fape_max=10,
      fape_z=10,
      fape_epsilon=1e-4,
      fape_deadzone=None,
      fape_backbone_clamp_ratio=1.0,
      fape_sidechain_clamp_ratio=1.0,
      dropout=.0,
      position_scale=1.0,
      **params
  ):
    super().__init__()
    self.struct_module = folding.StructureModule(
        dim,
        structure_module_depth,
        structure_module_heads,
        point_value_dim=point_value_dim,
        qkv_use_bias=qkv_use_bias,
        dropout=dropout,
        position_scale=position_scale
    )

    self.fape_max = fape_max
    self.fape_z = fape_z
    self.fape_epsilon = fape_epsilon
    assert not exists(fape_deadzone) or fape_deadzone > 0
    self.fape_deadzone = fape_deadzone
    self.fape_backbone_clamp_ratio = fape_backbone_clamp_ratio
    self.fape_sidechain_clamp_ratio = fape_sidechain_clamp_ratio

    self.params = params

  def forward(self, headers, representations, batch):
    #(rotations, translations), act = self.struct_module(representations, batch)
    outputs = self.struct_module(representations, batch)
    (rotations, translations), act, atoms = map(
        lambda key: outputs[-1][key], ('frames', 'act', 'atoms')
    )

    return dict(
        frames=(rotations, translations),
        coords=atoms['coords'],
        representations=dict(single=act),
        traj=outputs
    )

  def loss(self, value, batch):
    def backbone_fape_loss(pred_frames_list, gt_frames, frames_mask):
      assert pred_frames_list and exists(frames_mask)

      dij_weight = None
      if 'coord_plddt' in batch:
        ca_idx = residue_constants.atom_order['CA']
        dij_weight = torch.minimum(
            batch['coord_plddt'][..., :, None, ca_idx],
            batch['coord_plddt'][..., None, :, ca_idx]
        )

      if 'loss.folding.w' in batch:
        logger.debug('FoldingHead.loss.w: %s', batch['loss.folding.w'])
        wij = rearrange(batch['loss.folding.w'], '... -> ... () ()')
        dij_weight = dij_weight * wij if exists(dij_weight) else wij

      for i, pred_frames in enumerate(pred_frames_list):
        with torch.no_grad():
          true_frames = default(gt_frames, pred_frames)

        clamp_ratio = self.fape_backbone_clamp_ratio
        if 0 < clamp_ratio <= 1:
          # clamp pairs between monomer only.
          if 'seq_color' in batch:
            clamp_ratio = torch.where(
                batch['seq_color'][..., :, None] == batch['seq_color'][..., None, :],
                clamp_ratio, self.params.get('fape_interchain_clamp_ratio', clamp_ratio)
            )

        _, pred_points = pred_frames
        _, true_points = true_frames
        r = functional.fape(
            pred_frames,
            true_frames,
            frames_mask,
            pred_points,
            true_points,
            frames_mask,
            self.fape_max,
            clamp_deadzone=self.fape_deadzone,
            clamp_ratio=clamp_ratio,
            dij_weight=dij_weight,
            use_weighted_mask=batch.get('coord_plddt_use_weighted_mask', False),
            epsilon=self.fape_epsilon
        ) / self.fape_z
        logger.debug('FoldingHead.loss(backbone_fape_loss: %d): %s', i, r)
        yield r

    def sidechain_fape_loss(
        pred_frames, true_frames, frames_mask, pred_points, true_points, point_mask
    ):
      def frames_to_fape_shape(frames):
        rotations, translations = frames
        return (
            rearrange(rotations, '... i c h w -> ... (i c) h w'),
            rearrange(translations, '... i c h -> ... (i c) h')
        )

      def points_to_fape_shape(points):
        return rearrange(points, '... i c d -> ... (i c) d')

      def mask_to_fape_shape(masks):
        return rearrange(masks, '... i c -> ... (i c)')

      dij_weight = None
      if 'coord_plddt' in batch:
        # (N, 8, 3, 14)
        group_atom14_idx = F.one_hot(
            functional.batched_gather(
                residue_constants.restype_rigid_group_atom14_idx, batch['seq']
            ).long(), residue_constants.atom14_type_num
        )
        # (N, 8)
        group_atom14_plddt = torch.amin(
            torch.einsum(
                '... g m n, ... n -> ... g m', group_atom14_idx.float(),
                batch['coord_plddt']
            ),
            dim=-1
        )
        dij_weight = torch.minimum(
            rearrange(mask_to_fape_shape(group_atom14_plddt), '... i -> ... i ()'),
            rearrange(mask_to_fape_shape(batch['coord_plddt']), '... j -> ... () j')
        )
      if 'loss.folding.w' in batch:
        wij = rearrange(batch['loss.folding.w'], '... -> ... () ()')
        dij_weight = dij_weight * wij if exists(dij_weight) else wij

      with torch.no_grad():
        true_frames = default(true_frames, pred_frames)
        true_points = default(true_points, pred_points)

      r = functional.fape(
          frames_to_fape_shape(pred_frames),
          frames_to_fape_shape(true_frames),
          mask_to_fape_shape(frames_mask),
          points_to_fape_shape(pred_points),
          points_to_fape_shape(true_points),
          mask_to_fape_shape(point_mask),
          self.fape_max,
          clamp_deadzone=self.fape_deadzone,
          clamp_ratio=self.fape_sidechain_clamp_ratio,
          dij_weight=dij_weight,
          use_weighted_mask=batch.get('coord_plddt_use_weighted_mask', False),
          epsilon=self.fape_epsilon
      ) / self.fape_z
      logger.debug('FoldingHead.loss(sidechain_fape_loss): %s', r)
      return r

    def fape_loss(traj, gt):
      coords = gt.get('coord')
      if 'coord_mask' in gt:
        coord_mask = gt['coord_mask']
      else:
        assert 'coord_exists' in gt
        coord_mask = gt['coord_exists']
      backbone_affine, backbone_affine_mask = (
          gt.get('backbone_affine'), gt.get('backbone_affine_mask')
      )
      if not exists(backbone_affine_mask):
        n_idx = residue_constants.atom_order['N']
        ca_idx = residue_constants.atom_order['CA']
        c_idx = residue_constants.atom_order['C']
        backbone_affine_mask = torch.all(
            torch.stack(
                (
                    coord_mask[..., c_idx], coord_mask[..., ca_idx], coord_mask[...,
                                                                                n_idx]
                ),
                dim=-1
            ) != 0,
            dim=-1
        )
      # backbone loss
      backbone_loss = sum(
          backbone_fape_loss(
              [x['frames'] for x in traj], backbone_affine, backbone_affine_mask
          )
      ) / len(traj)
      # sidechine loss
      atoms = traj[-1]['atoms']
      atom_affine, atom_affine_mask = (
          gt.get('atom_affine'), gt.get('atom_affine_mask')
      )
      if not exists(atom_affine_mask):
        assert 'atom_affine_exists' in gt, gt.keys()
        atom_affine_mask = gt['atom_affine_exists']

      if exists(atom_affine):
        assert exists(coords), gt.keys()
        # Renamed frames
        alt_is_better = functional.symmetric_ground_truth_find_optimal(
            atoms['coords'], gt['coord_exists'], coords, coord_mask, gt['coord_alt'],
            gt['coord_alt_mask'], gt['coord_is_symmetric']
        )

        def to_renamed(x, x_alt):
          if isinstance(x, tuple):
            assert isinstance(x_alt, tuple) and len(x) == 2
            return to_renamed(x[0], x_alt[0]), to_renamed(x[1], x_alt[1])

          shape = len(x.shape) - len(alt_is_better.shape)
          assert shape >= 0
          if shape > 0:
            ext = ' '.join(['()'] * shape)
            m = rearrange(alt_is_better, f'... i -> ... i {ext}')
          else:
            m = alt_is_better
          return (~m) * x + m * x_alt

        atom_affine = to_renamed(atom_affine, gt['atom_affine_alt'])
        coords = to_renamed(coords, gt['coord_alt'])
        coord_mask = to_renamed(coord_mask, gt['coord_alt_mask'])

      sidechain_loss = sidechain_fape_loss(
          atoms['frames'], atom_affine, atom_affine_mask, atoms['coords'], coords,
          coord_mask
      )

      sidechain_w = self.params.get('sidechain_w', 0.5)
      assert 0 <= sidechain_w <= 1
      return (1. - sidechain_w) * backbone_loss + sidechain_w * sidechain_loss

    def torsion_angle_loss(traj, gt, epsilon=1e-6):
      def yield_norm_angle_loss(pred_angles_list):
        for i, pred_angles in enumerate(pred_angles_list):
          angle_norm = torch.sqrt(epsilon + torch.sum(pred_angles**2, dim=-1))
          errors = torch.abs(angle_norm - 1.)
          avg_error = torch.mean(errors)
          logger.debug('FoldingHead.loss(norm_angle_loss: %d): %s', i, avg_error)
          yield avg_error

      def yield_pred_angle_loss(pred_angles_list, true_angles):
        for i, pred_angles in enumerate(pred_angles_list):
          pred_angles = functional.l2_norm(pred_angles)
          errors = torch.sum((pred_angles - true_angles)**2, dim=-1)
          yield errors

      pred_angles_list = [x['atoms']['angles'] for x in traj]
      # angle norm loss
      norm_loss = sum(yield_norm_angle_loss(pred_angles_list)) / len(traj)

      # angle pred loss
      pred_loss = []
      if 'torsion_angles_mask' in gt:
        if 'torsion_angles' in gt:
          pred_loss.append(
              sum(yield_pred_angle_loss(pred_angles_list, gt.get('torsion_angles'))) /
              len(traj)
          )
        if 'torsion_angles_alt' in gt:
          pred_loss.append(
              sum(
                  yield_pred_angle_loss(pred_angles_list, gt.get('torsion_angles_alt'))
              ) / len(traj)
          )
      angles_mask = gt.get('torsion_angles_mask')
      if exists(angles_mask):
        angles_mask[..., :3] = 0  # chi angle only
      if pred_loss:
        if len(pred_loss) == 2:
          pred_loss = functional.masked_mean(
              value=torch.minimum(*pred_loss), mask=angles_mask
          )
        elif len(pred_loss) == 1:
          pred_loss = functional.masked_mean(value=pred_loss[0], mask=angles_mask)
        logger.debug('FoldingHead.loss(pred_angle_loss): %s', pred_loss)
      else:
        pred_loss = .0
        logger.debug('FoldingHead.loss(pred_angle_loss): %s', pred_loss)

      return (
          self.params.get('angle_norm_w', 0.01) * norm_loss +
          self.params.get('angle_pred_w', 0.5) * pred_loss
      )

    assert 'traj' in value
    # loss
    loss = fape_loss(value['traj'], batch) + torsion_angle_loss(value['traj'], batch)

    return dict(loss=loss)


class PLDDTHead(nn.Module):
  """Head to predict the pLDDT to be used as a per-residue configence score.
    """
  def __init__(
      self,
      dim,
      num_channels=None,
      atoms_per_token=1,
      buckets_num=50,
      min_resolution=.0,
      max_resolution=sys.float_info.max
  ):
    super().__init__()
    dim, _ = commons.embedd_dim_get(dim)

    if atoms_per_token == 1:

      class TokenwiseBinPred(nn.Sequential):
        def __init__(self, *args):
          super().__init__(*args)

        def forward(self, act, batch, batch_size=None):
          del batch, batch_size
          return super().forward(act)

      num_channels = default(num_channels, dim)
      self.net = TokenwiseBinPred(
          nn.LayerNorm(dim), nn.Linear(dim, num_channels), nn.ReLU(),
          nn.Linear(num_channels, num_channels), nn.ReLU(),
          nn.Linear(num_channels, buckets_num)
      )
    else:

      class AtomwiseBinPred(nn.Module):
        def __init__(self, dim, bin_num, max_atoms):
          super().__init__()

          self.norm = nn.LayerNorm(dim)
          self.w = nn.Parameter(data=torch.empty(max_atoms, dim, bin_num))

        def forward(self, act, batch, batch_size=None):
          atom_to_token_idx = batch['atom_to_token_idx']
          if exists(batch_size):
            atom_to_token_idx = repeat(
                atom_to_token_idx, '... i -> ... n i', n=batch_size
            )
          act = functional.batched_gather(
              act, atom_to_token_idx, dim=-2, has_batch_dim=True
          )
          act = self.norm(act)
          atom_within_token_idx = batch['atom_within_token_idx']
          if exists(batch_size):
            atom_within_token_idx = repeat(
                atom_within_token_idx, '... i -> ... n i', n=batch_size
            )
          return torch.einsum(
              '... i d, ... i d c -> ... i c', act, self.w[atom_within_token_idx]
          )

      self.net = AtomwiseBinPred(dim, buckets_num, atoms_per_token)
    self.atoms_per_token = atoms_per_token
    self.buckets_num = buckets_num

    self.min_resolution = min_resolution
    self.max_resolution = max_resolution

  def forward(self, headers, representations, batch):
    if 'folding' in headers and 'act' in headers['folding']:
      x = headers['folding']['act']
    else:
      x = representations['single']

    batch_size = None
    if 'folding' in headers:
      batch_size = headers['folding'].get('batch_size')

    ret = dict(logits=self.net(x, batch, batch_size=batch_size), batch_size=batch_size)
    if batch.get('compute_loss', self.training):
      assert 'folding' in headers and 'coords' in headers['folding']
      ret.update(coords=headers['folding']['coords'])
    return ret

  def loss(self, value, batch):
    assert 'coords' in value and 'logits' in value

    # Shape (b, l, d)
    pred_points = value['coords']

    if 'coord' in batch:
      # Shape (b, l, d) and (b, l)
      true_points, points_mask = batch['coord'], batch['coord_mask']
    else:
      with torch.no_grad():
        true_points = pred_points
      points_mask = torch.ones(
          pred_points.shape[:-1], device=pred_points.device, dtype=torch.bool
      )

    batch_size = value.get('batch_size')
    ca_idx = residue_constants.atom_order['CA']
    if self.atoms_per_token == 1:
      pred_cdist = torch.cdist(pred_points[..., ca_idx, :], pred_points[..., ca_idx, :])
      true_cdist = torch.cdist(true_points[..., ca_idx, :], true_points[..., ca_idx, :])
      cdist_mask = lddt_mask(points_mask[..., ca_idx])
      points_mask = points_mask[..., ca_idx]
    else:
      atom_to_token_idx, atom_within_token_idx = map(
          lambda key: batch[key], ('atom_to_token_idx', 'atom_within_token_idx')
      )
      x_true, x_mask = atom_layout.flatten(
          atom_to_token_idx, atom_within_token_idx, true_points, points_mask
      )

      if exists(batch_size):
        x_pred = atom_layout.flatten(
            repeat(atom_to_token_idx, '... i -> ... m i', m=batch_size),
            repeat(atom_within_token_idx, '... i -> ... m i', m=batch_size),
            pred_points
        )
      else:
        x_pred = atom_layout.flatten(
            atom_to_token_idx, atom_within_token_idx, pred_points
        )
      pred_cdist = torch.cdist(x_pred, pred_points[..., ca_idx, :])
      true_cdist = torch.cdist(x_true, true_points[..., ca_idx, :])
      cdist_mask = atom_layout.unflatten(
          repeat(atom_to_token_idx, '... i -> ... i j', j=x_mask.shape[-1]),
          repeat(atom_within_token_idx, '... i -> ... i j', j=x_mask.shape[-1]),
          coord_mask=lddt_mask(x_mask)
      )[..., ca_idx]
      if exists(batch_size):
        true_cdist = true_cdist[..., None, :, :]
        cdist_mask = cdist_mask[..., None, :, :]
      points_mask = x_mask

    with torch.no_grad():
      # Shape (..., l)
      lddt_ca = functional.lddt(
          pred_cdist, true_cdist, cdist_mask, cutoff=lddt_cutoff(batch['seq'])
      )
      # protect against out of range for lddt_ca == 1
      bin_index = torch.clamp(
          torch.floor(lddt_ca * self.buckets_num).long(), max=self.buckets_num - 1
      )
      labels = F.one_hot(bin_index, self.buckets_num)

    errors = softmax_cross_entropy(labels=labels, logits=value['logits'])

    # Filter by resolution
    mask = torch.logical_and(
        self.min_resolution <= batch['resolution'],
        batch['resolution'] < self.max_resolution
    )
    points_mask = torch.einsum('...,... i -> ... i', mask, points_mask)
    if exists(batch_size):
      points_mask = points_mask[..., None, :]
    loss = torch.sum(errors * points_mask) / (1e-6 + torch.sum(points_mask))
    logger.debug('LDDTHead.loss: %s', loss)
    return dict(loss=loss)


class PAEHead(nn.Module):
  """Head for protein-protein interaction
    """
  def __init__(
      self,
      dim,
      buckets_num=64,
      buckets_first_break=0.,
      buckets_last_break=31.,
      min_resolution=.0,
      max_resolution=sys.float_info.max
  ):
    super().__init__()
    _, dim = commons.embedd_dim_get(dim)

    buckets = torch.linspace(
        buckets_first_break, buckets_last_break, steps=buckets_num - 1
    )
    self.register_buffer('buckets', buckets, persistent=False)
    self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, buckets_num, bias=False))

    self.num_buckets = buckets_num
    self.min_resolution = min_resolution
    self.max_resolution = max_resolution

  def forward(self, headers, representations, batch):
    assert 'folding' in headers and 'frames' in headers['folding']

    x = representations['pair']
    return dict(
        logits=self.net(x), breaks=self.buckets, frames=headers['folding']['frames']
    )

  def loss(self, value, batch):
    assert 'frames' in value and 'logits' in value

    # (1, num_bins - 1)
    breaks = value['breaks']
    # (1, num_bins)
    logits = value['logits']

    backbone_affine, backbone_affine_mask = (
        batch.get('backbone_affine'), batch.get('backbone_affine_mask')
    )
    if not exists(backbone_affine_mask):
      if 'coord_mask' in batch:
        coord_mask = batch['coord_mask']
      else:
        assert 'coord_exists' in gt
        coord_mask = batch['coord_exists']
      n_idx = residue_constants.atom_order['N']
      ca_idx = residue_constants.atom_order['CA']
      c_idx = residue_constants.atom_order['C']
      backbone_affine_mask = torch.all(
          torch.stack(
              (coord_mask[..., c_idx], coord_mask[..., ca_idx], coord_mask[..., n_idx]),
              dim=-1
          ) != 0,
          dim=-1
      )

    pred_frames = value['frames']
    with torch.no_grad():
      true_frames = default(backbone_affine, pred_frames)

    # Compute the squared error for each alignment.
    def to_local(affine):
      R, t = affine
      return torch.einsum(
          '... j w,... w h -> ... j h', t[..., None, :, :] - t[..., :, None, :], R
      )

    # Shape (num_res, num_res)
    # First num_res are alignment frames, second num_res are the residues.
    with torch.no_grad():
      ae_ca = torch.sum(
          torch.square(to_local(pred_frames) - to_local(true_frames)), dim=-1
      )
    sq_breaks = torch.square(breaks)
    true_bins = torch.sum(ae_ca[..., None] > sq_breaks, dim=-1)

    errors = softmax_cross_entropy(
        labels=F.one_hot(true_bins, self.num_buckets), logits=logits
    )

    # Filter by resolution
    mask = torch.logical_and(
        self.min_resolution <= batch['resolution'],
        batch['resolution'] < self.max_resolution
    )
    sq_mask = backbone_affine_mask[..., None] * backbone_affine_mask[..., None, :]
    sq_mask = torch.einsum('b,b ... -> b ...', mask, sq_mask)
    loss = torch.sum(errors * sq_mask) / (1e-8 + torch.sum(sq_mask))
    logger.debug('PAEHead.loss: %s', loss)
    return dict(loss=loss)


class PDEHead(nn.Module):
  """Head for predicted distance loss
    """
  def __init__(
      self,
      dim,
      buckets_num=64,
      buckets_first_break=0.,
      buckets_last_break=31.,
      min_resolution=.0,
      max_resolution=sys.float_info.max
  ):
    super().__init__()
    _, dim = commons.embedd_dim_get(dim)

    buckets = torch.linspace(
        buckets_first_break, buckets_last_break, steps=buckets_num - 1
    )
    self.register_buffer('buckets', buckets, persistent=False)
    self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, buckets_num, bias=False))

    self.buckets_num = buckets_num

    self.min_resolution = min_resolution
    self.max_resolution = max_resolution

  def forward(self, headers, representations, batch):
    assert 'folding' in headers and 'coords' in headers['folding']
    pairwise_repr = representations['pair']
    pde = self.net(
        pairwise_repr + rearrange(pairwise_repr, '... i j d -> ... j i d')  # symmetric
    )
    return {'logits': pde, 'coords': headers['folding']['coords']}

  def loss(self, value, batch):
    x_pred, logits = value['coords'], value['logits']
    x_true, x_mask = batch.get('coord'), batch.get('coord_mask')

    x_true = default(x_true, x_pred.detach())
    x_mask = default(x_mask, batch['coord_exists'])

    with torch.no_grad():
      ca_idx = residue_constants.atom_order['CA']
      x_pred = x_pred[..., ca_idx, :]
      x_true, x_mask = x_true[..., ca_idx, :], x_mask[..., ca_idx]

    assert 0 <= x_pred.dim() - x_true.dim() <= 1
    if x_pred.dim() > x_true.dim():  # batched
      x_true, x_mask = x_true[..., None, :, :], x_mask[..., None, :]

    true_bins = torch.sum(
        torch.unsqueeze(
            torch.abs(torch.cdist(x_pred, x_pred) - torch.cdist(x_true, x_true)), dim=-1
        ) < self.buckets, dim=-1
    )

    errors = softmax_cross_entropy(
        labels=F.one_hot(true_bins, self.buckets_num), logits=logits
    )

    # Filter by resolution
    mask = torch.logical_and(
        self.min_resolution <= batch['resolution'],
        batch['resolution'] < self.max_resolution
    )
    sq_mask = x_mask[..., None] * x_mask[..., None, :]
    sq_mask = torch.einsum('b,b ... -> b ...', mask, sq_mask)
    loss = torch.sum(errors * sq_mask) / (1e-8 + torch.sum(sq_mask))
    logger.debug('PDEHead.loss: %s', loss)
    return dict(loss=loss)


class PairingHead(nn.Module):
  """Head to predict a nucleic acid base pairing.
    """
  def __init__(self, dim, alpha=0.5, focal_loss=0):
    super().__init__()
    _, dim = commons.embedd_dim_get(dim)

    # NOTE: 0 for unpaired
    self.net = nn.Sequential(
        nn.LayerNorm(dim), nn.Linear(dim, len(residue_constants.bptypes))
    )
    # NOTE: https://nakb.org/ndbmodule/bp-catalog/
    # pairing = torch.zeros(
    #     len(residue_constants.restypes_with_x), 3, dtype=torch.float32
    # )
    # a, c, g, u = [
    #     residue_constants.restype_order_with_x[(b, residue_constants.RNA)]
    #     for b in 'acgu'
    # ]
    # for i, (b1, b2) in enumerate([(a, u), (c, g), (g, u)]):
    #   pairing[b1, i] = 1.0
    #   pairing[b2, i] = 1.0
    # self.register_buffer('pairing', pairing, persistent=False)

    self.alpha = alpha
    self.focal_loss = focal_loss

  def forward(self, headers, representations, batch):
    """Builds ParingHead module.

        Arguments:
         representations: Dictionary of representations, must contain:
           * 'pair': pair representation, shape [N_res, N_res, c_z].
         batch: Batch, unused.

        Returns:
         Dictionary containing:
           * logits: logits for distogram, shape [N_res, N_res, N_bins].
        """
    x = self.net(representations['pair'])
    x = (x + rearrange(x, '... i j d -> ... j i d')) * 0.5  # symmetrize

    # build constrains
    # 1. Only three types of nucleotide combinations can form base pairs
    # 2. No sharp loop within three bases. For any adjacent bases within a
    #    distance of three nucleotides, they cannot form pairs with each
    #    other. for all |i - j| < 4, M_ij = 0
    # m = F.one_hot(batch['seq'].long(), len(residue_constants.restypes_with_x)).float()
    # m = rearrange(m, '... i d -> ... i () d') + rearrange(m, '... j d -> ... () j d')
    # m = torch.any(
    #     torch.einsum('... i j d,d c -> ... i j c', m, self.pairing) >= 2, dim=-1
    # )
    m = torch.abs(
        batch['seq_index'][..., :, None] - batch['seq_index'][..., None, :]
    ) > 3
    # HACK: experience value
    mask_value = 1e4 if x.dtype == torch.float16 else 1e6  # max_neg_value(q)
    x = x.masked_fill(~m[..., None], -mask_value)

    l, d = x.shape[-2:]
    u = torch.zeros(x.shape[:-3] + (l, 1, d), dtype=x.dtype, device=x.device)
    v = torch.zeros(x.shape[:-3] + (1, l, d), dtype=x.dtype, device=x.device)
    w = torch.zeros(x.shape[:-3] + (l, l, 1), dtype=x.dtype, device=x.device)

    x = F.log_softmax(torch.cat((u, x), dim=-2), dim=-2)[..., 1:, :] + F.log_softmax(
        torch.cat((v, x), dim=-3), dim=-3
    )[..., 1:, :, :] + 2 * F.log_softmax(torch.cat((w, x), dim=-1), dim=-1)[..., 1:]

    return dict(logits=x)

  def loss(self, value, batch):
    """Log loss of a base pairing."""
    x = value['logits']
    assert len(x.shape) == 4
    l, eps = x.shape[-2], 1e-6

    # x = rearrange(x, '... i j d -> ... i (j d)')
    if 'sta' in batch:
      y = rearrange(
          F.one_hot(batch['sta'].long(), l + 1)[..., 1:], '... i d j -> ... i j d'
      )
      with accelerator.autocast(enabled=False):
        probs = torch.clamp(
            1. - torch.exp(
                torch.sum(
                    torch.log(torch.clamp(1. - torch.exp(x.float()), min=eps, max=1.)),
                    dim=-1
                )
            ),
            min=eps,
            max=1.
        )
        targets = torch.any(y, dim=-1).float()
        errors = sigmoid_cross_entropy(probs, targets, gammar=self.focal_loss)

        assert 'sta_type_mask' in batch
        if torch.any(batch['sta_type_mask']):
          assert y.shape[-1] == x.shape[-1]
          errors = (1. - self.alpha) * errors + self.alpha * torch.sum(
              y.float() * x.float(), dim=-1
          ) * batch['sta_type_mask']
    else:
      with torch.no_grad():
        y = torch.exp(x)
      errors = torch.sum(F.kl_div(x, y, reduction='none'), dim=-1)

    errors = torch.sum(errors, dim=-1)

    avg_error = functional.masked_mean(value=errors, mask=batch['mask'], epsilon=1e-6)
    logger.debug('PairingHead.loss: %s', avg_error)
    return dict(loss=avg_error)


class RobertaLMHead(nn.Module):
  """Head for Masked Language Modeling
    """
  def __init__(self, dim, loss_min=None, loss_max=None):
    super().__init__()

    dim, _ = commons.embedd_dim_get(dim)
    self.project = nn.Sequential(
        nn.Linear(dim, dim), nn.GELU(), nn.LayerNorm(dim),
        nn.Linear(dim, len(residue_constants.restypes_with_x))
    )
    self.loss_min = loss_min
    self.loss_max = loss_max

  def forward(self, headers, representations, batch):
    assert 'single' in representations
    return dict(logits=self.project(representations['single']))

  def loss(self, value, batch):
    assert 'bert_mask' in batch
    assert 'logits' in value and 'true_seq' in batch

    logits, labels = value['logits'], batch['true_seq']
    #mask = rearrange(batch['bert_mask'], 'b l -> b l ()')
    mask = batch['bert_mask']

    errors = softmax_cross_entropy(
        labels=F.one_hot(labels, logits.shape[-1]), logits=logits
    )

    avg_error = functional.masked_mean(value=errors, mask=mask, epsilon=1e-6)
    logger.debug('RobertaLMHead.loss: %s', avg_error)
    if exists(self.loss_min) or exists(self.loss_max):
      avg_error = torch.clamp(avg_error, min=self.loss_min, max=self.loss_max)
    return dict(loss=avg_error)


class MetricDict(dict):
  def __add__(self, o):
    n = MetricDict(**self)
    for k in o:
      if k in n:
        n[k] = n[k] + o[k]
      else:
        n[k] = o[k]
    return n

  def __mul__(self, o):
    n = MetricDict(**self)
    for k in n:
      n[k] = n[k] * o
    return n

  def __truediv__(self, o):
    n = MetricDict(**self)
    for k in n:
      n[k] = n[k] / o
    return n

  def all_reduce_sum(self):
    """Sum tensor values across distributed ranks in-place (no-op single-process).

    Used to aggregate sharded eval metrics: each rank sums its shard, then the
    sums are added across ranks before dividing by the global sample count.
    """
    for k, v in self.items():
      if isinstance(v, MetricDict):
        v.all_reduce_sum()
      elif isinstance(v, torch.Tensor):
        accelerator.all_reduce_sum(v)
    return self


class MetricDictHead(nn.Module):
  """Head to calculate metrics
    """
  def __init__(self, dim, **kwargs):
    super().__init__()
    del dim

    self.params = kwargs

  def forward(self, headers, representations, batch):
    metrics = MetricDict()
    with torch.no_grad():
      if 'distogram' in headers and 'pseudo_beta' in batch:
        assert 'logits' in headers['distogram'] and 'breaks' in headers['distogram']
        logits, breaks = headers['distogram']['logits'], headers['distogram']['breaks']
        positions = batch['pseudo_beta']
        mask = batch['pseudo_beta_mask']

        cutoff = self.params.get('contact_cutoff', 8.0)
        t = torch.sum(breaks <= cutoff)
        pred = F.softmax(logits, dim=-1)
        pred = torch.sum(pred[..., :t + 1], dim=-1)
        truth = torch.cdist(positions, positions, p=2)
        metrics['contact'] = MetricDict()
        for b in range(truth.shape[0]):
          precision_list = functional.contact_precision(
              pred[b],
              truth[b],
              mask=mask[b],
              ratios=self.params.get('contact_ratios'),
              ranges=self.params.get('contact_ranges'),
              cutoff=cutoff
          )
          for (i, j), ratio, precision in precision_list:
            i, j = default(i, 0), default(j, 'inf')
            k = f'[{i},{j})_{ratio}'
            if k in metrics['contact']:
              metrics['contact'][k] = torch.cat(
                  (metrics['contact'][k], precision), dim=-1
              )
            else:
              metrics['contact'][k] = precision
        if '[24,inf)_1' in metrics['contact']:
          logger.debug(
              'MetricDictHead.contact.[24,inf]@L: %s', metrics['contact']['[24,inf)_1']
          )
      if (
          'profile' in headers or 'coevolution' in headers
      ) and 'sequence_profile' in batch:
        labels, label_mask = batch['sequence_profile'], 1.0
        if 'sequence_profile_mask' in batch:
          label_mask = batch['sequence_profile_mask']

        mask = batch['mask']
        if 'profile' in headers:
          assert 'logits' in headers['profile']
          logits = headers['profile']['logits']
          sim = softmax_cosine_similarity(logits=logits, labels=labels, mask=label_mask)
          avg_sim = functional.masked_mean(value=sim, mask=mask)
          logger.debug('MetricDictHead.profile.cosine: %s', avg_sim)
          metrics['profile'] = MetricDict()
          metrics['profile']['cosine'] = avg_sim
        if 'coevolution' in headers:
          metrics['coevolution'] = MetricDict()

          assert 'logits' in headers['coevolution']
          if 'mask' in headers['coevolution']:
            label_mask = headers['coevolution']['mask']
          prob = F.softmax(headers['coevolution']['logits'], dim=-1)

          pred = torch.sum(prob, dim=-3)
          pred = pred / (torch.sum(pred, dim=-1, keepdim=True) + 1e-6)
          sim = F.cosine_similarity(pred * label_mask, labels * label_mask, dim=-1)
          avg_sim = functional.masked_mean(value=sim, mask=mask)
          logger.debug('MetricDictHead.coevolution.cosine: %s', avg_sim)
          metrics['coevolution']['cosine'] = avg_sim

          if 'msa' in batch:
            num_class = prob.shape[-1]

            pred = torch.argmax(prob, dim=-1)
            mask = F.one_hot(batch['msa'].long(), num_classes=num_class) * label_mask
            if 'msa_mask' in batch:
              mask = torch.einsum('b m i c,b m i -> b m i c', mask, batch['msa_mask'])
            avg_sim = functional.masked_mean(
                value=F.one_hot(pred, num_classes=num_class), mask=mask
            )
            logger.debug('MetricDictHead.coevolution.identity: %s', avg_sim)
            metrics['coevolution']['identity'] = avg_sim

            errors = -torch.sum(mask * torch.log(prob + 10e-8), dim=-1)
            avg_error = torch.exp(
                functional.masked_mean(value=errors, mask=torch.sum(mask, dim=-1))
            )
            logger.debug('MetricDictHead.coevolution.perplexity: %s', avg_error)
            metrics['coevolution']['perplexity'] = avg_error

      if 'sequence' in headers:
        assert 'logits' in headers['sequence']
        prob = F.softmax(headers['sequence']['logits'], dim=-1)

        metrics['sequence'] = MetricDict()

        num_class = prob.shape[-1]
        mask = F.one_hot(
            batch.get('seq_true', batch['seq']).long(), num_classes=num_class
        )
        mask = mask * batch['mask'][..., None]
        if exists(headers['sequence'].get('batch_size')):
          mask = mask[..., None, :, :]

        pred = torch.amax(prob, keepdim=True, dim=-1)
        avg_p = torch.mean(functional.masked_mean(value=pred, mask=mask, dim=(-1, -2)))
        logger.debug('MetricDictHead.sequence.confidence: %s', avg_p)
        metrics['sequence']['confidence'] = avg_p

        pred = torch.argmax(prob, dim=-1)
        avg_sim = torch.mean(
            functional.masked_mean(
                value=F.one_hot(pred, num_classes=num_class), mask=mask, dim=(-1, -2)
            )
        )
        logger.debug('MetricDictHead.sequence.identity: %s', avg_sim)
        metrics['sequence']['identity'] = avg_sim

        errors = -torch.sum(mask * torch.log(prob + 10e-8), dim=-1)
        avg_error = torch.exp(
            torch.mean(
                functional.masked_mean(
                    value=errors, mask=torch.sum(mask, dim=-1), dim=-1
                )
            )
        )
        logger.debug('MetricDictHead.sequence.perplexity: %s', avg_error)
        metrics['sequence']['perplexity'] = avg_error

      if 'folding' in headers and 'coords' in headers['folding'] and (
          'coord_mask' in batch or 'coord_exists' in batch
      ):
        points, point_mask = headers['folding']['coords'], batch.get(
            'coord_exists', batch.get('coord_mask')
        )
        assert exists(point_mask)
        if 'coord' in batch:
          ca_idx = residue_constants.atom_order['CA']
          # Shape (b, l, d)
          pred_cdist = torch.cdist(points[..., ca_idx, :], points[..., ca_idx, :])
          true_cdist = torch.cdist(
              batch['coord'][..., ca_idx, :], batch['coord'][..., ca_idx, :]
          )
          cdist_mask = lddt_mask(point_mask[..., ca_idx])

          # Shape (b, l)
          lddt_ca = functional.lddt(
              pred_cdist, true_cdist, cdist_mask, cutoff=lddt_cutoff(batch['seq'])
          )
          avg_lddt_ca = functional.masked_mean(
              value=lddt_ca, mask=point_mask[..., ca_idx]
          )
          metrics['lddt'] = avg_lddt_ca
          logger.debug('MetricDictHead.lddt: %s', avg_lddt_ca)

      if 'violation' in headers and ('coord_mask' in batch or 'coord_exists' in batch):
        metrics['violation'] = MetricDict()

        ca_ca_distance_error = headers['violation']['ca_ca_distance_error']
        metrics['violation']['ca_ca_distance'] = ca_ca_distance_error
        logger.debug(
            'MetricDictHead.violation.ca_ca_distance: %s', ca_ca_distance_error
        )

        between_residue_bond = functional.masked_mean(
            mask=batch['mask'], value=headers['violation']['per_residue_violation_mask']
        )
        metrics['violation']['between_residue_bond'] = between_residue_bond
        logger.debug(
            'MetricDictHead.violation.between_residue_bond: %s', between_residue_bond
        )

        between_residue_clash = functional.masked_mean(
            mask=batch['mask'],
            value=torch.amax(
                headers['violation']['between_residue_per_atom_clash_mask'], dim=-1
            )
        )
        metrics['violation']['between_residue_clash'] = between_residue_clash
        logger.debug(
            'MetricDictHead.violation.between_residue_clash: %s', between_residue_clash
        )

        within_residue_clash = functional.masked_mean(
            mask=batch['mask'],
            value=torch.amax(
                headers['violation']['within_residue_per_atom_clash_mask'], dim=-1
            )
        )
        metrics['violation']['within_residue_clash'] = within_residue_clash
        logger.debug(
            'MetricDictHead.violation.within_residue_clash: %s', within_residue_clash
        )

    return dict(loss=metrics) if metrics else None


class FitnessHead(nn.Module):
  """Head to predict fitness.
    """
  def __init__(
      self,
      dim,
      mask='-',
      log_softmax=False,
      softplus=False,
      prior_w=0.,
      prior_b=None,
      pooling='sum',
      alpha=None,
      task_model=None,
      task_num=1,
      task_weight=None,
      task_dim_hidden=None,
      num_var_as_ref=0,
      label_threshold=0.,
      label_epsilon=0.,
      pos_weight=None,
      gij_guidance=0,
      gij_cutoff=6,
      gij_noise=0.15,
      focal_loss=0.,
      shard_size=2048
  ):
    super().__init__()
    dim_single, _ = commons.embedd_dim_get(dim)

    self.task_num = task_num
    if not exists(task_weight):
      task_weight = [1.] * task_num
    assert len(task_weight) == task_num
    task_weight = torch.as_tensor(task_weight)
    self.register_buffer('task_weight', task_weight, persistent=False)
    if exists(task_model):
      assert task_model in ('MMoE', )
      dim_hidden = default(task_dim_hidden, dim_single)
      self.task_gating = nn.Sequential(
          nn.Linear(dim_single, dim_hidden), nn.GELU(), nn.LayerNorm(dim_hidden),
          nn.Linear(dim_hidden, task_num, bias=False)
      )
    else:
      self.task_gating = None

    # log(\pi_{\theta}(s_w|s)/\pi_{\theat}(s_l|s)) strictly.
    self.log_softmax = log_softmax
    if softplus:  # ensure that \sigma >= 0
      assert prior_w >= 0
      self.sigma = nn.Parameter(
          torch.log(torch.exp(torch.full((task_num, ), max(prior_w, 1e-4))) - 1.)
      )
    else:
      self.sigma = nn.Parameter(torch.full((task_num, ), prior_w))
    self.softplus = softplus
    self.prior_b = prior_b

    m = functional.make_mask(residue_constants.restypes_with_x_and_gap, mask)
    self.register_buffer('mask', m, persistent=False)

    assert pooling in ('sum', 'mean')
    self.pooling = pooling

    assert num_var_as_ref >= 0
    self.num_var_as_ref = num_var_as_ref
    self.label_threshold = label_threshold
    self.label_epsilon = label_epsilon
    if exists(pos_weight):
      self.register_buffer(
          'pos_weight', torch.full((task_num, ), pos_weight), persistent=False
      )
    else:
      self.pos_weight = None
    self.alpha = alpha

    # gating guided by inter-chain contact
    self.gij_guidance = gij_guidance
    self.gij_cutoff = gij_cutoff
    self.gij_noise = gij_noise

    self.focal_loss = focal_loss
    self.shard_size = env('profold2_fitness_shard_size', defval=shard_size, dtype=int)
    self.return_motifs = env('profold2_fitness_return_motifs', defval=True, dtype=bool)

  def predict(self, variant_logit, variant_mask, gating=None):
    if exists(gating):
      variant_logit = variant_logit * gating
    if self.pooling == 'sum':
      variant_logit = torch.sum(variant_logit * variant_mask, dim=-2)
    else:
      assert self.pooling == 'mean'
      variant_logit = functional.masked_mean(
          value=variant_logit, mask=variant_mask, dim=-2
      )
    w = self.sigma
    if self.softplus:
      w = F.softplus(w)
      if exists(self.prior_b):
        w = w + self.prior_b
    elif exists(self.prior_b):
      w = torch.clamp(w, min=self.prior_b)
    return w * variant_logit

  def forward(self, headers, representations, batch):
    assert 'coevolution' in headers
    num_class = self.mask.shape[0]
    eij, ei = headers['coevolution']['wij'], headers['coevolution']['bi']
    if 'wab' in headers['coevolution']:
      wab = headers['coevolution']['wab']
    else:
      wab = None

    def _hamiton_run(variant, variant_mask):
      variant = (F.one_hot(variant.long(), num_class) * variant_mask[..., None]).float()
      if exists(wab):
        hi = torch.einsum(
            '... m j t d,... i j q,q c d,d -> ... m i t c', variant, eij, wab, self.mask
        )
      else:
        hi = torch.einsum(
            '... m j t d,... i j c d,d -> ... m i t c', variant, eij, self.mask
        )
      motifs = rearrange(ei, '... i c -> ... () i () c') + hi
      if self.log_softmax:
        logits = torch.einsum(
            '... i t c,... i t c -> ... i t', F.log_softmax(motifs, dim=-1), variant
        )
      else:
        logits = torch.einsum('... i t c,... i t c -> ... i t', motifs, variant)
      if self.return_motifs:
        return motifs, logits
      return None, logits

    def _hamiton_cat(logits):
      motifs, logits = zip(*logits)
      motifs = torch.cat(motifs, dim=-4) if self.return_motifs else None
      logits = torch.cat(logits, dim=-3)
      return motifs, logits

    if 'variant' in batch:
      variant = batch['variant']
      variant_mask = batch['variant_mask']
    else:
      assert 'seq' in batch
      variant = batch['seq'][..., None, :]
      variant_mask = batch['mask'][..., None, :]

    variant, variant_mask = variant[..., None], variant_mask[..., None]
    if 'variant_task_mask' in batch:
      variant_mask = batch['variant_task_mask']

    motifs, logits = functional.sharded_apply(
        _hamiton_run, [variant, variant_mask],
        shard_size=None if self.training else self.shard_size,
        shard_dim=1,
        cat_dim=_hamiton_cat
    )

    r = dict(logits=logits)
    if exists(self.task_gating):
      gating = F.sigmoid(self.task_gating(representations['single']))
    else:
      gating = None
    r.update(gating=gating)
    if not self.training:
      variant_mask = variant_mask * variant_mask[..., :1, :, :]
      variant_logit = logits - logits[..., :1, :, :]
      variant_logit = self.predict(
          variant_logit, variant_mask, gating=gating[..., None, :, :]
      )
      r.update(variant_logit=variant_logit)

    if exists(motifs):
      r.update(motifs=motifs)
    return r

  def loss(self, value, batch):
    logits, logits_ref = value['logits'], None
    gating = value.get('gating')
    num_class = self.mask.shape[0]

    loss = MetricDict()

    if self.gij_guidance > 0 and 'pseudo_beta' in batch:
      positions = batch['pseudo_beta']
      mask = batch['pseudo_beta_mask']
      seq_color = batch["seq_color"]
      assert positions.shape[-1] == 3

      targets = F.sigmoid(self.gij_cutoff - torch.cdist(positions, positions))
      targets = targets * mask[..., :, None] * mask[..., None, :] * (
          seq_color[..., :, None] != seq_color[..., None, :]
      ) * (targets >= self.gij_noise)
      targets = repeat(targets, "...->... t", t=self.task_num)
      if 'variant_task_mask' in batch:
        variant_task_mask = batch['variant_task_mask'][..., 0, :, :]
        targets = targets * (
            variant_task_mask[..., :, None, :] * variant_task_mask[..., None, :, :]
        )
      targets = torch.clamp(
          1. - torch.exp(
              torch.sum(torch.log(torch.clamp(1 - targets, min=1e-10, max=1.)), dim=-2)
          ), min=0
      )

      mask = mask[..., None] * torch.any(
          seq_color[..., :, None] != seq_color[..., None, :], dim=-1, keepdim=True
      )
      if 'variant_task_mask' in batch:
        mask = mask * batch['variant_task_mask'][..., 0, :, :]

      logger.debug(
          'FitnessHead.gij.loss.targets: %s', torch.sum(targets >= 0.5, dim=-2)
      )
      logger.debug('FitnessHead.gij.loss.masked: %s', torch.sum(mask, dim=-2))

      errors = sigmoid_cross_entropy(gating, targets, gammar=self.focal_loss)
      loss['gij'] = functional.masked_mean(value=errors, mask=mask, epsilon=1e-6)
      logger.debug('FitnessHead.gij.loss: %s', loss['gij'])

    if 'variant' in batch:
      variant_mask = batch['variant_mask']
      variant_label = batch['variant_label']
      variant_label_mask = batch['variant_label_mask']

      if exists(self.alpha) and self.alpha > 0:
        # predict motifs
        motifs = value['motifs']
        labels = F.one_hot(batch['variant'].long(), num_class)

        with accelerator.autocast(enabled=False):
          errors = softmax_cross_entropy(
              labels=labels[..., None, :],
              logits=motifs.float(),
              mask=self.mask,
              gammar=self.focal_loss
          )
        if 'variant_task_mask' in batch:
          motif_mask = batch['variant_task_mask'] * rearrange(
              variant_label > self.label_threshold, '... m t -> ... m () t'
          )
        else:
          motif_mask = ((variant_label > self.label_threshold) &
                        variant_label_mask) | (~variant_label_mask)
          motif_mask = torch.all(motif_mask, dim=-1, keepdim=True) * variant_mask
          motif_mask = motif_mask[..., None]
        loss['motif'] = functional.masked_mean(value=errors, mask=motif_mask)
        logger.info('FitnessHead.motifs.loss: %s', loss['motif'])

      if self.num_var_as_ref > 0:
        # minimum of variants in batch
        label_mask = torch.sum(variant_mask, dim=-1) > 0
        label_num = torch.amin(torch.sum(label_mask, dim=-1))

        num_var_as_ref = min(self.num_var_as_ref, label_num)
        if num_var_as_ref > 0:
          variant_weight = (
              torch.any(
                  (variant_label > self.label_threshold) * variant_label_mask, dim=-1
              )
          ) * label_mask

      if 'variant_task_mask' in batch:
        variant_mask = batch['variant_task_mask']
      else:
        variant_mask = variant_mask[..., None]

      if self.num_var_as_ref > 0:
        if num_var_as_ref > 0:
          *b, m, n, t = logits.shape
          # sample reference based on variant_label
          ref_idx = torch.reshape(
              torch.multinomial(
                  torch.reshape(variant_weight + 1e-3, (math.prod(b + [m]) // m, m)),
                  num_var_as_ref,
                  replacement=False
              ),
              b + [num_var_as_ref]
          )
          ref_idx = torch.cat(
              (torch.zeros(*b, 1, dtype=ref_idx.dtype, device=logits.device), ref_idx),
              dim=-1
          )
          logger.debug('FitnessHead.ref_idx: %s', ref_idx)

          gather_dim = -3 % len(ref_idx.shape)
          logits_ref = torch.gather(
              logits, gather_dim, repeat(ref_idx, '... m -> ... m i t', i=n, t=t)
          )
          mask_ref = torch.gather(
              variant_mask,
              gather_dim,
              repeat(
                  ref_idx,
                  '... m -> ... m i t',
                  i=variant_mask.shape[-2],
                  t=variant_mask.shape[-1]
              )
          )
          label_ref = torch.gather(
              variant_label,
              gather_dim,
              repeat(ref_idx, '... m -> ... m t', t=self.task_num)
          )
          label_mask_ref = torch.gather(
              variant_label_mask,
              gather_dim,
              repeat(ref_idx, '... m -> ... m t', t=self.task_num)
          )
    else:
      variant_mask = rearrange(torch.zeros_like(batch['mask']), '... i -> ... () i ()')
      b = variant_mask.shape[:-2]
      variant_label = torch.ones(*b, self.task_num, device=variant_mask.device)
      variant_label_mask = torch.zeros(*b, self.task_num, device=variant_mask.device)

    if not exists(logits_ref):
      logits_ref = logits[..., :1, :, :]
      mask_ref = variant_mask[..., :1, :, :]
      label_ref = variant_label[..., :1, :]
      label_mask_ref = variant_label_mask[..., :1, :]

    # pairwise logistic loss
    variant_logit = logits[..., :, None, :, :] - logits_ref[..., None, :, :, :]
    variant_mask = variant_mask[..., :, None, :, :] * mask_ref[..., None, :, :, :]
    variant_label = variant_label[..., :, None, :] - label_ref[..., None, :, :]
    variant_label = torch.sign(variant_label
                              ) * (torch.abs(variant_label) > self.label_epsilon)
    variant_label = torch.clamp((1. + variant_label) / 2, min=0, max=1)
    variant_label_mask = (
        variant_label_mask[..., :, None, :] * label_mask_ref[..., None, :, :]
    )
    # variant_logit = torch.sum(variant_logit * variant_mask, dim=-1)
    variant_logit = self.predict(
        variant_logit, variant_mask, gating=gating[..., None, None, :, :]
    )
    logger.debug('FitnessHead.logit: %s', str(variant_logit))
    logger.debug('FitnessHead.label: %s', str(variant_label))
    with accelerator.autocast(enabled=False):
      errors = sigmoid_cross_entropy_with_logits(
          variant_logit.float(),
          variant_label.float(),
          alpha=self.pos_weight,
          gammar=self.focal_loss
      )
    loss['rank'] = functional.masked_mean(
        value=errors, mask=variant_label_mask * self.task_weight
    )
    logger.debug('FitnessHead.loss: %s', loss['rank'])
    loss['main'] = (
        self.gij_guidance * loss.get('gij', 0) + self.alpha * loss.get('motif', 0) +
        loss['rank']
    )
    return dict(loss=loss)


class SequenceDecoderHead(nn.Module):
  """Head to decode sequence from 3D-structure.
    """
  def __init__(
      self,
      dim,
      pairformer_depth=4,
      pairformer_head_num=(16, 4),
      pairformer_head_dim=(24, 32),
      pairformer_attn_dropout=0.,
      pairformer_ff_dropout=0.,
      pairformer_shard_size=None,
      dgram_bin_min=0,
      dgram_bin_max=32,
      dgram_bin_num=64,
      atom_noise_ratio=0.,
      atom_noise_level=0.,
      **kwargs
  ):
    super().__init__()

    dim_single, dim_pairwise = commons.embedd_dim_get(dim)

    dgram_breaks = torch.linspace(dgram_bin_min, dgram_bin_max, steps=dgram_bin_num)
    self.register_buffer('dgram_breaks', dgram_breaks, persistent=False)

    self.from_si = nn.Linear(
        (dgram_bin_num + 1) * residue_constants.atom14_type_num, dim_single
    )
    if pairformer_depth > 0:
      self.from_dij = nn.Linear(dgram_bin_num + 1, dim_pairwise)
      self.from_pos = diffusion.RelativePositionEncoding(dim_pairwise)

      self.pairformer = evoformer.Pairformer(
          depth=pairformer_depth,
          dim_single=dim_single,
          dim_pairwise=dim_pairwise,
          heads=pairformer_head_num,
          dim_head=pairformer_head_dim,
          attn_dropout=pairformer_attn_dropout,
          ff_dropout=pairformer_ff_dropout,
          **kwargs
      )
    self.to_si = nn.Sequential(
        nn.LayerNorm(dim_single),
        nn.Linear(dim_single, len(residue_constants.restypes_with_x), bias=False)
    )
    self.pairformer_shard_size = pairformer_shard_size
    self.pairformer_shard_size = env(
        'profold2_sequence_pairformer_shard_size',
        defval=pairformer_shard_size,
        dtype=int
    )
    self.atom_noise_ratio = atom_noise_ratio
    self.atom_noise_level = env(
        'profold2_sequence_atom_noise_level', defval=atom_noise_level, dtype=float
    )

  def forward(self, headers, representations, batch):
    batch_size = None

    # features
    atom_to_token_idx, atom_within_token_idx, atom_padding_token_idx = map(
        lambda key: batch[key],
        ('atom_to_token_idx', 'atom_within_token_idx', 'atom_padding_token_idx')
    )
    if 'diffusion' in headers:
      batch_size = headers['diffusion']['batch_size']
      if 'coords' in headers['diffusion']:  # inference
        coord = headers['diffusion']['coords']
        coord_mask = atom_layout.unflatten(
            atom_to_token_idx, atom_padding_token_idx, coord_mask=batch['ref_mask']
        )
        if exists(batch_size):
          coord_mask = repeat(coord_mask, '... i c -> ... n i c', n=batch_size)
      else:  # training
        x_true, x_mask = map(
            lambda key: headers['diffusion'][key].detach(), ('x_denoised', 'x_mask')
        )
        if exists(batch_size):
          atom_to_token_idx, atom_padding_token_idx = map(
              lambda t: repeat(t, '... i -> ... m i', m=batch_size),
              (atom_to_token_idx, atom_padding_token_idx)
          )
          x_mask = repeat(x_mask, '... i -> ... m i', m=batch_size)
        coord, coord_mask = atom_layout.unflatten(
            atom_to_token_idx, atom_padding_token_idx, x_true, x_mask
        )
      coord = coord.detach()  # torch.no_grad()
    else:
      x_true, x_mask = atom_layout.flatten(
          atom_to_token_idx, atom_within_token_idx, batch['coord'], batch['coord_mask']
      )
      coord, coord_mask = atom_layout.unflatten(
          atom_to_token_idx, atom_padding_token_idx, x_true, x_mask
      )


    # augment coord with eps * N(0, 1)
    if self.atom_noise_level > 0 and (
        not self.training or np.random.random() < self.atom_noise_ratio
    ):
      coord = coord + self.atom_noise_level * torch.randn_like(coord)

    ca_idx = residue_constants.atom_order['CA']
    # embedders: single - intra token
    bij = coord_mask[..., ca_idx:ca_idx + 1, None] * coord_mask[..., None, :]
    dij = functional.distogram_from_positions(
        self.dgram_breaks, coord[..., ca_idx:ca_idx + 1, :], coord
    ) * bij[..., None]
    single_repr = self.from_si(
        rearrange(
            torch.cat((dij, bij[..., None]), dim=-1), '... i u v d -> ... i (u v d)'
        )
    )
    if hasattr(self, 'pairformer'):
      # embedders: pair - inter token
      bij = coord_mask[..., :, None, ca_idx] * coord_mask[..., None, :, ca_idx]
      dij = functional.distogram_from_positions(
          self.dgram_breaks, coord[..., ca_idx, :]
      ) * bij[..., None]
      pairwise_repr = self.from_dij(torch.cat((dij, bij[..., None]), dim=-1))
      position_repr = self.from_pos(
          batch['seq_index'],
          batch['seq_color'],
          batch['seq_sym'],
          batch['seq_entity'],
          default(batch.get('token_index'), batch['seq_index']),
      )
      mask = batch['mask']
      if exists(batch_size):
        position_repr = position_repr[..., None, :, :, :]
        mask = repeat(mask, '... i -> ... n i', n=batch_size)
      # trunk
      pairwise_repr, single_repr = self.pairformer(
          pairwise_repr + position_repr,
          single_repr,
          mask=mask[..., :, None] * mask[..., None, :],
          seq_mask=mask,
          shard_size=self.pairformer_shard_size
      )

    return dict(logits=self.to_si(single_repr), batch_size=batch_size)

  def loss(self, value, batch):
    assert 'mask' in batch and 'seq' in batch
    assert 'logits' in value

    seq, mask = batch.get('seq_true', batch['seq']), batch['mask']
    if exists(value.get('batch_size')):
      seq, mask = seq[..., None, :], mask[..., None, :]
    labels = F.one_hot(seq.long(), num_classes=len(residue_constants.restypes_with_x))
    errors = softmax_cross_entropy(labels=labels, logits=value['logits'])
    avg_error = torch.mean(
        functional.masked_mean(value=errors, mask=mask, epsilon=1e-6, dim=-1)
    )
    logger.debug('SequenceDecoderHead.loss: %s', avg_error)

    return dict(loss=avg_error)


class SequenceProfileHead(nn.Module):
  """Head to predict sequence profile.
    """
  def __init__(self, dim, input_dim=None, single_repr=None, num_pivot=None):
    super().__init__()
    dim, _ = commons.embedd_dim_get(dim)

    if not exists(input_dim):
      input_dim = dim
    if not exists(single_repr):
      single_repr = 'struct_module'
    assert single_repr in ('struct_module', 'mlm')
    self.single_repr = single_repr
    self.num_pivot = num_pivot

    self.project = nn.Sequential(
        nn.Linear(input_dim, dim), nn.GELU(), nn.LayerNorm(dim),
        nn.Linear(dim, len(residue_constants.restypes_with_x_and_gap))
    )

  def forward(self, headers, representations, batch):
    assert 'sequence_profile' in batch

    if self.single_repr == 'mlm':
      assert 'mlm' in representations and 'representations' in representations['mlm']
      x = representations['mlm']['representations']
    else:
      x = representations['single']

    logits = self.project(x)
    return dict(logits=logits)

  def loss(self, value, batch):
    assert 'mask' in batch
    assert 'sequence_profile' in batch
    assert 'logits' in value

    logits, labels = value['logits'], batch['sequence_profile']
    mask = batch['mask']
    label_mask = None
    if 'sequence_profile_mask' in batch:
      label_mask = batch['sequence_profile_mask']

    errors = softmax_kl_diversity(labels=labels, logits=logits, mask=label_mask)

    errors, w = _make_dynamic_errors(errors, batch, self.num_pivot)
    avg_error = functional.masked_mean(value=errors, mask=mask, epsilon=1e-6)
    logger.debug('SequenceProfileHead.loss(%s): %s', w, avg_error)
    return dict(loss=avg_error)


class SmoothLDDTHead(nn.Module):
  """Head to calc the LDDT loss.
    """
  def __init__(
      self,
      dim,
      padding_atom_weight=0.,
      representative_atom_weight=1.,
      intertoken_atom_weight=1.,
      intratoken_atom_weight=1.,
      shard_size=None
  ):
    super().__init__()
    del dim

    assert 0 <= padding_atom_weight <= 1
    self.padding_atom_weight = padding_atom_weight
    self.representative_atom_weight = representative_atom_weight
    self.intertoken_atom_weight = intertoken_atom_weight
    self.intratoken_atom_weight = intratoken_atom_weight
    self.shard_size = shard_size

  def forward(self, headers, representations, batch):
    assert 'diffusion' in headers
    if self.training:
      return {
          key: headers['diffusion'][key]
          for key in ('x_true', 'x_mask', 'x_denoised', 'batch_size')
      }
    return None

  def loss(self, value, batch):
    x_pred, x_true, x_mask = value['x_denoised'], value['x_true'], value['x_mask']
    atom_to_token_idx, atom_within_token_mask, atom_repr_token_mask = map(
        lambda key: batch[key],
        ('atom_to_token_idx', 'atom_within_token_mask', 'atom_repr_token_mask')
    )
    seq = functional.batched_gather(
        batch['seq'], atom_to_token_idx, dim=-1, has_batch_dim=True
    )
    x_mask = x_mask * torch.where(atom_within_token_mask, 1.0, self.padding_atom_weight)
    x_mask = x_mask * torch.where(
        atom_repr_token_mask, self.representative_atom_weight, 1.0
    )

    # prepare true_cdist, cdist_mask and cutoff
    true_cdist = torch.cdist(x_true, x_true)
    cdist_mask = lddt_mask(x_mask) * torch.where(
        atom_to_token_idx[..., :, None] != atom_to_token_idx[..., None, :],
        self.intertoken_atom_weight,
        self.intratoken_atom_weight
    )
    cutoff = lddt_cutoff(seq)
    # append batch_size if required
    shard_size = None
    if exists(value.get('batch_size')):
      true_cdist, cdist_mask = true_cdist[..., None, :, :], cdist_mask[..., None, :, :]
      cutoff = cutoff[..., None, :, :]
      shard_size = self.shard_size

    lddt_fn = functools.partial(
        functional.lddt, per_residue=False, cutoff=cutoff, smooth=True
    )
    if exists(shard_size):
      lddt_fn = functools.partial(checkpoint, lddt_fn, use_reentrant=True)

    with accelerator.autocast(enabled=False):
      lddt_wrap = lambda x_pred: lddt_fn(
          torch.cdist(x_pred, x_pred), true_cdist.float(), cdist_mask
      )
      errors = 1. - functional.sharded_apply(
          lddt_wrap, [x_pred.float()], shard_size=shard_size, shard_dim=-3, cat_dim=-1
      )
      loss = torch.mean(errors)
    logger.debug('SmoothLDDTHead.loss: %s', loss)
    return dict(loss=loss)


class TMscoreHead(nn.Module):
  """Head to predict TM-score.
    """
  def __init__(self, dim, num_atoms=3):
    super().__init__()
    del dim

    self.num_atoms = num_atoms
    assert self.num_atoms in [3, 14]

  def forward(self, headers, representations, batch):
    assert 'folding' in headers and 'coords' in headers['folding']

    if 'coord' in batch and 'coord_mask' in batch:
      pred_points = rearrange(
          headers['folding']['coords'][..., :self.num_atoms, :],
          '... i c d -> ... (i c) d'
      )
      true_points = rearrange(
          batch['coord'][..., :self.num_atoms, :], '... i c d -> ... (i c) d'
      )
      coord_mask = rearrange(
          batch['coord_mask'][..., :self.num_atoms], '... i c -> ... (i c)'
      )
      with torch.no_grad():
        # rotate / align
        with accelerator.autocast(enabled=False):
          pred_points, true_points = functional.kabsch_align(
              pred_points.float(), true_points.float(), mask=coord_mask
          )
        n = torch.sum(batch['mask'], dim=-1, keepdim=True)
        tms = functional.tmscore(pred_points, true_points, n=n, mask=coord_mask)
      tms = torch.where(torch.any(coord_mask, dim=-1), tms, 0)
      logger.debug('TMscoreHead.loss: %s', tms)
      return dict(loss=tms)
    return None


class ViolationHead(nn.Module):
  """Head to structure violations.
    """
  def __init__(self, dim):
    super().__init__()
    del dim

  def forward(self, headers, representations, batch):
    ret = {}

    assert 'folding' in headers and 'coords' in headers['folding']
    seq, seq_index = batch['seq'], batch['seq_index']
    if 'coord_mask' in batch or 'coord_exists' in batch:
      points, point_mask = headers['folding']['coords'], batch.get(
          'coord_exists', batch.get('coord_mask')
      )
      assert exists(point_mask)
      # Both clash terms cover all molecule types (NA vdW radii + CCD
      # stereochem bounds filled, O3'-P bonded pair excluded in functional);
      # bond/angle/CA-distance terms use peptide geometry (protein only).
      full_mask = point_mask
      prot_mask = point_mask * residue_constants.is_prot(  # protein only
          batch['seq']
      )[..., None]

      ret.update(
          ca_ca_distance_error = functional.between_ca_ca_distance_loss(
              points, prot_mask, seq_index
          )
      )
      ret.update(
          functional.between_residue_bond_loss(points, prot_mask, seq_index, seq)
      )
      ret.update(
          functional.between_residue_clash_loss(points, full_mask, seq_index, seq)
      )
      ret.update(
          functional.within_residue_clash_loss(points, full_mask, seq_index, seq)
      )

    return ret

  def loss(self, value, batch):
    if 'coord_mask' in batch or 'coord_exists' in batch:
      loss = 0

      for key in (
          'c_n_bond_loss',
          'ca_c_n_angle_loss',
          'c_n_ca_angle_loss',
          'between_residue_clash_loss',
          'within_residue_clash_loss'
      ):
        logger.debug('ViolationHead.%s: %s', key, value[key])
        loss += value[key]

      return dict(loss=loss)
    return None


class HeaderBuilder:
  _headers = dict(
      coevolution=CoevolutionHead,
      confidence=ConfidenceHead,
      contact=ContactHead,
      distogram=DistogramHead,
      donfidence=DonfidenceHead,
      diffusion=DiffusionHead,
      fitness=FitnessHead,
      folding=FoldingHead,
      lddt=PLDDTHead,
      metric=MetricDictHead,
      pae=PAEHead,
      pde=PDEHead,
      pairing=PairingHead,
      profile=SequenceProfileHead,
      roberta=RobertaLMHead,
      sequence=SequenceDecoderHead,
      smooth=SmoothLDDTHead,
      tmscore=TMscoreHead,
      violation=ViolationHead
  )

  @staticmethod
  def build(dim, config, parent=None):
    def gen():
      for name, args, options in config:
        h = HeaderBuilder._headers[name](dim=dim, **args)
        # NOTE: compile the bound method, not the module, so state_dict keys
        # stay free of the OptimizedModule `_orig_mod.` prefix.
        if env(f'profold2_{name}_compile', defval=False, dtype=bool):
          # DDPOptimizer hijacks any compile inside DDP.forward and splits
          # the graph at bucket boundaries; a split inside IPA exposes float
          # constants as submodule outputs, which inductor rejects (torch
          # 2.9). Heads are submodule compiles, not whole-DDP compiles.
          from torch import _dynamo  # pylint: disable=import-outside-toplevel
          _dynamo.config.optimize_ddp = False
          h.forward = torch.compile(h.forward)
        if exists(parent) and isinstance(parent, nn.Module):
          parent.add_module(f'head_{name}', h)
        yield name, h, options

    if exists(config):
      return list(gen())
    return []
