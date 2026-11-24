import sys
import functools
import logging
import math

from Bio.Align import substitution_matrices
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from einops import rearrange, repeat

from profold2.common import residue_constants
from profold2.model import accelerator, commons, evoformer, functional, folding
from profold2.utils import default, env, exists

logger = logging.getLogger(__name__)


def label_smoothing(probs, num_class, alpha=1e-5):
  assert alpha <= 1 and num_class > 0
  return (1 - alpha) * probs + alpha / num_class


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


class DSWHead(nn.Module):
  """Head to predict an Alignment.
    """
  def __init__(
      self,
      dim,
      gap_open=0.5,
      gap_ext=0.1,
      tau=2.0,
      sinkhorn_iters=5,
      query_kernel_size=0,
      query_dim_hidden=None,
      profile_depth=0,
      profile_heads=6,
      profile_dim_head=32,
      profile_attn_dropout=0.15,
      profile_ff_dropout=0.,
      profile_cap=None,
      dtype=None,
  ):
    super().__init__()
    dim_single, dim_pairwise = commons.embedd_dim_get(dim)

    # Gap penalties stored as learnable parameters (kept positive via softplus).
    self.log_gap_open = nn.Parameter(torch.tensor(float(gap_open)))
    self.log_gap_ext = nn.Parameter(torch.tensor(float(gap_ext)))
    # Learned biases for leaving a query row / ref column unmatched.
    self.q_unmatched = nn.Parameter(torch.tensor(0.0))
    self.r_unmatched = nn.Parameter(torch.tensor(0.0))
    self.temperature = env('profold2_dsw_tau', defval=tau)
    self.sinkhorn_iters = sinkhorn_iters

    num_class = len(residue_constants.restypes_with_x_and_gap)
    if profile_depth > 0:
        self.preprocess = evoformer.MSAPairWeightedAveraging(
            profile_depth,
            dim_single=dim_single,
            dim_pairwise=dim_pairwise,
            heads=profile_heads,
            dim_head=profile_dim_head,
            attn_dropout=profile_attn_dropout,
            ff_dropout=profile_ff_dropout,
        )
        self.process = nn.Sequential(nn.LayerNorm(dim_single))
    else:
        self.preprocess = None
        self.process = nn.Sequential(
            nn.Linear(dim_single, dim_single), nn.GELU(), nn.LayerNorm(dim_single)
        )
    self.profile = nn.Linear(dim_single, num_class, bias=False)
    if query_kernel_size > 0:
        class QueryContextEncoder(nn.Module):
          def __init__(self, num_class, dim_hidden=None, kernel_size=3):
            super().__init__()

            assert kernel_size % 2 == 1 and kernel_size > 0
            padding = (kernel_size - 1) // 2

            dim_hidden = default(dim_hidden, num_class)
            self.conv1 = nn.Conv1d(
                num_class, dim_hidden, kernel_size=kernel_size, padding=padding
            )
            self.conv2 = nn.Conv1d(
                dim_hidden, num_class, kernel_size=kernel_size, padding=padding
            )
            self.norm = nn.LayerNorm(num_class)
            # Zero-init the residual branch so step 0 reproduces the one-hot
            # query exactly, i.e. the nn.Identity() path.
            commons.init_linear_(self.conv2)

          def forward(self, x):
            b = x.shape[:-2]

            h = rearrange(x, '... i d -> ... d i')
            h = h.reshape(-1, *h.shape[-2:])
            h = F.gelu(self.conv1(h))
            h = self.conv2(h)
            h = h.reshape(*b, *h.shape[-2:])
            h = rearrange(h, '... d i -> ... i d')

            # Normalise the branch only, not the sum: LayerNorm(0) == bias == 0,
            # so the residual keeps the one-hot scale instead of renormalising it.
            return x + self.norm(h)

        self.query = QueryContextEncoder(
            num_class, dim_hidden=query_dim_hidden, kernel_size=query_kernel_size
        )
    else:
        self.query = nn.Identity()
    self.penalty = nn.Linear(dim_single, 3, bias=False)
    commons.init_linear_(self.penalty)

    # Biologically grounded: BLOSUM62 ranges from -4 to +11, so [-10, 10] is reasonable
    self.profile_cap = profile_cap
    self.dtype = accelerator.dtype_from_string(env('profold2_dsw_dtype', defval=dtype))
    self.neg = -1e4

    self.shard_size = env('profold2_dsw_shard_size', defval=768)

  def align(self, profile, penalty, msa, mask, color, batch, return_P=True):
    def _dsw_run(msa, mask, color):
      def _dsw_ckpt(profile, penalty, msa, mask, color):
        num_class = profile.shape[-1]
        msa = F.one_hot(msa.long(), num_class).float() * mask[..., None]
        score, logP = functional.differentiable_smith_waterman(
            torch.einsum('... m u d,... j d -> ... m u j', self.query(msa), profile),
            mask = mask[..., :, None] * batch['mask'][..., None, None, :] * (
                color[..., :, None] == batch['seq_color'][..., None, None, :]
            ),
            penalty=penalty,
            gap_open=self.log_gap_open,
            gap_extend=self.log_gap_ext,
            q_unmatched=self.q_unmatched,
            r_unmatched=self.r_unmatched,
            temperature=self.temperature,
            sinkhorn_iters=self.sinkhorn_iters,
            sinkhorn_custom_bwd=env('profold2_dsw_sinkhorn_custom_bwd', defval=True),
            dtype=self.dtype,
            neg=self.neg,
        )
        msa = functional.soft_align_query(msa, logP[..., :-1, :-1].exp())
        if not return_P:
          logP = None
        return msa, score, logP

      if torch.is_grad_enabled():
        # NOTE: non-reentrant — _dsw_ckpt closes over DSWHead parameters, and
        # align() runs twice (DSWHead + FitnessHead) on the same profile/penalty.
        return checkpoint(
            _dsw_ckpt, profile, penalty, msa, mask, color, use_reentrant=False
        )
      return _dsw_ckpt(profile, penalty, msa, mask, color)

    def _dsw_cat(msa):
      msa, score, logP = zip(*msa)
      msa = torch.cat(msa, dim=-3)
      score = torch.cat(score, dim=-1)
      logP = torch.cat(logP, dim=-3) if return_P else None
      return msa, score, logP

    return functional.sharded_apply(
        _dsw_run, [msa, mask, color],
        shard_size=None if self.training else self.shard_size,
        shard_dim=-2,
        cat_dim=_dsw_cat,
    )

  def forward(self, headers, representations, batch):
    """Builds DSWHead module."""
    feat = representations['single']
    if exists(self.preprocess):
      feat = rearrange(
          self.preprocess(
              rearrange(representations['single'], '... i d -> ... () i d'),
              z=representations['pair'],
              mask=rearrange(batch['mask'], '... i -> ... () i'),
              z_mask=batch['mask'][..., :, None] * batch['mask'][..., None, :],
          ), '... m i d -> ... (m i) d'
      )
    feat = self.process(feat)
    profile, penalty = self.profile(feat), self.penalty(feat)
    profile = functional.softcap_tanh(profile, self.profile_cap)

    # pseudo msa if not exists
    if 'raw_msa' in batch and 'raw_msa_mask' in batch:
      msa, mask, color = batch['raw_msa'], batch['raw_msa_mask'], batch['raw_msa_c']
    else:
      assert 'seq' in batch
      msa, mask, color = (
          batch['seq'][..., None, :, :],
          batch['mask'][..., None, :],
          batch['seq_color'][..., None, :],
      )

    return_P = batch.get('compute_loss', self.training)
    return_P = return_P or env('profold2_dsw_return_P', defval=return_P)
    msa, score, logP = self.align(
        profile, penalty, msa, mask, color, batch, return_P=return_P
    )
    return dict(
        msa=msa, score=score, logP=logP, aligner=self, profile=profile, penalty=penalty
    )

  def overlap(self, logP, msa_p, mask_p=None):
    if exists(mask_p):
      mask_p = torch.cat(
          (mask_p, mask_p.new_ones(*mask_p.shape[:-1], 1)), dim=-1
      )  # [B, M, Lr, Lq + 1]
    mask_p = (msa_p[..., None] != -1) * (mask_p if exists(mask_p) else 1)  # pad value

    msa_p = F.one_hot((msa_p % logP.shape[-1]).long(), logP.shape[-1]).float()
    msa_p = torch.cat((msa_p, ~torch.any(msa_p > 0, dim=-2, keepdim=True)), dim=-2)
    msa_p[..., -1, -1] = 1  # query and reference are matched

    mask_p = torch.cat(
        (
            mask_p,
            mask_p.new_ones(
                (*mask_p.shape[:-2], 1, mask_p.shape[-1])
            ) * mask_p.any(dim=-2, keepdim=True),
        ), dim=-2
    )

    return functional.masked_mean(value=logP.exp(), mask=msa_p * mask_p)

  def check(self, msa_tilde, logP, msa, mask, msa_p=None, mask_p=None):
    # NOTE: mask_p is `[B, M, Lq, Lr]`, or any shape broadcastable to it: the `Lq`
    #   axis may be 1, while `Lr` must be the last axis (the dummy column is
    #   appended to it below).
    msa = F.one_hot(msa.long(), msa_tilde.shape[-1]).float()

    avg_align_error = 0
    if exists(logP) and exists(msa_p):
      if exists(mask_p):
        mask_p = torch.cat(
            (mask_p, mask_p.new_ones(*mask_p.shape[:-1], 1)), dim=-1
        )  # [B, M, Lq, Lr + 1]  (`Lq` may be 1)
      mask_p = (msa_p[..., None] != -1) * (mask_p if exists(mask_p) else 1)  # pad value

      msa_p = F.one_hot((msa_p % logP.shape[-1]).long(), logP.shape[-1]).float()
      msa_p = torch.cat((msa_p, ~torch.any(msa_p > 0, dim=-2, keepdim=True)), dim=-2)
      msa_p[..., -1, -1] = 1  # query and reference are matched

      mask_p = torch.cat(
        (
            mask_p,
            mask_p.new_ones(
                (*mask_p.shape[:-2], 1, mask_p.shape[-1])
            ) * mask_p.any(dim=-2, keepdim=True),
        ), dim=-2
      ).float()
      mask_p[..., -1, -1] = env('profold2_dsw_corner_mask', defval=1.0)

      errors = F.kl_div(logP, msa_p, reduction='none')

      # Diagnostics only. `shape` tells the two callers apart: `[..., Lq+1, 1]` is
      # DSWHead.loss (mask never expands along Lr), `[..., Lq+1, Lr+1]` is
      # FitnessHead. Reducing over the query axis leaves one entry per (batch,
      # task), which exposes the per-task weighting the old form applied: it used
      # the valid-reference count as the weight, so a task masking less of the
      # reference outweighed the others regardless of `self.task_weight`.
      if logger.isEnabledFor(logging.DEBUG):
        # Same two expressions the reduction below uses; kept inside the guard so
        # a non-debug step does not pay for them twice.
        row_error = (errors * mask_p).sum(dim=-1)
        row_live = mask_p.any(dim=-1)
        n_valid = mask_p.sum(dim=-1)
        n_valid = n_valid[n_valid > 0]
        if n_valid.numel() > 0:
          n_mean, n_std = n_valid.mean(), n_valid.std(unbiased=False)
          logger.debug(
              'DSWHead.align.row_weights: shape=%s mean=%s std=%s cv=%s min=%s max=%s',
              tuple(mask_p.shape), n_mean.item(), n_std.item(),
              (n_std / (n_mean + 1e-10)).item(),
              n_valid.min().item(), n_valid.max().item()
          )

        n_task = mask_p.sum(dim=-1).mean(dim=-1)
        e_task = row_error.sum(dim=-1) / row_live.sum(dim=-1).clamp(min=1)
        task_live = n_task > 0
        if task_live.any():
          # Exact, not a per-task approximation: the corner cell makes n_r differ
          # from its task mean on the dummy row.
          old = functional.masked_mean(value=row_error, mask=mask_p.sum(dim=-1))
          new = functional.masked_mean(value=row_error, mask=row_live)
          logger.debug(
              'DSWHead.align.per_task: n=%s err=%s old=%s new=%s ratio=%s',
              n_task[task_live].tolist(), e_task[task_live].tolist(),
              old.item(), new.item(), (old / (new + 1e-10)).item()
          )

      # Unweighted mean over the query rows that have any valid reference. The
      # weight must not be the valid-reference count: masked_mean scales the
      # numerator too, so that would weight each row by its mask density and let
      # the loss scale drift with it.
      avg_align_error = functional.masked_mean(
          value=(errors * mask_p).sum(dim=-1), mask=mask_p.any(dim=-1)
      )

    eps = 1e-6
    errors = F.kl_div(
        torch.log(torch.clamp(msa_tilde, min=eps, max=1. - eps)), msa, reduction='none'
    )
    if exists(mask):
      avg_msa_error = functional.masked_mean(value=errors, mask=mask[..., None])
    else:
      avg_msa_error = errors.mean()

    return avg_align_error, avg_msa_error

  def loss(self, value, batch):
    """Log loss of a distogram."""

    # pseudo msa if not exists
    if 'msa' in batch and 'msa_mask' in batch:
      msa, mask = batch['msa'], batch['msa_mask']
    else:
      assert 'seq' in batch
      msa, mask = batch['seq'][..., None, :, :], batch['mask'][..., None, :]

    loss = MetricDict()

    loss['align'], loss['msa'] = self.check(
        value['msa'], value['logP'], msa, mask, msa_p=batch.get('raw_msa_p')
    )
    loss['main'] = loss['align'] + loss['msa']
    logger.debug('DSWHead.msa.error: %s/%s', loss['align'], loss['msa'])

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
      raise NotImplementedError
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

    ca_idx = residue_constants.atom_order['CA']
    if self.atoms_per_token == 1:
      pred_cdist = torch.cdist(pred_points[..., ca_idx, :], pred_points[..., ca_idx, :])
      true_cdist = torch.cdist(true_points[..., ca_idx, :], true_points[..., ca_idx, :])
      cdist_mask = lddt_mask(points_mask[..., ca_idx])
      points_mask = points_mask[..., ca_idx]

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

    if residue_constants.prot_from_idx != -1:
      blosum62 = substitution_matrices.load('BLOSUM62')
      blosum62 = blosum62.select(
          residue_constants.restypes[
              residue_constants.prot_from_idx:residue_constants.prot_to_idx + 1
          ]
      )
      self.register_buffer(
          'blosum', torch.as_tensor(blosum62, dtype=torch.float), persistent=False
      )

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

      if 'dsw' in headers and residue_constants.prot_from_idx != -1:  # protein only
        metrics['dsw'] = MetricDict()

        assert 'msa' in headers['dsw']
        msa = headers['dsw']['msa']
        seq = F.one_hot(batch['seq'].long(), msa.shape[-1]).float()
        mask = batch['mask']
        eps = 1e-8

        obs = torch.einsum('... m i a,... i c,... i -> a c', msa, seq, mask)
        obs = obs[
            residue_constants.prot_from_idx:residue_constants.prot_to_idx + 1,
            residue_constants.prot_from_idx:residue_constants.prot_to_idx + 1
        ]
        obs = (obs + rearrange(obs, 'a c -> c a')) / 2  # symmetrize

        q = obs / (obs.sum() + eps)
        p = obs.sum(dim=1) / (obs.sum() + eps)
        pblosum = torch.log((q + eps) / (p[:, None] * p[None, :] + eps))

        row_idx, col_idx = torch.triu_indices(
            row=pblosum.shape[0], col=pblosum.shape[1], offset=0, device=pblosum.device
        )
        pearson = torch.corrcoef(
            torch.stack((pblosum[row_idx, col_idx], self.blosum[row_idx, col_idx]))
        )[0, 1]
        logger.debug('MetricDictHead.dsw.blosum.pearson: %s', pearson)
        cosine = F.cosine_similarity(
            pblosum[row_idx, col_idx].reshape(-1),
            self.blosum[row_idx, col_idx].reshape(-1),
            dim=0,
        )
        logger.debug('MetricDictHead.dsw.blosum.cosine: %s', cosine)
        metrics['dsw']['blosum'] = MetricDict({'pearson': pearson, 'cosine': cosine})

        if 'score' in headers['dsw']:
          score = torch.mean(headers['dsw']['score'])
          logger.debug('MetricDictHead.dsw.score: %s', score)
          metrics['dsw']['score'] = score
        if 'logP' in headers['dsw'] and exists(headers['dsw']['logP']):
          if 'raw_msa_p' in batch:
            mask_p = (batch['raw_msa_p'] != -1)
            msa_p = torch.argmax(headers['dsw']['logP'], dim=-1)
            overlap = (batch['raw_msa_p'] == msa_p[..., :-1])
            overlap = functional.masked_mean(value=overlap, mask=mask_p)
            logger.debug('MetricDictHead.dsw.argmax_acc: %s', overlap)
            metrics['dsw']['argmax_acc'] = overlap

            overlap = headers['dsw']['aligner'].overlap(
                headers['dsw']['logP'], batch['raw_msa_p']
            )
            logger.debug('MetricDictHead.dsw.posterior_acc: %s', overlap)
            metrics['dsw']['posterior_acc'] = overlap

      if 'fitness' in headers and residue_constants.prot_from_idx != -1:  # protein only
        metrics['fitness'] = MetricDict()
        if 'logP' in headers['fitness'] and exists(headers['fitness']['logP']):
          metrics['fitness']['dsw'] = MetricDict()
          if 'variant' in batch and 'raw_var_p' in batch:
            variant_mask = batch['variant_mask']
            variant_label = batch['variant_label']
            variant_label_mask = batch['variant_label_mask']
            label_threshold = headers['fitness'].get('label_threshold', 0)
            if 'variant_task_mask' in batch:
              mask_p = (
                  batch['variant_task_mask'] * variant_mask[..., None] * rearrange(
                      variant_label > label_threshold, '... m t -> ... m () t'
                  )
              )
            else:
              mask_p = ((variant_label > label_threshold) &
                        variant_label_mask) | (~variant_label_mask)
              mask_p = torch.all(mask_p, dim=-1, keepdim=True) * variant_mask
              mask_p = mask_p[..., None]
            if 'pp_var' in batch:
              min_posterior_probability = headers['fitness'].get(
                  'min_posterior_probability', 9
              )
              mask_p = mask_p * (
                  batch['pp_var'][..., None, :, None] >= min_posterior_probability
              )
            mask_p = rearrange(mask_p, '... i t->... t i')

            overlap = headers['fitness']['aligner'].overlap(
                headers['fitness']['logP'][..., None, :, :],
                batch['raw_var_p'][..., None, :],
                mask_p[..., None, :],
            )
            logger.debug('MetricDictHead.fitness.dsw.posterior_acc: %s', overlap)
            metrics['fitness']['dsw']['posterior_acc'] = overlap

            if 'pseudo_beta' in batch:
              gij_cutoff = headers['fitness'].get('gij_cutoff', 6)
              gij_noise = headers['fitness'].get('gij_noise', 0.15)

              positions = batch['pseudo_beta']
              mask = batch['pseudo_beta_mask']
              seq_color = batch["seq_color"]
              assert positions.shape[-1] == 3

              targets = F.sigmoid(gij_cutoff - torch.cdist(positions, positions))
              targets = targets * mask[..., :, None] * mask[..., None, :] * (
                  seq_color[..., :, None] != seq_color[..., None, :]
              ) * (targets >= gij_noise)
              targets = repeat(targets, "...->... t", t=mask_p.shape[-2])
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

              color_p = rearrange((targets >= 0.5) * mask, '... i t -> ... t i')
              ioverlap = headers['fitness']['aligner'].overlap(
                  headers['fitness']['logP'][..., None, :, :],
                  batch['raw_var_p'][..., None, :],
                  mask_p[..., None, :] * color_p[..., None, :, None, :],
              )
              logger.debug('MetricDictHead.fitness.dsw.iposterior_acc: %s', ioverlap)
              metrics['fitness']['dsw']['iposterior_acc'] = ioverlap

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
      beta=1.0,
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
    self.beta = beta

    # gating guided by inter-chain contact
    self.gij_guidance = gij_guidance
    self.gij_cutoff = gij_cutoff
    self.gij_noise = gij_noise
    if gij_guidance > 0 and not exists(self.task_gating):
      logger.warning(
          'FitnessHead: gij_guidance=%s has no effect without task gating; '
          'set task_model=MMoE to enable it.', gij_guidance
      )

    self.focal_loss = focal_loss
    self.min_posterior_probability = env(
        'profold2_dsw_min_posterior_probability', defval=9
    )
    self.shard_size = env('profold2_fitness_shard_size', defval=shard_size)
    self.return_motifs = env('profold2_fitness_return_motifs', defval=True)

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

    def _hamiton_run(variant):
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

    if 'dsw' in headers and env('profold2_fitness_is_dsw_align', defval=True):
      if 'raw_var' in batch:
        assert 'raw_var_mask' in batch and 'raw_var_c' in batch
        msa, mask, color = batch['raw_var'], batch['raw_var_mask'], batch['raw_var_c']
        variant_mask = batch['variant_mask']
      else:
        assert 'seq' in batch
        msa, mask, color = (
            batch['seq'][..., None, :, :],
            batch['mask'][..., None, :],
            batch['seq_color'][..., None, :],
        )
        variant_mask = batch['mask'][..., None, :]
      variant, _, logP = headers['dsw']['aligner'].align(
          headers['dsw']['profile'],
          headers['dsw']['penalty'],
          msa,
          mask,
          color,
          batch,
          return_P=env('profold2_fitness_is_dsw_return_P', defval=False),
      )
      variant_mask = torch.ones_like(variant_mask)
      is_dsw = True
    else:
      if 'variant' in batch:
        variant = batch['variant']
        variant_mask = batch['variant_mask']
      else:
        assert 'seq' in batch
        variant = batch['seq'][..., None, :]
        variant_mask = batch['mask'][..., None, :]
      variant = F.one_hot(variant.long(), num_class).float()
      is_dsw = False

    variant, variant_mask = variant[..., None, :], variant_mask[..., None]
    if 'variant_task_mask' in batch:
      variant_mask = variant_mask * batch['variant_task_mask']

    motifs, logits = functional.sharded_apply(
        _hamiton_run, [variant * variant_mask[..., None]],
        shard_size=None if self.training else self.shard_size,
        shard_dim=-4,
        cat_dim=_hamiton_cat
    )

    r = dict(logits=logits, is_dsw=is_dsw)
    if is_dsw and env('profold2_fitness_is_dsw_check', defval=True):
      r.update(variant=variant, logP=logP, aligner=headers['dsw']['aligner'])
    if exists(self.task_gating):
      gating = F.sigmoid(self.task_gating(representations['single']))
    else:
      gating = None
    r.update(gating=gating)
    if not self.training:
      variant_mask = variant_mask * variant_mask[..., :1, :, :]
      variant_logit = logits - logits[..., :1, :, :]
      variant_logit = self.predict(
          variant_logit,
          variant_mask,
          gating=gating[..., None, :, :] if exists(gating) else None
      )
      r.update(variant_logit=variant_logit)

    if exists(motifs):
      r.update(motifs=motifs)
    r.update(gij_cutoff=self.gij_cutoff, gij_noise=self.gij_noise)
    return r

  def loss(self, value, batch):
    logits, logits_ref = value['logits'], None
    gating = value.get('gating')
    num_class = self.mask.shape[0]

    loss = MetricDict()

    if self.gij_guidance > 0 and exists(gating) and 'pseudo_beta' in batch:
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
        labels = F.one_hot(batch['variant'][..., None].long(), num_class)

        with accelerator.autocast(enabled=False):
          errors = softmax_cross_entropy(
              labels=labels,
              logits=motifs.float(),
              mask=self.mask,
              gammar=self.focal_loss
          )
        if 'variant_task_mask' in batch:
          motif_mask = batch['variant_task_mask'] * variant_mask[..., None] * rearrange(
              variant_label > self.label_threshold, '... m t -> ... m () t'
          )
        else:
          motif_mask = ((variant_label > self.label_threshold) &
                        variant_label_mask) | (~variant_label_mask)
          motif_mask = torch.all(motif_mask, dim=-1, keepdim=True) * variant_mask
          motif_mask = motif_mask[..., None]
        if 'pp_var' in batch:
          motif_mask = motif_mask * (
              batch['pp_var'][..., None, :, None] >= self.min_posterior_probability
          )
        loss['motif'] = functional.masked_mean(value=errors, mask=motif_mask)
        logger.info('FitnessHead.motifs.loss: %s', loss['motif'])

        if value['is_dsw'] and 'variant' in value:
          loss['dsw.align'], loss['dsw.msa'] = value['aligner'].check(
              rearrange(value['variant'], '... i t c -> ... t i c'),
              value['logP'][..., None, :, :] if value.get('logP') is not None else None,
              rearrange(labels.argmax(-1), '... i t -> ... t i'),
              rearrange(motif_mask, '... i t -> ... t i'),
              msa_p=repeat(
                  batch['raw_var_p'], '... i -> ... t i', t=self.task_num
              ) if 'raw_var_p' in batch else None,
              mask_p=rearrange(motif_mask, '... i t -> ... t () i'),
          )
          logger.info(
              'FitnessHead.aligner.loss: %s/%s', loss['dsw.align'], loss['dsw.msa']
          )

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

      variant_mask = variant_mask[..., None]
      if value['is_dsw']:
          variant_mask = torch.ones_like(variant_mask)
      if 'variant_task_mask' in batch:
        variant_mask = batch['variant_task_mask'] * variant_mask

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
        variant_logit,
        variant_mask,
        gating=gating[..., None, None, :, :] if exists(gating) else None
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
        self.gij_guidance * loss.get('gij', 0) +
        self.alpha * loss.get('motif', 0) +
        self.beta * (loss.get('dsw.align', 0) + loss.get('dsw.msa', 0)) +
        loss['rank']
    )
    return dict(loss=loss)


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
      dsw=DSWHead,
      fitness=FitnessHead,
      folding=FoldingHead,
      lddt=PLDDTHead,
      metric=MetricDictHead,
      pae=PAEHead,
      pairing=PairingHead,
      profile=SequenceProfileHead,
      roberta=RobertaLMHead,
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
