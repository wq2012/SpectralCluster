"""Variational Bayes HMM speaker clustering refinement (pure NumPy/SciPy).

Implements an encoder-agnostic, PLDA-free isotropic Variational Bayes HMM
(inspired by Landini et al., Computer Speech & Language 2022, "Bayesian HMM
clustering of x-vector sequences (VBx) in speaker diarization") operating
directly on L2-normalized speaker embeddings.

Given an initial (optionally over-clustered) spectral partition, VBx refinement
jointly:
  1. Applies temporal HMM persistence (``p_loop``) to clean isolated far-field
     or reverberant frame errors via exact O(N * K) scaled Forward-Backward.
  2. Prunes spurious / over-split speakers automatically via Bayesian
     posterior mass regularization (``fa``, ``fb``).
  3. Produces calibrated posterior cluster probabilities ``gamma`` of shape
     ``(n_samples, n_clusters)``.
"""

from dataclasses import dataclass
import numpy as np
import typing

EPS = 1e-10


@dataclass
class VbxOptions:
  """Configuration options for Variational Bayes HMM (VBx) refinement.

  Attributes:
    fa: acoustic evidence scaling factor (higher gives more weight to
      individual frame likelihoods relative to temporal transitions)
    fb: speaker regularization / pruning factor (higher encourages sparser
      speaker counts by shrinking weak speakers toward the prior)
    p_loop: HMM self-transition probability in [0, 1). Set to 0.0 for
      order-invariant (non-temporal) Variational Bayes GMM refinement
    snr: prior between-to-within speaker variance ratio on the unit sphere
    init_overcluster: target initial cluster count for over-clustered spectral
      initialization when running Auto-K inside ``SpectralClusterer`` (set to
      0 to refine the Auto-K partition directly without over-clustering)
    max_iters: maximum number of Variational Bayes EM iterations
    min_speaker_weight: minimum relative posterior mass required to keep a
      speaker active during VBx pruning
    tol: convergence tolerance on maximum responsibility change
  """
  fa: float = 0.35
  fb: float = 12.0
  p_loop: float = 0.90
  snr: float = 1.5
  init_overcluster: int = 8
  max_iters: int = 15
  min_speaker_weight: float = 0.01
  tol: float = 1e-3

  def __post_init__(self):
    if self.fa <= 0:
      raise ValueError("fa must be > 0")
    if self.fb <= 0:
      raise ValueError("fb must be > 0")
    if not (0.0 <= self.p_loop < 1.0):
      raise ValueError("p_loop must be in [0.0, 1.0)")
    if self.snr <= 0:
      raise ValueError("snr must be > 0")
    if self.init_overcluster < 0:
      raise ValueError("init_overcluster must be >= 0")
    if self.max_iters < 1:
      raise ValueError("max_iters must be >= 1")
    if self.min_speaker_weight < 0.0 or self.min_speaker_weight >= 1.0:
      raise ValueError("min_speaker_weight must be in [0.0, 1.0)")
    if self.tol < 0.0:
      raise ValueError("tol must be >= 0.0")


def _forward_backward_scaled(
    lik: np.ndarray,
    pi: np.ndarray,
    p_loop: float) -> np.ndarray:
  """Exact O(N * K) scaled Forward-Backward for sticky-diagonal HMM.

  Transition kernel: ``P(s_t = j | s_{t-1} = i) = p_loop * I(i == j) +
  (1 - p_loop) * pi_j``.
  """
  n, k = lik.shape
  one_m_p = 1.0 - p_loop
  sw_vec = one_m_p * pi

  alpha = np.empty((n, k), dtype=np.float64)
  a = pi * lik[0]
  s0 = float(a.sum())
  a = a / s0 if s0 > 0.0 else pi.copy()
  alpha[0] = a
  for t in range(1, n):
    a = (p_loop * a + sw_vec) * lik[t]
    st = float(a.sum())
    a = a / st if st > 0.0 else pi.copy()
    alpha[t] = a

  beta = np.ones((n, k), dtype=np.float64)
  b = np.ones(k, dtype=np.float64)
  for t in range(n - 2, -1, -1):
    nxt = lik[t + 1] * b
    b = p_loop * nxt + one_m_p * float(pi @ nxt)
    sb = float(b.sum())
    b = b / sb if sb > 0.0 else np.ones(k, dtype=np.float64)
    beta[t] = b

  gamma = alpha * beta
  gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)
  return gamma


def vbx_refine_with_proba(
    embeddings: np.ndarray,
    init_labels: np.ndarray,
    options: typing.Optional[VbxOptions] = None,
    sample_weight: typing.Optional[np.ndarray] = None,
    min_clusters: int = 1) -> typing.Tuple[np.ndarray, np.ndarray]:
  """Refine clustering via VBx and return ``(labels, proba)``."""
  res = vbx_refine(
      embeddings,
      init_labels,
      options=options,
      sample_weight=sample_weight,
      min_clusters=min_clusters,
      return_proba=True)
  assert isinstance(res, tuple)
  return res


def vbx_refine(
    embeddings: np.ndarray,
    init_labels: np.ndarray,
    options: typing.Optional[VbxOptions] = None,
    sample_weight: typing.Optional[np.ndarray] = None,
    min_clusters: int = 1,
    return_proba: bool = False) -> typing.Union[
        np.ndarray, typing.Tuple[np.ndarray, np.ndarray]]:
  """Refine an initial clustering via pure-NumPy Variational Bayes HMM (VBx).

  Args:
    embeddings: 2D array of shape (n_samples, n_features)
    init_labels: 1D integer cluster labels of shape (n_samples,)
    options: optional ``VbxOptions``; uses defaults when None
    sample_weight: optional non-negative weights of shape (n_samples,)
    min_clusters: lower bound on active speakers during VBx pruning
    return_proba: if True, returns ``(labels, proba)`` where ``proba`` has
      shape ``(n_samples, n_active_clusters)``

  Returns:
    labels (or ``(labels, proba)`` when ``return_proba=True``)
  """
  opts = options if options is not None else VbxOptions()
  emb = np.asarray(embeddings, dtype=np.float64)
  if emb.ndim != 2:
    raise ValueError("embeddings must be 2-dimensional")
  n, _ = emb.shape
  init_arr = np.asarray(init_labels, dtype=int).reshape(-1)
  if init_arr.shape[0] != n:
    raise ValueError("init_labels must have length equal to n_samples")
  if n == 0:
    empty_y = np.array([], dtype=int)
    if return_proba:
      return empty_y, np.zeros((0, 0), dtype=np.float64)
    return empty_y
  if n <= 2:
    _, inv_small = np.unique(init_arr, return_inverse=True)
    if return_proba:
      k_s = int(inv_small.max()) + 1
      p_s = np.zeros((n, k_s), dtype=np.float64)
      p_s[np.arange(n), inv_small] = 1.0
      return inv_small.astype(int), p_s
    return inv_small.astype(int)

  if sample_weight is None:
    w = np.ones(n, dtype=np.float64)
  else:
    w = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
    if w.shape[0] != n:
      raise ValueError("sample_weight must have length equal to n_samples")
    if np.any(w < 0) or not np.all(np.isfinite(w)):
      raise ValueError("sample_weight must contain finite non-negative values")
    mean_w = float(np.mean(w))
    w = w / mean_w if mean_w > EPS else np.ones(n, dtype=np.float64)

  norms = np.linalg.norm(emb, axis=1, keepdims=True)
  unit = emb / np.maximum(norms, EPS)

  uniq, inv = np.unique(init_arr, return_inverse=True)
  k = int(uniq.size)
  if k <= 1:
    zeros = np.zeros(n, dtype=int)
    if return_proba:
      return zeros, np.ones((n, 1), dtype=np.float64)
    return zeros

  # Soft one-hot initialization (0.9 on initial cluster, 0.1 spread elsewhere).
  gamma = np.full((n, k), 0.1 / max(k - 1, 1), dtype=np.float64)
  gamma[np.arange(n), inv] = 0.9
  gamma /= gamma.sum(axis=1, keepdims=True)

  # Estimate effective intrinsic dimensionality from global embedding covariance
  # (participation ratio = trace(C)^2 / trace(C^2), independent of init_labels).
  u_centered = unit - unit.mean(axis=0, keepdims=True)
  cov = (u_centered.T @ u_centered) / float(n)
  tr1 = float(np.trace(cov))
  tr2 = float(np.sum(cov * cov))
  d_eff = float(np.clip((tr1 * tr1) / max(tr2, 1e-12), 6.0, 48.0))

  phi = float(opts.snr)
  alpha_iso = phi / (1.0 + phi)
  sqrt_phi = float(np.sqrt(phi))
  z_mat = unit * float(np.sqrt(d_eff / max(1.0 - alpha_iso, 1e-3)))

  ratio = opts.fa / opts.fb
  total_w = float(np.sum(w))
  min_k_keep = max(1, min(int(min_clusters), k))

  for _ in range(opts.max_iters):
    w_gamma = gamma * w[:, None]
    n_s = w_gamma.sum(axis=0)

    # Prune inactive speakers while respecting min_clusters.
    if opts.min_speaker_weight > 0.0 and k > min_k_keep:
      thresh = max(opts.min_speaker_weight * total_w, 1.5)
      active = n_s > thresh
      if int(np.sum(active)) < min_k_keep:
        top_idx = np.argsort(-n_s)[:min_k_keep]
        active = np.zeros(k, dtype=bool)
        active[top_idx] = True
      if not np.all(active):
        gamma = gamma[:, active]
        gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-12)
        w_gamma = gamma * w[:, None]
        n_s = w_gamma.sum(axis=0)
        k = gamma.shape[1]
        if k == 1:
          zeros = np.zeros(n, dtype=int)
          if return_proba:
            return zeros, np.ones((n, 1), dtype=np.float64)
          return zeros

    # Exact isotropic VBx speaker posterior & expected log-likelihoods.
    l_s = 1.0 + ratio * n_s * phi
    alpha_s = (ratio * sqrt_phi / l_s)[:, None] * (w_gamma.T @ z_mat)
    alpha_sq = np.sum(alpha_s * alpha_s, axis=1)
    ll = opts.fa * (
        sqrt_phi * (z_mat @ alpha_s.T) -
        0.5 * phi * (alpha_sq + d_eff / l_s)[None, :]
    )
    ll -= ll.max(axis=1, keepdims=True)
    lik = np.exp(np.maximum(ll, -700.0))

    pi = np.maximum(n_s / max(total_w, EPS), 1e-12)
    pi /= pi.sum()

    prev_g = gamma
    if opts.p_loop <= 0.0:
      gamma = lik * pi[None, :]
      gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)
    else:
      gamma = _forward_backward_scaled(lik, pi, opts.p_loop)

    if (prev_g.shape == gamma.shape and
        float(np.max(np.abs(gamma - prev_g))) < opts.tol):
      break

  hard = np.argmax(gamma, axis=1)
  used_cols, compact_labels = np.unique(hard, return_inverse=True)
  if return_proba:
    proba = gamma[:, used_cols]
    proba = proba / np.maximum(proba.sum(axis=1, keepdims=True), 1e-300)
    return compact_labels.astype(int), proba
  return compact_labels.astype(int)
