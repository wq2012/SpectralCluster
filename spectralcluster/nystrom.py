"""Large-scale Sparse Landmark Spectral Clustering (LSC / Nystrom).

Implements O(N * m) Landmark-Based Sparse Representation Spectral Clustering
(Cai & Chen, IEEE TCYB 2015) with spherical/Euclidean mini-batch landmark
refinement, outlier-landmark pruning, and exact bipartite normalized Laplacian
eigendecomposition via an m x m Gram matrix.

Given row-normalized sparse anchor affinities ``Z`` of shape ``(N, m)`` (with
``r`` nearest landmarks per point) and landmark column sums
``D_L = diag(Z^T 1)``, the scaled matrix ``Z_hat = Z D_L^{-1/2}`` induces an
implicit ``N x N`` similarity graph ``S = Z_hat Z_hat^T`` whose row sums are
identically 1 and whose eigenvalues lie exactly in ``[0, 1]``. Its top-k
normalized Laplacian eigenpairs ``(1 - sigma_i^2, u_i)`` are obtained in
``O(N r^2 + m^3)`` time and ``O(N r)`` memory without ever materializing an
``N x N`` matrix.
"""

from dataclasses import dataclass
import numpy as np
from scipy import linalg
from scipy import sparse
from spectralcluster import utils
import typing

EPS = utils.EPS


@dataclass
class NystromOptions:
  """Configuration options for Landmark Spectral Clustering (LSC / Nystrom).

  Attributes:
    n_landmarks: number of representative landmarks ``m`` (default 250)
    n_anchor_neighbors: number of nearest landmarks ``r`` retained per sample
      in the sparse bipartite representation ``Z`` (default 12)
    temperature: positive kernel bandwidth / temperature. For ``"cosine"``,
      uses ``exp(-(1 - cos(x, l)) / temperature)`` (default 0.10). For
      ``metric="euclidean"`` uses ``exp(-||x - l||^2 / (2 * sigma^2))`` where
      ``sigma`` is ``temperature`` when given, or automatically estimated via
      the per-sample median neighbor distance when ``temperature=None``
    min_samples: minimum sample count required to activate landmark clustering
      inside ``SpectralClusterer.predict`` (smaller inputs use exact sparse
      spectral clustering)
    metric: ``"cosine"`` (default, for hyperspherical / speaker embeddings) or
      ``"euclidean"`` (for general tabular / manifold data)
    kmeans_iters: number of fast landmark-refinement k-means iterations on a
      uniform subsample (0 disables refinement and uses uniform landmarks)
    prune_min_count: minimum subsample cluster size required to keep a landmark
      (prunes isolated overlap/noise landmarks). When ``None``, automatically
      uses ``max(2, sub_n // (4 * m))``; set to ``0`` to disable pruning
    random_state: deterministic random seed for landmark sampling
  """
  n_landmarks: int = 250
  n_anchor_neighbors: int = 12
  temperature: typing.Optional[float] = 0.10
  min_samples: int = 2500
  metric: str = "cosine"
  kmeans_iters: int = 3
  prune_min_count: typing.Optional[int] = None
  random_state: int = 0

  def __post_init__(self):
    if self.n_landmarks < 2:
      raise ValueError("n_landmarks must be >= 2")
    if self.n_anchor_neighbors < 1:
      raise ValueError("n_anchor_neighbors must be >= 1")
    if self.temperature is not None and self.temperature <= 0:
      raise ValueError("temperature must be positive or None")
    if self.min_samples < 2:
      raise ValueError("min_samples must be >= 2")
    if self.metric not in ("cosine", "euclidean"):
      raise ValueError("metric must be 'cosine' or 'euclidean'")
    if self.kmeans_iters < 0:
      raise ValueError("kmeans_iters must be >= 0")
    if self.prune_min_count is not None and self.prune_min_count < 0:
      raise ValueError("prune_min_count must be >= 0 or None")


def _select_landmarks(
    x: np.ndarray,
    opts: NystromOptions,
    min_keep: int) -> np.ndarray:
  """Select and refine representative landmarks on a uniform subsample."""
  n, _ = x.shape
  m = min(opts.n_landmarks, n)
  rng = np.random.default_rng(opts.random_state)
  sub_n = min(n, max(m * 10, 4000))
  if sub_n < n:
    sub_idx = rng.choice(n, size=sub_n, replace=False)
    x_sub = x[sub_idx]
  else:
    x_sub = x

  init_idx = rng.choice(x_sub.shape[0], size=m, replace=False)
  landmarks = x_sub[init_idx].astype(np.float32, copy=True)
  x_sub32 = x_sub.astype(np.float32, copy=False)
  is_cos = opts.metric == "cosine"
  counts = np.ones(m, dtype=np.int64)

  if opts.kmeans_iters > 0 and x_sub.shape[0] > m:
    if not is_cos:
      x_sub_sq = np.sum(x_sub32 * x_sub32, axis=1, keepdims=True)
    else:
      x_sub_sq = None
    for _ in range(opts.kmeans_iters):
      if is_cos:
        assign = np.argmax(x_sub32 @ landmarks.T, axis=1)
      else:
        assert x_sub_sq is not None
        l_sq = np.sum(landmarks * landmarks, axis=1)[None, :]
        d2 = x_sub_sq + l_sq - 2.0 * (x_sub32 @ landmarks.T)
        assign = np.argmin(d2, axis=1)
      counts = np.bincount(assign, minlength=m)
      new_lm = np.zeros_like(landmarks, dtype=np.float64)
      np.add.at(new_lm, assign, x_sub)
      non_empty = counts > 0
      new_lm[non_empty] /= counts[non_empty, None]
      if is_cos:
        lnorms = np.linalg.norm(new_lm[non_empty], axis=1, keepdims=True)
        new_lm[non_empty] /= np.maximum(lnorms, EPS)
      new_lm[~non_empty] = landmarks[~non_empty]
      landmarks = new_lm.astype(np.float32, copy=False)

    min_cnt = (
        opts.prune_min_count
        if opts.prune_min_count is not None
        else (max(2, x_sub.shape[0] // (4 * m)) if x_sub.shape[0] >= 4 * m
              else 1))
    if min_cnt > 0:
      keep = counts >= min_cnt
      if int(np.sum(keep)) >= min(min_keep, m):
        landmarks = landmarks[keep]
  return landmarks


def landmark_spectral_embedding(
    embeddings: np.ndarray,
    options: typing.Optional[NystromOptions] = None,
    n_components: typing.Optional[int] = None,
    sample_weight: typing.Optional[np.ndarray] = None) -> typing.Tuple[
        np.ndarray, np.ndarray]:
  """Compute approximate normalized Laplacian eigenpairs via Sparse LSC.

  Args:
    embeddings: 2D array of shape ``(n_samples, n_features)``
    options: optional ``NystromOptions``; uses defaults when None
    n_components: number of leading eigenpairs to return (defaults to
      ``min(20, n_landmarks, n_samples)``)
    sample_weight: optional non-negative weights of shape ``(n_samples,)``

  Returns:
    eigenvalues: ascending float64 normalized Laplacian eigenvalues in [0, 1]
      of shape ``(k,)``
    eigenvectors: float64 array of shape ``(n_samples, k)``
  """
  opts = options if options is not None else NystromOptions()
  emb = np.asarray(embeddings, dtype=np.float64)
  if emb.ndim != 2:
    raise ValueError("embeddings must be 2-dimensional")
  n = emb.shape[0]
  if n == 0:
    return np.zeros((0,), dtype=np.float64), np.zeros((0, 0), dtype=np.float64)
  if n == 1:
    return np.zeros((1,), dtype=np.float64), np.ones((1, 1), dtype=np.float64)

  w_vec: typing.Optional[np.ndarray] = None
  if sample_weight is not None:
    w_vec = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
    if w_vec.shape[0] != n:
      raise ValueError("sample_weight must have length equal to n_samples")
    if np.any(w_vec < 0) or not np.all(np.isfinite(w_vec)):
      raise ValueError("sample_weight must contain finite non-negative values")
    mean_w = float(np.mean(w_vec))
    if mean_w <= EPS:
      w_vec = None
    else:
      w_vec = np.maximum(w_vec / mean_w, EPS)

  is_cos = opts.metric == "cosine"
  if is_cos:
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    x_work = emb / np.maximum(norms, EPS)
  else:
    x_work = emb

  req_k = 20 if n_components is None else max(1, int(n_components))
  min_keep = min(n, max(4, req_k + 2))
  landmarks = _select_landmarks(x_work, opts, min_keep=min_keep)
  m = landmarks.shape[0]
  r = min(opts.n_anchor_neighbors, m)

  # Build sparse row-normalized bipartite affinity Z of shape (n, m) in chunks.
  x32 = x_work.astype(np.float32, copy=False)
  l_sq = (
      None if is_cos
      else np.sum(landmarks * landmarks, axis=1)[None, :])
  chunk_size = 4096
  col_chunks: typing.List[np.ndarray] = []
  val_chunks: typing.List[np.ndarray] = []

  for start in range(0, n, chunk_size):
    end = min(start + chunk_size, n)
    b = end - start
    xb = x32[start:end]
    if is_cos:
      sims = xb @ landmarks.T
      if r < m:
        top_idx = np.argpartition(sims, kth=m - r, axis=1)[:, -r:]
        top_sim = sims[np.arange(b)[:, None], top_idx].astype(np.float64)
      else:
        top_idx = np.broadcast_to(np.arange(m, dtype=np.intp), (b, m)).copy()
        top_sim = sims.astype(np.float64)
      dists = np.maximum(1.0 - top_sim, 0.0)
      if opts.temperature is not None:
        scale = float(opts.temperature)
      else:
        pos = dists[dists > EPS]
        scale = float(np.median(pos)) if pos.size > 0 else 0.10
      scale = max(scale, EPS)
      logits = -dists / scale
    else:
      assert l_sq is not None
      xb_sq = np.sum(xb * xb, axis=1, keepdims=True)
      d2 = np.maximum(xb_sq + l_sq - 2.0 * (xb @ landmarks.T), 0.0)
      if r < m:
        top_idx = np.argpartition(d2, kth=r - 1, axis=1)[:, :r]
        top_d2 = d2[np.arange(b)[:, None], top_idx].astype(np.float64)
      else:
        top_idx = np.broadcast_to(np.arange(m, dtype=np.intp), (b, m)).copy()
        top_d2 = d2.astype(np.float64)
      if opts.temperature is not None:
        t_val = float(opts.temperature)
        denom = max(2.0 * t_val * t_val, EPS)
        logits = -top_d2 / denom
      else:
        row_scale = np.median(top_d2, axis=1, keepdims=True)
        pos = row_scale[row_scale > EPS]
        fallback = float(np.median(pos)) if pos.size > 0 else 1.0
        row_scale = np.where(row_scale > EPS, row_scale, fallback)
        logits = -top_d2 / np.maximum(2.0 * row_scale, EPS)

    logits -= np.max(logits, axis=1, keepdims=True)
    wts = np.exp(np.maximum(logits, -700.0))
    wts /= np.maximum(np.sum(wts, axis=1, keepdims=True), 1e-300)
    col_chunks.append(top_idx.ravel())
    val_chunks.append(wts.ravel())

  indptr = np.arange(0, (n + 1) * r, r, dtype=np.intp)
  indices = np.concatenate(col_chunks).astype(np.intp, copy=False)
  data = np.concatenate(val_chunks).astype(np.float64, copy=False)
  z_mat = sparse.csr_matrix((data, indices, indptr), shape=(n, m))

  if w_vec is not None:
    d_l = np.asarray(z_mat.T @ w_vec).ravel()
    inv_sqrt_dl = 1.0 / np.sqrt(np.maximum(d_l, EPS))
    z_hat = (
        sparse.diags(np.sqrt(w_vec), format="csr") @
        z_mat @
        sparse.diags(inv_sqrt_dl, format="csr"))
  else:
    d_l = np.asarray(z_mat.sum(axis=0)).ravel()
    inv_sqrt_dl = 1.0 / np.sqrt(np.maximum(d_l, EPS))
    z_hat = z_mat @ sparse.diags(inv_sqrt_dl, format="csr")

  # Tiny m x m Gram matrix G = Z_hat^T Z_hat has identical non-zero spectrum
  # to the implicit N x N normalized similarity S = Z_hat Z_hat^T.
  gram = (z_hat.T @ z_hat).toarray()
  gram = 0.5 * (gram + gram.T)

  k = min(req_k, m, n)
  evals_g, evecs_g = linalg.eigh(
      gram, subset_by_index=[m - k, m - 1], driver="evr")
  evals_g = evals_g[::-1]
  evecs_g = evecs_g[:, ::-1]

  sig_sq = np.clip(evals_g, 0.0, 1.0)
  inv_sig = np.where(sig_sq > 1e-12, 1.0 / np.sqrt(np.maximum(sig_sq, 1e-12)),
                     0.0)
  eigenvectors = np.asarray(z_hat @ (evecs_g * inv_sig[None, :]),
                            dtype=np.float64)
  eigenvalues = np.maximum(1.0 - sig_sq, 0.0)
  return eigenvalues, eigenvectors
