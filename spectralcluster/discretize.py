"""Deterministic post-eigenvector spectral discretization methods.

Provides alternatives to K-means for converting spectral embeddings into
discrete cluster labels, matching the ``post_eigen_cluster_function`` signature
of ``custom_distance_kmeans.run_kmeans``:

- ``run_cluster_qr``: Pivoted QR spectral clustering (Damle, Minden & Ying,
  Information and Inference 2019) with Procrustes alignment.
- ``run_discretize``: Iterative multiclass spectral discretization (Yu & Shi,
  ICCV 2003).
- ``compute_alignment_cost``: Eigenvector alignment quality score
  (Zelnik-Manor & Perona, NeurIPS 2004) for automatic cluster count estimation.
"""

import numpy as np
from scipy import linalg
import typing

EPS = 1e-10


def _row_normalize(matrix: np.ndarray) -> np.ndarray:
  norms = np.linalg.norm(matrix, axis=1, keepdims=True)
  return matrix / np.maximum(norms, EPS)


def cluster_qr_with_alignment_cost(
    spectral_embeddings: np.ndarray,
    n_clusters: int) -> typing.Tuple[np.ndarray, float]:
  """Run pivoted-QR discretization and return (labels, alignment_cost).

  Combines pivoted column-QR initialization (Damle, Minden & Ying 2019) with
  one orthogonal Procrustes step to compute discrete labels and the
  Zelnik-Manor & Perona (2004) alignment cost ``mean_i (||z_i||^2 / M_i^2)``.

  Args:
    spectral_embeddings: 2D array of shape (n_samples, n_features)
    n_clusters: number of clusters (must be <= n_features and <= n_samples)

  Returns:
    labels: integer cluster assignments of shape (n_samples,)
    cost: scalar alignment cost (>= 1.0; closer to 1.0 means cleaner cluster
      alignment)
  """
  n_samples = spectral_embeddings.shape[0]
  if n_samples == 0:
    return np.array([], dtype=int), 1.0
  if n_clusters <= 1:
    return np.zeros(n_samples, dtype=int), 1.0

  k = min(int(n_clusters), spectral_embeddings.shape[1], n_samples)
  vn = _row_normalize(spectral_embeddings[:, :k])
  _, _, piv = linalg.qr(vn.T, pivoting=True)
  u_c, _, vt_c = linalg.svd(vn[piv[:k], :], full_matrices=False)
  z = vn @ (u_c @ vt_c).T
  labels = np.argmax(np.abs(z), axis=1)

  # One orthogonal Procrustes alignment step to refine rotation and signs.
  x_ind = np.zeros((n_samples, k), dtype=np.float64)
  x_ind[np.arange(n_samples), labels] = 1.0
  u, _, vt = linalg.svd(x_ind.T @ vn, full_matrices=False)
  z = vn @ (vt.T @ u.T)
  labels = np.argmax(z, axis=1)

  max_abs = np.max(np.abs(z), axis=1)
  row_sq = np.sum(z * z, axis=1)
  # Penalize rows with zero spectral support (e.g. an unspanned disconnected
  # component when k is smaller than the number of components).
  per_sample_cost = np.where(
      row_sq <= EPS,
      float(k),
      row_sq / np.maximum(max_abs * max_abs, EPS))
  cost = float(np.mean(per_sample_cost))
  return labels.astype(int), cost


def run_cluster_qr(
    spectral_embeddings: np.ndarray,
    n_clusters: int,
    custom_dist: typing.Union[str, typing.Callable] = "",
    max_iter: int = 1,
    random_state: int = 0) -> np.ndarray:
  """Deterministic pivoted-QR spectral clustering (Damle, Minden & Ying 2019).

  Accepts the same signature as ``custom_distance_kmeans.run_kmeans`` so it can
  be plugged into ``SpectralClusterer(post_eigen_cluster_function=...)``.

  Args:
    spectral_embeddings: 2D array of shape (n_samples, k)
    n_clusters: number of clusters
    custom_dist: unused (kept for signature compatibility)
    max_iter: unused (kept for signature compatibility)
    random_state: unused (algorithm is deterministic)

  Returns:
    labels: predicted integer cluster labels of shape (n_samples,)
  """
  del custom_dist, max_iter, random_state
  labels, _ = cluster_qr_with_alignment_cost(spectral_embeddings, n_clusters)
  return labels


def run_discretize(
    spectral_embeddings: np.ndarray,
    n_clusters: int,
    custom_dist: typing.Union[str, typing.Callable] = "",
    max_iter: int = 30,
    random_state: int = 0) -> np.ndarray:
  """Deterministic multiclass spectral discretization (Yu & Shi, ICCV 2003).

  Alternates exact orthogonal Procrustes rotation (SVD) and hard assignment
  to find the discrete cluster indicator matrix closest to the spectral
  embedding subspace.

  Args:
    spectral_embeddings: 2D array of shape (n_samples, k)
    n_clusters: number of clusters
    custom_dist: unused (kept for signature compatibility)
    max_iter: maximum alternating SVD-assignment iterations
    random_state: unused (initialization is deterministic)

  Returns:
    labels: predicted integer cluster labels of shape (n_samples,)
  """
  del custom_dist, random_state
  n_samples = spectral_embeddings.shape[0]
  if n_samples == 0:
    return np.array([], dtype=int)
  if n_clusters <= 1:
    return np.zeros(n_samples, dtype=int)

  k = min(int(n_clusters), spectral_embeddings.shape[1], n_samples)
  norms = np.linalg.norm(spectral_embeddings[:, :k], axis=1, keepdims=True)
  vn = spectral_embeddings[:, :k] / np.maximum(norms, EPS)

  # Deterministic orthogonal farthest-row initialization.
  rot = np.zeros((k, k), dtype=np.float64)
  rot[:, 0] = vn[int(np.argmax(norms.ravel()))]
  c = np.zeros(n_samples, dtype=np.float64)
  for j in range(1, k):
    c += np.abs(vn @ rot[:, j - 1])
    rot[:, j] = vn[int(np.argmin(c))]

  last_obj = 0.0
  labels = np.zeros(n_samples, dtype=int)
  for _ in range(max(1, int(max_iter))):
    z = vn @ rot
    labels = np.argmax(z, axis=1)
    x_ind = np.zeros((n_samples, k), dtype=np.float64)
    x_ind[np.arange(n_samples), labels] = 1.0
    u, s, vt = linalg.svd(x_ind.T @ vn, full_matrices=False)
    obj = float(np.sum(s))
    if abs(obj - last_obj) < 1e-10:
      break
    last_obj = obj
    rot = vt.T @ u.T
  return labels.astype(int)


def select_n_clusters_by_alignment(
    eigenvectors: np.ndarray,
    min_clusters: int = 2,
    max_clusters: typing.Optional[int] = None,
    tol: float = 0.05) -> typing.Tuple[int, float]:
  """Select cluster count via Zelnik-Manor & Perona (2004) alignment cost.

  Evaluates the alignment cost for each candidate ``k`` in
  ``[min_clusters, max_clusters]`` and picks the largest ``k`` whose cost is
  within ``(1 + tol)`` of the global minimum cost.

  Args:
    eigenvectors: sorted eigenvectors of shape (n_samples, n_avail)
    min_clusters: minimum candidate k (>= 1)
    max_clusters: maximum candidate k (defaults to eigenvectors.shape[1])
    tol: relative tolerance above minimum cost when preferring larger k

  Returns:
    best_k: selected number of clusters
    quality: inverse alignment cost (higher is better, <= 1.0)
  """
  n_samples, n_avail = eigenvectors.shape
  lo = max(1, int(min_clusters))
  hi = n_avail if max_clusters is None else min(int(max_clusters), n_avail)
  hi = min(hi, n_samples)
  if hi <= lo:
    return max(1, hi), 1.0

  costs = []
  ks = list(range(lo, hi + 1))
  for k_try in ks:
    _, cost = cluster_qr_with_alignment_cost(eigenvectors[:, :k_try], k_try)
    costs.append(cost)
  min_cost = min(costs)
  best_idx = 0
  # Scale tolerance with empirical alignment noise floor (min_cost - 1.0)
  # so clean block-diagonal graphs (min_cost ~ 1.0) do not over-split.
  noise_floor = max(0.01, min_cost - 1.0)
  margin = min(max(0.0, float(tol)), noise_floor)
  threshold = min_cost + margin
  for idx, cost in enumerate(costs):
    if cost <= threshold:
      best_idx = idx
  best_k = ks[best_idx]
  best_cost = costs[best_idx]
  return best_k, 1.0 / max(best_cost, EPS)
