"""Affinity matrix construction functions.

Supports classic speaker-diarization affinities (shifted/raw cosine) as well
as general-purpose manifold affinities including Zelnik-Manor & Perona (2004)
self-tuning local scaling, Gaussian RBF, and symmetric / mutual k-NN graphs.
"""

import enum
import functools
import numpy as np
from scipy import sparse
from scipy.spatial import distance
from sklearn import neighbors
from spectralcluster import utils
import typing

EPS = utils.EPS

# Optional pluggable ANN backend callable:
#   neighbors_fn(embeddings, n_neighbors) -> (distances, indices)
# matching sklearn.neighbors.NearestNeighbors.kneighbors / faiss.Index.search.
NeighborsFn = typing.Callable[
    [np.ndarray, int], typing.Tuple[np.ndarray, np.ndarray]]


def _query_custom_neighbors(
    neighbors_fn: NeighborsFn,
    embeddings: np.ndarray,
    n_neighbors: int) -> typing.Tuple[np.ndarray, np.ndarray]:
  """Invoke a custom ANN neighbors_fn and normalize output shapes/self-loops.

  Returns ``(dists, indices)`` of shape ``(n, k_out)`` excluding self-loops
  where ``k_out <= min(n_neighbors, n - 1)`` and rows are sorted by ascending
  non-negative distance.
  """
  n = embeddings.shape[0]
  k_target = min(n_neighbors, n - 1)
  k_req = min(n_neighbors + 1, n)
  raw_dists, raw_indices = neighbors_fn(embeddings, k_req)
  dists = np.asarray(raw_dists, dtype=np.float64)
  indices = np.asarray(raw_indices, dtype=np.intp)
  if dists.ndim != 2 or indices.ndim != 2 or dists.shape != indices.shape:
    raise ValueError(
        "neighbors_fn must return two 2D arrays (distances, indices) of equal "
        "shape")
  if dists.shape[0] != n or dists.shape[1] < 1:
    raise ValueError(
        "neighbors_fn output shape must be (n_samples, k) with k >= 1")
  dists = np.maximum(dists, 0.0)
  order = np.argsort(dists, axis=1)
  dists = np.take_along_axis(dists, order, axis=1)
  indices = np.take_along_axis(indices, order, axis=1)

  # Drop self-loops cleanly whether or not the ANN backend returned self.
  row_ids = np.arange(n, dtype=np.intp)[:, None]
  is_self = indices == row_ids
  if np.all(is_self[:, 0]) and indices.shape[1] > 1:
    dists = dists[:, 1:]
    indices = indices[:, 1:]
  elif np.any(is_self):
    # Push self-loops to the end of each row so slicing [:k_out] drops them.
    masked = np.where(is_self, np.inf, dists)
    ord2 = np.argsort(masked, axis=1)
    dists = np.take_along_axis(dists, ord2, axis=1)
    indices = np.take_along_axis(indices, ord2, axis=1)
    max_non_self = int(np.min(np.sum(~is_self, axis=1)))
    k_target = min(k_target, max(1, max_non_self))

  k_out = min(k_target, dists.shape[1])
  return dists[:, :k_out], indices[:, :k_out]


class AffinityType(enum.Enum):
  """Built-in affinity kernel types."""
  # Shifted cosine similarity (cos(x, y) + 1) / 2 in [0, 1] (ICASSP 2018).
  Cosine = enum.auto()

  # Raw cosine similarity cos(x, y) (Park et al. 2019 NME-SC).
  RawCosine = enum.auto()

  # Self-tuning local scaling affinity (Zelnik-Manor & Perona, NeurIPS 2004).
  SelfTuning = enum.auto()

  # Gaussian RBF kernel exp(-gamma * ||x - y||^2).
  Rbf = enum.auto()

  # Symmetric k-nearest neighbors affinity graph.
  KNN = enum.auto()

  # Mutual k-nearest neighbors affinity graph.
  MutualKNN = enum.auto()

  # Spherical von Mises-Fisher (exponential cosine) k-NN affinity graph.
  VonMisesFisher = enum.auto()


def compute_cosine_affinity(embeddings: np.ndarray) -> np.ndarray:
  """Compute shifted cosine affinity ``(cos(x, y) + 1) / 2`` in ``[0, 1]``."""
  return utils.compute_affinity_matrix(embeddings)


def compute_raw_cosine_affinity(
    embeddings: np.ndarray,
    clip_negative: bool = False) -> np.ndarray:
  """Compute raw cosine similarity matrix ``cos(x, y)``.

  Args:
    embeddings: 2D array of shape (n_samples, n_features)
    clip_negative: if True, clip negative cosine similarities to 0.0

  Returns:
    affinity matrix of shape (n_samples, n_samples)
  """
  norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
  normed = embeddings / np.maximum(norms, EPS)
  sim = np.matmul(normed, normed.T)
  if clip_negative:
    sim = np.clip(sim, 0.0, 1.0)
  return sim


def compute_rbf_affinity(
    embeddings: np.ndarray,
    gamma: typing.Optional[float] = None) -> np.ndarray:
  """Compute Gaussian RBF affinity ``exp(-gamma * ||x - y||^2)``.

  When ``gamma`` is None, uses the median heuristic
  ``gamma = 1 / (2 * median(d^2))`` over non-zero pairwise distances.

  Args:
    embeddings: 2D array of shape (n_samples, n_features)
    gamma: optional positive kernel bandwidth multiplier

  Returns:
    affinity matrix of shape (n_samples, n_samples)
  """
  sq_dists = distance.cdist(embeddings, embeddings, metric="sqeuclidean")
  if gamma is None:
    nonzero = sq_dists[sq_dists > EPS]
    med = float(np.median(nonzero)) if nonzero.size > 0 else 1.0
    gamma = 1.0 / max(2.0 * med, EPS)
  elif gamma <= 0:
    raise ValueError("gamma must be positive")
  return np.exp(-gamma * sq_dists)


def compute_self_tuning_affinity(
    embeddings: np.ndarray,
    n_neighbors: int = 15,
    local_scale_k: int = 7,
    metric: str = "euclidean",
    sparse_output: bool = False,
    mutual: bool = False,
    neighbors_fn: typing.Optional[NeighborsFn] = None) -> typing.Union[
        np.ndarray, sparse.csr_matrix]:
  """Compute Zelnik-Manor & Perona (2004) self-tuning local-scaling affinity.

  For each point ``i``, sets local scale ``sigma_i = d(x_i, x_{i}^{(k)})``
  (the distance to its ``local_scale_k``-th nearest neighbor) and weights
  each ``n_neighbors`` edge by ``exp(-d(x_i, x_j)^2 / (sigma_i * sigma_j))``.

  Reference:
    L. Zelnik-Manor and P. Perona, "Self-Tuning Spectral Clustering",
    NeurIPS 2004.

  Args:
    embeddings: 2D array of shape (n_samples, n_features)
    n_neighbors: number of nearest neighbors per node
    local_scale_k: neighbor index used to estimate local scale sigma_i
    metric: distance metric passed to sklearn NearestNeighbors
    sparse_output: if True, return a scipy.sparse.csr_matrix instead of dense
      ndarray (recommended for large N)
    mutual: if True, keep only mutual k-NN edges (geometric mean); otherwise
      symmetrize with 0.5 * (W + W^T)
    neighbors_fn: optional pluggable ANN callable
      ``(embeddings, k) -> (distances, indices)`` (e.g. wrapping ``faiss``,
      ``hnswlib``, or ``pynndescent``) replacing exact sklearn NearestNeighbors

  Returns:
    symmetric affinity matrix of shape (n_samples, n_samples)
  """
  n = embeddings.shape[0]
  if n == 0:
    return sparse.csr_matrix((0, 0)) if sparse_output else np.zeros((0, 0))
  if n == 1:
    return sparse.eye(1, format="csr") if sparse_output else np.ones((1, 1))
  if n_neighbors < 1:
    raise ValueError("n_neighbors must be >= 1")
  if local_scale_k < 1:
    raise ValueError("local_scale_k must be >= 1")

  if neighbors_fn is not None:
    nb_dists, nb_indices = _query_custom_neighbors(
        neighbors_fn, embeddings, n_neighbors)
    k_eff = nb_dists.shape[1]
    lk = min(local_scale_k - 1, k_eff - 1)
    sigma = nb_dists[:, lk].copy()
  else:
    k = min(n_neighbors + 1, n)
    nn = neighbors.NearestNeighbors(n_neighbors=k, metric=metric)
    nn.fit(embeddings)
    dists, indices = nn.kneighbors(embeddings)
    # Ensure non-negative distances (floating-point rounding in cosine metric).
    dists = np.maximum(dists, 0.0)
    nb_dists = dists[:, 1:]
    nb_indices = indices[:, 1:]
    k_eff = k - 1
    lk = min(local_scale_k - 1, k_eff - 1)
    sigma = nb_dists[:, lk].copy()
  # Guard against duplicate points where local k-th neighbor distance is 0.
  pos = sigma[sigma > EPS]
  fallback_sigma = float(np.median(pos)) if pos.size > 0 else 1.0
  sigma = np.where(sigma > EPS, sigma, fallback_sigma)

  rows = np.repeat(np.arange(n), k_eff)
  cols = nb_indices.ravel()
  edge_dists = nb_dists.ravel()
  denom = np.maximum(sigma[rows] * sigma[cols], EPS * EPS)
  weights = np.exp(-(edge_dists * edge_dists) / denom)
  graph = sparse.csr_matrix((weights, (rows, cols)), shape=(n, n))
  if mutual:
    graph = graph.multiply(graph.T).sqrt()
  else:
    graph = 0.5 * (graph + graph.T)
  if sparse_output:
    return graph.tocsr()
  return graph.toarray()


def compute_knn_affinity(
    embeddings: np.ndarray,
    n_neighbors: int = 15,
    mutual: bool = False,
    metric: str = "cosine",
    sparse_output: bool = False,
    neighbors_fn: typing.Optional[NeighborsFn] = None) -> typing.Union[
        np.ndarray, sparse.csr_matrix]:
  """Compute a symmetric or mutual k-nearest neighbors affinity graph.

  Args:
    embeddings: 2D array of shape (n_samples, n_features)
    n_neighbors: number of nearest neighbors per node
    mutual: if True, keep only mutual edges; otherwise symmetrize with average
    metric: distance metric ("cosine", "euclidean", etc.)
    sparse_output: if True, return a scipy.sparse.csr_matrix
    neighbors_fn: optional pluggable ANN callable
      ``(embeddings, k) -> (distances, indices)``

  Returns:
    symmetric affinity matrix of shape (n_samples, n_samples)
  """
  n = embeddings.shape[0]
  if n == 0:
    return sparse.csr_matrix((0, 0)) if sparse_output else np.zeros((0, 0))
  if n == 1:
    return sparse.eye(1, format="csr") if sparse_output else np.ones((1, 1))
  if n_neighbors < 1:
    raise ValueError("n_neighbors must be >= 1")
  if neighbors_fn is not None:
    nb_dists, nb_indices = _query_custom_neighbors(
        neighbors_fn, embeddings, n_neighbors)
    k_eff = nb_dists.shape[1]
  else:
    k = min(n_neighbors + 1, n)
    nn = neighbors.NearestNeighbors(n_neighbors=k, metric=metric)
    nn.fit(embeddings)
    dists, indices = nn.kneighbors(embeddings)
    dists = np.maximum(dists, 0.0)
    nb_dists = dists[:, 1:]
    nb_indices = indices[:, 1:]
    k_eff = k - 1
  rows = np.repeat(np.arange(n), k_eff)
  cols = nb_indices.ravel()
  if metric == "cosine":
    weights = np.clip(1.0 - nb_dists.ravel() / 2.0, 0.0, 1.0)
  else:
    med = float(np.median(nb_dists))
    scale = max(med, EPS)
    weights = np.exp(-(nb_dists.ravel() ** 2) / (2.0 * scale * scale))
  graph = sparse.csr_matrix((weights, (rows, cols)), shape=(n, n))
  if mutual:
    graph = graph.multiply(graph.T).sqrt()
  else:
    graph = 0.5 * (graph + graph.T)
  if sparse_output:
    return graph.tocsr()
  return graph.toarray()


def compute_vmf_affinity(
    embeddings: np.ndarray,
    temperature: float = 0.09,
    n_neighbors: int = 20,
    adaptive_neighbors: bool = True,
    min_neighbors: int = 6,
    mutual: bool = False,
    sparse_output: bool = True,
    neighbors_fn: typing.Optional[NeighborsFn] = None) -> typing.Union[
        np.ndarray, sparse.csr_matrix]:
  """Compute spherical von Mises-Fisher (exponential cosine) k-NN affinity.

  Connects each L2-normalized embedding to its nearest cosine neighbors with
  edge weight ``exp(-(1 - cos(x_i, x_j)) / temperature)``, which corresponds
  to a sparse von Mises-Fisher kernel with concentration ``1 / temperature``.
  Well-suited for speaker diarization and hyperspherical neural embeddings.

  Args:
    embeddings: 2D array of shape (n_samples, n_features)
    temperature: positive softmax/vMF temperature controlling edge sharpness
    n_neighbors: maximum number of nearest neighbors per node
    adaptive_neighbors: if True, adapt effective k gently with sqrt(N) so
      short sessions avoid over-connecting minority clusters
    min_neighbors: lower bound for adaptive k (before clamping to N // 4)
    mutual: if True, keep only mutual k-NN edges (geometric mean); otherwise
      symmetrize with 0.5 * (W + W^T)
    sparse_output: if True, return a scipy.sparse.csr_matrix (default True)
    neighbors_fn: optional pluggable ANN callable
      ``(unit_embeddings, k) -> (cosine_distances, indices)`` where
      ``cosine_distances = 1 - cos(x_i, x_j)`` (e.g. wrapping ``faiss`` or
      ``hnswlib`` for O(N log N) graph construction)

  Returns:
    symmetric affinity matrix of shape (n_samples, n_samples)
  """
  n = embeddings.shape[0]
  if n == 0:
    return sparse.csr_matrix((0, 0)) if sparse_output else np.zeros((0, 0))
  if n == 1:
    return sparse.eye(1, format="csr") if sparse_output else np.ones((1, 1))
  if temperature <= 0:
    raise ValueError("temperature must be positive")
  if n_neighbors < 1:
    raise ValueError("n_neighbors must be >= 1")
  if min_neighbors < 1:
    raise ValueError("min_neighbors must be >= 1")

  norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
  normed = embeddings / np.maximum(norms, EPS)

  if adaptive_neighbors:
    k_eff = int(np.clip(round(1.5 * np.sqrt(n)), min_neighbors, n_neighbors))
    k_eff = min(k_eff, max(3, n // 4))
  else:
    k_eff = n_neighbors
  k_eff = min(k_eff, n - 1)

  inv_temp = 1.0 / float(temperature)
  if neighbors_fn is not None:
    nb_dists, nb_indices = _query_custom_neighbors(
        neighbors_fn, normed, k_eff)
    k_used = nb_dists.shape[1]
    rows = np.repeat(np.arange(n), k_used)
    cols = nb_indices.ravel()
    weights = np.exp(-nb_dists.ravel() * inv_temp)
  else:
    # Chunked BLAS cosine similarity + argpartition avoids sklearn NN overhead
    # (5-6x faster on large N) while keeping peak memory O(chunk * N).
    mat = normed.astype(np.float32, copy=False) if n > 512 else normed
    chunk_size = 512
    cols_list = []
    weights_list = []
    for start in range(0, n, chunk_size):
      end = min(start + chunk_size, n)
      b = end - start
      block = np.matmul(mat[start:end], mat.T)
      block[np.arange(b), np.arange(start, end)] = -np.inf
      top_idx = np.argpartition(block, kth=n - k_eff, axis=1)[:, -k_eff:]
      top_sim = block[np.arange(b)[:, None], top_idx].astype(np.float64)
      dists = np.maximum(1.0 - top_sim, 0.0)
      cols_list.append(top_idx.ravel())
      weights_list.append(np.exp(-dists.ravel() * inv_temp))

    rows = np.repeat(np.arange(n), k_eff)
    cols = np.concatenate(cols_list)
    weights = np.concatenate(weights_list)
  graph = sparse.csr_matrix((weights, (rows, cols)), shape=(n, n))
  if mutual:
    graph = graph.multiply(graph.T).sqrt()
  else:
    graph = 0.5 * (graph + graph.T)
  if sparse_output:
    return graph.tocsr()
  return graph.toarray()


def make_affinity_function(
    affinity_type: AffinityType,
    **kwargs) -> typing.Callable:
  """Create an affinity callable from an ``AffinityType`` enum and options."""
  if not isinstance(affinity_type, AffinityType):
    raise TypeError("affinity_type must be an instance of AffinityType")
  if affinity_type == AffinityType.Cosine:
    return compute_cosine_affinity
  elif affinity_type == AffinityType.RawCosine:
    return functools.partial(compute_raw_cosine_affinity, **kwargs)
  elif affinity_type == AffinityType.SelfTuning:
    return functools.partial(compute_self_tuning_affinity, **kwargs)
  elif affinity_type == AffinityType.Rbf:
    return functools.partial(compute_rbf_affinity, **kwargs)
  elif affinity_type == AffinityType.KNN:
    return functools.partial(compute_knn_affinity, mutual=False, **kwargs)
  elif affinity_type == AffinityType.MutualKNN:
    return functools.partial(compute_knn_affinity, mutual=True, **kwargs)
  elif affinity_type == AffinityType.VonMisesFisher:
    return functools.partial(compute_vmf_affinity, **kwargs)
  else:
    raise ValueError("Unsupported affinity_type: {}".format(affinity_type))
