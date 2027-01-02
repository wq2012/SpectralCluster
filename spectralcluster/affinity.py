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
    mutual: bool = False) -> typing.Union[np.ndarray, sparse.csr_matrix]:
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

  k = min(n_neighbors + 1, n)
  nn = neighbors.NearestNeighbors(n_neighbors=k, metric=metric)
  nn.fit(embeddings)
  dists, indices = nn.kneighbors(embeddings)
  # Ensure non-negative distances (floating-point rounding in cosine metric).
  dists = np.maximum(dists, 0.0)
  lk = min(local_scale_k, k - 1)
  sigma = dists[:, lk].copy()
  # Guard against duplicate points where local k-th neighbor distance is 0.
  pos = sigma[sigma > EPS]
  fallback_sigma = float(np.median(pos)) if pos.size > 0 else 1.0
  sigma = np.where(sigma > EPS, sigma, fallback_sigma)

  rows = np.repeat(np.arange(n), k - 1)
  cols = indices[:, 1:].ravel()
  edge_dists = dists[:, 1:].ravel()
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
    sparse_output: bool = False) -> typing.Union[np.ndarray, sparse.csr_matrix]:
  """Compute a symmetric or mutual k-nearest neighbors affinity graph.

  Args:
    embeddings: 2D array of shape (n_samples, n_features)
    n_neighbors: number of nearest neighbors per node
    mutual: if True, keep only mutual edges; otherwise symmetrize with average
    metric: distance metric ("cosine", "euclidean", etc.)
    sparse_output: if True, return a scipy.sparse.csr_matrix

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
  k = min(n_neighbors + 1, n)
  nn = neighbors.NearestNeighbors(n_neighbors=k, metric=metric)
  nn.fit(embeddings)
  dists, indices = nn.kneighbors(embeddings)
  dists = np.maximum(dists, 0.0)
  rows = np.repeat(np.arange(n), k - 1)
  cols = indices[:, 1:].ravel()
  if metric == "cosine":
    weights = np.clip(1.0 - dists[:, 1:].ravel() / 2.0, 0.0, 1.0)
  else:
    med = float(np.median(dists[:, 1:]))
    scale = max(med, EPS)
    weights = np.exp(-(dists[:, 1:].ravel() ** 2) / (2.0 * scale * scale))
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
    sparse_output: bool = True) -> typing.Union[np.ndarray, sparse.csr_matrix]:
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

  # Chunked BLAS cosine similarity + argpartition avoids sklearn NN overhead
  # (5-6x faster on large N) while keeping peak memory O(chunk * N).
  mat = normed.astype(np.float32, copy=False) if n > 512 else normed
  chunk_size = 512
  cols_list = []
  weights_list = []
  inv_temp = 1.0 / float(temperature)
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
