"""Utility functions."""

import enum
import numpy as np
from scipy import linalg
from scipy import sparse
from scipy.sparse import linalg as sparse_linalg
import typing

EPS = 1e-10
_TRUNCATED_MIN_N = 128
_EIGSH_MIN_N = 400
_SPARSE_DENSITY_THRESHOLD = 0.03
_EIGSH_MAX_SHIFT = 4.0
_EIGSH_TOL = 1e-7
_EIGSH_CHECK_TOL = 1e-3


class EigenGapType(enum.Enum):
  """Different types of the eigengap / cluster-count estimation."""
  # Eigengap is the ratio of two eigenvalues
  Ratio = enum.auto()

  # Eigengap is the subtraction of two eigenvalues, and it is normalized
  # by the maximum eigenvalue
  NormalizedDiff = enum.auto()

  # Eigenvector alignment cost (Zelnik-Manor & Perona, NeurIPS 2004).
  # Picks the largest K whose rotated eigenvector alignment cost is within
  # tolerance of the global minimum.
  AlignmentCost = enum.auto()

  # Regularized eigengap ratio (lambda_{i+1} - lambda_i) / (lambda_i + reg),
  # interpolating between NormalizedDiff near 0 and Ratio for larger
  # eigenvalues while preventing near-zero blowup on sparse/disconnected graphs.
  RegularizedRatio = enum.auto()


def compute_affinity_matrix(embeddings: np.ndarray) -> np.ndarray:
  """Compute the affinity matrix from data.

  Note that the range of affinity is [0, 1].

  Args:
    embeddings: numpy array of shape (n_samples, n_features)

  Returns:
    affinity: numpy array of shape (n_samples, n_samples)
  """
  # Normalize the data.
  l2_norms = np.linalg.norm(embeddings, axis=1)
  embeddings_normalized = embeddings / np.maximum(l2_norms[:, None], EPS)
  # Compute cosine similarities. Range is [-1,1].
  cosine_similarities = np.matmul(embeddings_normalized,
                                  np.transpose(embeddings_normalized))
  # Compute the affinity. Range is [0,1].
  # Note that this step is not mentioned in the paper!
  affinity = (cosine_similarities + 1.0) / 2.0

  return affinity


def _deterministic_v0(n: int) -> np.ndarray:
  """Deterministic pseudo-random starting vector for Lanczos (eigsh)."""
  return np.random.default_rng(0).standard_normal(n)


def _eigsh_largest(
    mat: typing.Union[np.ndarray, sparse.spmatrix],
    k: int) -> typing.Tuple[np.ndarray, np.ndarray]:
  """Compute the k largest eigenpairs of a symmetric matrix with Lanczos.

  Lanczos iterations from a single starting vector can miss copies of repeated
  (or almost repeated) eigenvalues, such as the eigenvalue 1.0 that the
  normalized similarity has once for every well separated cluster. Therefore,
  search the orthogonal complement of the found eigenvectors with fresh
  independent starting vectors until no larger eigenvalues remain.
  """
  n = mat.shape[0]
  rng = np.random.default_rng(0)
  v0 = rng.standard_normal(n)
  vals, vecs = sparse_linalg.eigsh(mat, k=k, which="LA", tol=_EIGSH_TOL, v0=v0)
  bound = float(np.max(np.asarray(abs(mat).sum(axis=1))))
  if bound <= 0.0:
    return vals, vecs

  for _ in range(k):
    # Shift known eigenvalues below all remaining eigenvalues (-2 * bound).
    shifts = vals + 2.0 * bound

    def deflated(x, shifts=shifts, vecs=vecs):
      x = np.ravel(x)
      return mat @ x - vecs @ (shifts * (vecs.T @ x))

    # Draw a fresh deterministic probe vector orthogonal to the found subspace
    # so the deflated Krylov space is not blind to multiplicities missed by v0.
    v_probe = rng.standard_normal(n)
    v_probe = v_probe - vecs @ (vecs.T @ v_probe)
    probe_norm = float(np.linalg.norm(v_probe))
    if probe_norm <= 1e-8:
      return vals, vecs
    v_probe = v_probe / probe_norm

    operator = sparse_linalg.LinearOperator(
        (n, n), matvec=deflated, dtype=np.float64)
    min_val = float(np.min(vals))
    scale_val = max(float(np.max(np.abs(vals))), 1e-12)
    probe_vals, probe_vecs = sparse_linalg.eigsh(
        operator, k=1, which="LA", tol=_EIGSH_CHECK_TOL, v0=v_probe)
    largest = float(probe_vals[0])
    if largest <= min_val + _EIGSH_CHECK_TOL * scale_val:
      return vals, vecs

    # Warm-start fine refinement from the coarse Ritz vector (or accept
    # directly if its deflated residual already meets _EIGSH_TOL).
    v_warm = probe_vecs[:, 0]
    v_warm = v_warm - vecs @ (vecs.T @ v_warm)
    warm_norm = float(np.linalg.norm(v_warm))
    v_fine = (v_warm / warm_norm) if warm_norm > 1e-8 else v_probe
    res = deflated(v_fine) - largest * v_fine
    if float(np.linalg.norm(res)) <= _EIGSH_TOL * max(abs(largest), 1.0):
      new_val = largest
      nv = v_fine
    else:
      fine_vals, fine_vecs = sparse_linalg.eigsh(
          operator, k=1, which="LA", tol=_EIGSH_TOL, v0=v_fine)
      new_val = float(fine_vals[0])
      nv = fine_vecs[:, 0]

    if new_val <= min_val + _EIGSH_TOL * scale_val:
      return vals, vecs

    keep = np.argsort(-vals)[:k - 1]
    vecs_keep = vecs[:, keep]
    # Re-orthogonalize against kept eigenvectors to prevent drift over rounds.
    nv = nv - vecs_keep @ (vecs_keep.T @ nv)
    nv_norm = float(np.linalg.norm(nv))
    if nv_norm <= 1e-8:
      return vals, vecs
    nv = nv / nv_norm
    vals = np.append(vals[keep], new_val)
    vecs = np.column_stack([vecs_keep, nv])

  return vals, vecs


def compute_max_eigenvalue(
    input_matrix: typing.Union[np.ndarray, sparse.spmatrix]) -> float:
  """Compute the largest real eigenvalue of a square matrix.

  Uses Lanczos (eigsh) for large symmetric or sparse matrices and falls back
  to scipy.linalg.eigh / np.linalg.eig when needed.

  Args:
    input_matrix: 2D square matrix of shape (M, M)

  Returns:
    largest real eigenvalue as float
  """
  n = input_matrix.shape[0]
  if n == 0:
    return 0.0
  if sparse.issparse(input_matrix):
    mat = input_matrix.tocsr()
    if n >= 8:
      try:
        v0 = _deterministic_v0(n)
        vals = sparse_linalg.eigsh(
            mat, k=1, which="LA", return_eigenvectors=False,
            tol=_EIGSH_TOL, v0=v0)
        return float(vals[0])
      except (sparse_linalg.ArpackError, ValueError, RuntimeError):
        pass
    dense = mat.toarray()
    vals = linalg.eigh(
        dense,
        subset_by_index=[n - 1, n - 1],
        eigvals_only=True,
        driver="evr")
    return float(vals[0])
  if (np.isrealobj(input_matrix) and
      np.all(np.isfinite(input_matrix)) and
      np.allclose(input_matrix, input_matrix.T)):
    if n >= _EIGSH_MIN_N:
      try:
        mat = (
            sparse.csr_matrix(input_matrix)
            if np.count_nonzero(input_matrix) < (
                _SPARSE_DENSITY_THRESHOLD * n * n)
            else input_matrix)
        v0 = _deterministic_v0(n)
        vals = sparse_linalg.eigsh(
            mat, k=1, which="LA", return_eigenvectors=False,
            tol=_EIGSH_TOL, v0=v0)
        return float(vals[0])
      except (sparse_linalg.ArpackError, ValueError, RuntimeError):
        pass
    vals = linalg.eigh(
        input_matrix,
        subset_by_index=[n - 1, n - 1],
        eigvals_only=True,
        driver="evr")
    return float(vals[0])
  vals = np.linalg.eigvals(input_matrix).real
  return float(np.max(vals))


def compute_min_eigenvalue(
    input_matrix: typing.Union[np.ndarray, sparse.spmatrix]) -> float:
  """Compute the smallest real eigenvalue of a symmetric square matrix."""
  n = input_matrix.shape[0]
  if n == 0:
    return 0.0
  if sparse.issparse(input_matrix):
    mat = input_matrix.tocsr().astype(np.float64)
    if n >= 8:
      try:
        v0 = _deterministic_v0(n)
        vals = sparse_linalg.eigsh(
            mat, k=1, which="SA", return_eigenvectors=False,
            tol=_EIGSH_TOL, v0=v0)
        return float(vals[0])
      except (sparse_linalg.ArpackError, ValueError, RuntimeError):
        pass
    dense = mat.toarray()
    dense = 0.5 * (dense + dense.T)
    vals = linalg.eigh(
        dense, subset_by_index=[0, 0], eigvals_only=True, driver="evr")
    return float(vals[0])
  if (np.isrealobj(input_matrix) and
      np.all(np.isfinite(input_matrix)) and
      np.allclose(input_matrix, input_matrix.T)):
    if n >= _EIGSH_MIN_N:
      try:
        mat = (
            sparse.csr_matrix(input_matrix)
            if np.count_nonzero(input_matrix) < (
                _SPARSE_DENSITY_THRESHOLD * n * n)
            else input_matrix)
        v0 = _deterministic_v0(n)
        vals = sparse_linalg.eigsh(
            mat, k=1, which="SA", return_eigenvectors=False,
            tol=_EIGSH_TOL, v0=v0)
        return float(vals[0])
      except (sparse_linalg.ArpackError, ValueError, RuntimeError):
        pass
    vals = linalg.eigh(
        input_matrix, subset_by_index=[0, 0], eigvals_only=True, driver="evr")
    return float(vals[0])
  vals = np.linalg.eigvals(input_matrix).real
  return float(np.min(vals))


def _sparse_connected_symmetric_eigh(
    mat: sparse.csr_matrix,
    k: int,
    descend: bool) -> typing.Tuple[np.ndarray, np.ndarray]:
  """Compute top-k or bottom-k eigenpairs of a connected sparse sym matrix."""
  n = mat.shape[0]
  if n == 1:
    return np.array([float(mat[0, 0])]), np.ones((1, 1), dtype=np.float64)
  if n >= 256 and k < n - 2:
    try:
      if descend:
        return _eigsh_largest(mat, k)
      row_abs_sum = np.asarray(np.abs(mat).sum(axis=1)).ravel()
      shift = float(np.max(row_abs_sum)) + 1.0
      if shift <= _EIGSH_MAX_SHIFT or n > 2048:
        shifted = sparse.eye(n, format="csr", dtype=np.float64) * shift - mat
        vals_s, vecs = _eigsh_largest(shifted, k)
        return shift - vals_s, vecs
    except (sparse_linalg.ArpackError, ValueError, RuntimeError):
      pass
  dense = mat.toarray()
  dense = 0.5 * (dense + dense.T)
  if k < n:
    subset = [n - k, n - 1] if descend else [0, k - 1]
    return linalg.eigh(dense, subset_by_index=subset, driver="evr")
  return np.linalg.eigh(dense)


def _sparse_symmetric_eigh(
    input_matrix: sparse.spmatrix,
    k: int,
    descend: bool) -> typing.Tuple[np.ndarray, np.ndarray]:
  """Compute top-k or bottom-k eigenpairs of a real symmetric sparse matrix.

  Decomposes disconnected graphs into connected components so exact degenerate
  component eigenvalues (e.g. mu = 1.0 for normalized similarity or lambda = 0
  for Laplacians) are never missed by single-vector Lanczos (ARPACK).
  """
  n = input_matrix.shape[0]
  mat = input_matrix.tocsr().astype(np.float64)
  n_comp, comp_labels = sparse.csgraph.connected_components(
      mat, directed=False)
  if n_comp <= 1:
    return _sparse_connected_symmetric_eigh(mat, k, descend)

  comp_results = []
  all_vals = []
  for c in range(n_comp):
    idx = np.flatnonzero(comp_labels == c)
    kc = min(k, int(idx.size))
    sub_mat = mat[idx][:, idx]
    sub_vals, sub_vecs = _sparse_connected_symmetric_eigh(
        sub_mat, kc, descend)
    comp_results.append((idx, sub_vals, sub_vecs))
    all_vals.append(sub_vals)

  flat_vals = np.concatenate(all_vals)
  order = np.argsort(-flat_vals) if descend else np.argsort(flat_vals)
  selected = order[:k]
  out_vals = flat_vals[selected]
  out_vecs = np.zeros((n, selected.size), dtype=np.float64)

  # Map each global flat index back to its (component, local_col).
  offsets = np.cumsum([0] + [r[1].size for r in comp_results])
  for out_col, flat_i in enumerate(selected):
    c = int(np.searchsorted(offsets, flat_i, side="right")) - 1
    local_col = int(flat_i - offsets[c])
    idx, _, sub_vecs = comp_results[c]
    out_vecs[idx, out_col] = sub_vecs[:, local_col]
  return out_vals, out_vecs


def _truncated_symmetric_eigh(
    input_matrix: np.ndarray,
    k: int,
    descend: bool) -> typing.Tuple[np.ndarray, np.ndarray]:
  """Compute top-k or bottom-k eigenpairs of a real symmetric matrix."""
  n = input_matrix.shape[0]
  if n >= _EIGSH_MIN_N:
    try:
      is_sparse = (
          np.count_nonzero(input_matrix) < _SPARSE_DENSITY_THRESHOLD * n * n)
      if descend:
        mat = sparse.csr_matrix(input_matrix) if is_sparse else input_matrix
        return _eigsh_largest(mat, k)
      # Shift so smallest eigenvalues of M become largest eigenvalues of S.
      # Only use shifted Lanczos when shift is small (normalized Laplacians);
      # for large-shift unnormalized Laplacians, LAPACK evr is much faster.
      shift = float(np.max(np.sum(np.abs(input_matrix), axis=1))) + 1.0
      if shift <= _EIGSH_MAX_SHIFT:
        if is_sparse:
          shifted = (
              sparse.eye(n, format="csr", dtype=np.float64) * shift -
              sparse.csr_matrix(input_matrix))
        else:
          shifted = -np.asarray(input_matrix, dtype=np.float64)
          shifted[np.diag_indices(n)] += shift
        vals_s, vecs = _eigsh_largest(shifted, k)
        return shift - vals_s, vecs
    except (sparse_linalg.ArpackError, ValueError, RuntimeError):
      pass

  if descend:
    subset = [n - k, n - 1]
  else:
    subset = [0, k - 1]
  return linalg.eigh(input_matrix, subset_by_index=subset, driver="evr")


def compute_sorted_eigenvectors(
    input_matrix: typing.Union[np.ndarray, sparse.spmatrix],
    descend: bool = True,
    max_eigenvectors: typing.Optional[int] = None) -> (
        typing.Tuple[np.ndarray, np.ndarray]):
  """Sort eigenvectors by the real part of eigenvalues.

  Args:
    input_matrix: the matrix to perform eigen analysis with shape (M, M)
      (numpy ndarray or scipy sparse matrix)
    descend: sort eigenvalues in a descending order. Default is True
    max_eigenvectors: optional upper bound on the number of eigenpairs to
      compute. When set on large symmetric or sparse matrices, uses a truncated
      solver for significant speedups while preserving mathematical equivalence

  Returns:
    w: sorted eigenvalues of shape (K,) where K <= M
    v: sorted eigenvectors of shape (M, K), where v[:, i] corresponds to the
       ith eigenvalue

  Raises:
    TypeError: if input_matrix is not a numpy array or sparse matrix
    ValueError: if input_matrix is not a 2D square matrix
  """
  is_sp = sparse.issparse(input_matrix)
  if not isinstance(input_matrix, np.ndarray) and not is_sp:
    raise TypeError("input_matrix must be a numpy array or sparse matrix")
  if len(input_matrix.shape) != 2:
    raise ValueError("input_matrix must be 2-dimensional")
  if input_matrix.shape[0] != input_matrix.shape[1]:
    raise ValueError("input_matrix must be a square matrix")

  n = input_matrix.shape[0]
  if is_sp:
    k = n if max_eigenvectors is None else min(int(max_eigenvectors), n)
    eigenvalues, eigenvectors = _sparse_symmetric_eigh(
        input_matrix, k, descend)
  else:
    use_truncated = (
        max_eigenvectors is not None and
        0 < max_eigenvectors < n and
        n >= _TRUNCATED_MIN_N and
        max_eigenvectors <= n // 3)

    # Eigen decomposition: use eigh/eigsh if real and symmetric, otherwise eig.
    if (np.isrealobj(input_matrix) and
        np.all(np.isfinite(input_matrix)) and
        np.allclose(input_matrix, input_matrix.T)):
      if use_truncated:
        eigenvalues, eigenvectors = _truncated_symmetric_eigh(
            input_matrix, int(max_eigenvectors), descend)
      else:
        eigenvalues, eigenvectors = np.linalg.eigh(input_matrix)
    else:
      eigenvalues, eigenvectors = np.linalg.eig(input_matrix)
      eigenvalues = eigenvalues.real
      eigenvectors = eigenvectors.real
  if descend:
    # Sort from largest to smallest.
    index_array = np.argsort(-eigenvalues)
  else:
    # Sort from smallest to largest.
    index_array = np.argsort(eigenvalues)
  # Re-order.
  w = eigenvalues[index_array]
  v = eigenvectors[:, index_array]
  if max_eigenvectors is not None and max_eigenvectors < w.shape[0]:
    w = w[:max_eigenvectors]
    v = v[:, :max_eigenvectors]
  return w, v


def compute_number_of_clusters(
    eigenvalues: np.ndarray,
    max_clusters: typing.Optional[int] = None,
    stop_eigenvalue: float = 1e-2,
    eigengap_type: EigenGapType = EigenGapType.Ratio,
    descend: bool = True,
    eps: float = EPS,
    max_eigenvalue: typing.Optional[float] = None,
    eigengap_reg: float = 0.02,
    min_clusters: int = 2) -> typing.Tuple[int, float]:
  """Compute number of clusters using EigenGap principle.

  Use maximum EigenGap principle to find the number of clusters.

  Args:
    eigenvalues: sorted eigenvalues of the affinity matrix
    max_clusters: max number of clusters allowed
    stop_eigenvalue: we do not look at eigen values smaller than this
    eigengap_type: the type of the eigengap computation
    descend: sort eigenvalues in a descending order. Default is True
    eps: a small value for numerical stability
    max_eigenvalue: optional largest eigenvalue of the full spectrum for
      NormalizedDiff when eigenvalues is truncated
    eigengap_reg: additive regularization floor for RegularizedRatio
    min_clusters: minimum cluster count considered when using RegularizedRatio
      on ascending Laplacian eigenvalues (setting 1 also inspects Fiedler gap)

  Returns:
    max_delta_index: number of clusters as an integer
    max_delta_norm: normalized maximum eigen gap
  """
  if not isinstance(eigengap_type, EigenGapType):
    raise TypeError("eigengap_type must be a EigenGapType")
  if len(eigenvalues) == 0:
    return 0, 0.0
  if len(eigenvalues) == 1:
    return 1, 0.0
  max_delta = 0.0
  max_delta_index = 0
  range_end = len(eigenvalues)
  if max_clusters and max_clusters + 1 < range_end:
    range_end = max_clusters + 1
  eig_norm = float(
      max_eigenvalue if max_eigenvalue is not None else np.max(eigenvalues))
  eig_norm = max(eig_norm, eps)
  reg = max(float(eigengap_reg), eps)

  if not descend:
    # The first eigen value is always 0 in an ascending order.
    # For RegularizedRatio with min_clusters == 1, also inspect the Fiedler
    # gap (i = 0) so tight single-cluster graphs select K = 1 directly.
    start_i = (
        0 if (eigengap_type == EigenGapType.RegularizedRatio and
              min_clusters == 1) else 1)
    for i in range(start_i, range_end - 1):
      if eigengap_type == EigenGapType.Ratio:
        delta = eigenvalues[i + 1] / (eigenvalues[i] + eps)
      elif eigengap_type == EigenGapType.NormalizedDiff:
        delta = (eigenvalues[i + 1] - eigenvalues[i]) / eig_norm
      elif eigengap_type == EigenGapType.RegularizedRatio:
        if i == 0 and float(eigenvalues[1]) < 0.20:
          continue
        delta = (
            (eigenvalues[i + 1] - eigenvalues[i]) /
            (max(float(eigenvalues[i]), 0.0) + reg))
      else:
        raise ValueError("Unsupported eigengap_type")
      if delta > max_delta:
        max_delta = delta
        max_delta_index = i + 1  # Index i means i+1 clusters
  else:
    for i in range(1, range_end):
      if eigenvalues[i - 1] < stop_eigenvalue:
        break
      if eigengap_type == EigenGapType.Ratio:
        delta = eigenvalues[i - 1] / (eigenvalues[i] + eps)
      elif eigengap_type == EigenGapType.NormalizedDiff:
        delta = (eigenvalues[i - 1] - eigenvalues[i]) / eig_norm
      elif eigengap_type == EigenGapType.RegularizedRatio:
        delta = (
            (eigenvalues[i - 1] - eigenvalues[i]) /
            (max(float(eigenvalues[i]), 0.0) + reg))
      else:
        raise ValueError("Unsupported eigengap_type")
      if delta > max_delta:
        max_delta = delta
        max_delta_index = i

  return max_delta_index, float(max_delta)


def enforce_ordered_labels(labels: np.ndarray) -> np.ndarray:
  """Transform the label sequence to an ordered form.

  This is the same type of label sequence used in the paper "Discriminative
  neural clustering for speaker diarisation". This makes the label sequence
  permutation invariant.

  Args:
    labels: an array of integers

  Returns:
    new_labels: an array of integers, where it starts with 0 and smaller
      labels always appear first
  """
  if labels.size == 0:
    return labels.copy()
  _, first_idx, inverse = np.unique(
      labels, return_index=True, return_inverse=True)
  order = np.argsort(first_idx)
  rank = np.empty_like(order)
  rank[order] = np.arange(len(order))
  return rank[inverse].astype(labels.dtype, copy=False)


def get_cluster_centroids(
    embeddings: np.ndarray,
    labels: np.ndarray,
    weights: typing.Optional[np.ndarray] = None) -> np.ndarray:
  """Get the centroids of each cluster from the embeddings.

  Args:
    embeddings: numpy array of shape (n_samples, n_features)
    labels: numpy array of shape (n_samples, )
    weights: optional positive weights of shape (n_samples, ) for computing
      weighted cluster centroids

  Returns:
    numpy array of shape (n_clusters, n_features)
  """
  labels_int = np.asarray(labels, dtype=np.intp)
  n_clusters = int(labels_int.max()) + 1
  if weights is None:
    counts = np.bincount(labels_int, minlength=n_clusters).astype(np.float64)
    sums = np.zeros((n_clusters, embeddings.shape[1]), dtype=np.float64)
    np.add.at(sums, labels_int, embeddings)
    return sums / np.maximum(counts[:, None], 1.0)
  weights_arr = np.asarray(weights, dtype=np.float64)
  weight_sums = np.bincount(
      labels_int, weights=weights_arr, minlength=n_clusters)
  sums = np.zeros((n_clusters, embeddings.shape[1]), dtype=np.float64)
  np.add.at(sums, labels_int, embeddings * weights_arr[:, None])
  return sums / np.maximum(weight_sums[:, None], EPS)


def chain_labels(
    pre_labels: typing.Optional[np.ndarray],
    main_labels: np.ndarray) -> np.ndarray:
  """Chain the results with pre-clusterer.

  Args:
    pre_labels: labels of pre-clusterer of shape (n_samples, ); if None,
      simply return main_labels
    main_labels: labels of main clusterer of shape (U1, )

  Returns:
    final labels of shape (n_samples, )

  Raises:
    ValueError: if main_labels has wrong shape
  """
  if pre_labels is None:
    return main_labels
  pre_int = np.asarray(pre_labels, dtype=np.intp)
  U1 = int(pre_int.max()) + 1
  if U1 != main_labels.shape[0]:
    raise ValueError(
        "pre_labels has {} values while main_labels has {} rows.".format(
            U1, main_labels.shape[0]))
  return main_labels[pre_int]
