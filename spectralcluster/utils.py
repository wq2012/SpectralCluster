"""Utility functions."""

import enum
import numpy as np
import typing

EPS = 1e-10


class EigenGapType(enum.Enum):
  """Different types of the eigengap computation."""
  # Eigengap is the ratio of two eigenvalues
  Ratio = enum.auto()

  # Eigengap is the subtraction of two eigenvalues, and it is normalized
  # by the maximum eigenvalue
  NormalizedDiff = enum.auto()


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


def compute_sorted_eigenvectors(
    input_matrix: np.ndarray,
    descend: bool = True) -> typing.Tuple[np.ndarray, np.ndarray]:
  """Sort eigenvectors by the real part of eigenvalues.

  Args:
    input_matrix: the matrix to perform eigen analysis with shape (M, M)
    descend: sort eigenvalues in a descending order. Default is True

  Returns:
    w: sorted eigenvalues of shape (M,)
    v: sorted eigenvectors, where v[:, i] corresponds to ith largest
       eigenvalue

  Raises:
    TypeError: if input_matrix is not a numpy array
    ValueError: if input_matrix is not a 2D square matrix
  """
  if not isinstance(input_matrix, np.ndarray):
    raise TypeError("input_matrix must be a numpy array")
  if len(input_matrix.shape) != 2:
    raise ValueError("input_matrix must be 2-dimensional")
  if input_matrix.shape[0] != input_matrix.shape[1]:
    raise ValueError("input_matrix must be a square matrix")

  # Eigen decomposition: use eigh if real and symmetric, otherwise eig.
  if (np.isrealobj(input_matrix) and
      np.all(np.isfinite(input_matrix)) and
      np.allclose(input_matrix, input_matrix.T)):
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
  return w, v


def compute_number_of_clusters(eigenvalues: np.ndarray,
                               max_clusters: typing.Optional[int] = None,
                               stop_eigenvalue: float = 1e-2,
                               eigengap_type: EigenGapType = EigenGapType.Ratio,
                               descend: bool = True,
                               eps: float = EPS) -> typing.Tuple[int, float]:
  """Compute number of clusters using EigenGap principle.

  Use maximum EigenGap principle to find the number of clusters.

  Args:
    eigenvalues: sorted eigenvalues of the affinity matrix
    max_clusters: max number of clusters allowed
    stop_eigenvalue: we do not look at eigen values smaller than this
    eigengap_type: the type of the eigengap computation
    descend: sort eigenvalues in a descending order. Default is True
    eps: a small value for numerical stability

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

  if not descend:
    # The first eigen value is always 0 in an ascending order
    for i in range(1, range_end - 1):
      if eigengap_type == EigenGapType.Ratio:
        delta = eigenvalues[i + 1] / (eigenvalues[i] + eps)
      elif eigengap_type == EigenGapType.NormalizedDiff:
        delta = (eigenvalues[i + 1] - eigenvalues[i]) / np.maximum(
            np.max(eigenvalues), eps)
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
        delta = (eigenvalues[i - 1] - eigenvalues[i]) / np.maximum(
            np.max(eigenvalues), eps)
      else:
        raise ValueError("Unsupported eigengap_type")
      if delta > max_delta:
        max_delta = delta
        max_delta_index = i

  return max_delta_index, max_delta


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
  new_labels = labels.copy()
  max_label = -1
  label_map = {}
  for element in labels.tolist():
    if element not in label_map:
      max_label += 1
      label_map[element] = max_label
  for key in label_map:
    new_labels[labels == key] = label_map[key]
  return new_labels


def get_cluster_centroids(
    embeddings: np.ndarray, labels: np.ndarray
    ) -> np.ndarray:
  """Get the centroids of each cluster from the embeddings.

  Args:
    embeddings: numpy array of shape (n_samples, n_features)
    labels: numpy array of shape (n_samples, )

  Returns:
    numpy array of shape (n_clusters, n_features)
  """
  n_clusters = max(labels) + 1
  centroids = []
  for i in range(n_clusters):
    cluster_embeddings = embeddings[labels == i, :]
    cluster_centroid = np.mean(cluster_embeddings, axis=0)
    centroids.append(cluster_centroid)
  return np.stack(centroids)


def chain_labels(
    pre_labels: typing.Optional[np.ndarray],
    main_labels: np.ndarray
    ) -> np.ndarray:
  """Chain the results with pre-clusterer.

  Args:
    pre_labels: labels of pre-clusterer of shape (n_samples, ); if None,
      simply return main_labels
    main_labels: labels of main clusterer of shape (U1, )

  Returns:
    final labels of shape (n_samples, )

  ValueError: if main_labels has wrong shape
  """
  if pre_labels is None:
    return main_labels
  U1 = int(max(pre_labels) + 1)
  if U1 != main_labels.shape[0]:
    raise ValueError(
      "pre_labels has {} values while main_labels has {} rows.".format(
          U1, main_labels.shape[0]))
  final_labels = np.zeros(pre_labels.shape)
  for i in range(U1):
    final_labels[pre_labels == i] = main_labels[i]
  return final_labels
