"""Laplacian matrix."""

import enum
import numpy as np

EPS = 1e-10


class LaplacianType(enum.Enum):
  """Different types of Laplacian matrix."""
  # The affinity matrix, not a Laplacian: W
  Affinity = enum.auto()

  # The unnormalized Laplacian: L = D - W
  Unnormalized = enum.auto()

  # The random walk view normalized Laplacian:  D^{-1} * L
  RandomWalk = enum.auto()

  # The graph cut view normalized Laplacian: D^{-1/2} * L * D^{-1/2}
  GraphCut = enum.auto()


def compute_laplacian(affinity: np.ndarray,
                      laplacian_type: LaplacianType = LaplacianType.GraphCut,
                      eps: float = EPS) -> np.ndarray:
  """Compute the Laplacian matrix.

  Args:
    affinity: the affinity matrix of input data
    laplacian_type: a LaplacianType
    eps: a small value for numerical stability

  Returns:
    the Laplacian matrix

  Raises:
    TypeError: if laplacian_type is not a LaplacianType
    ValueError: if laplacian_type is not supported
  """
  if not isinstance(laplacian_type, LaplacianType):
    raise TypeError("laplacian_type must be a LaplacianType")
  if laplacian_type == LaplacianType.Affinity:
    return affinity

  # Build D - W in one output buffer. Use the sum dtype so that small
  # integers are promoted just as they would be with np.diag(degree) - W.
  degree = np.sum(affinity, axis=1)
  laplacian = np.subtract(0, affinity, dtype=degree.dtype)
  laplacian[np.diag_indices_from(laplacian)] += degree
  if laplacian_type == LaplacianType.Unnormalized:
    return laplacian
  if laplacian_type == LaplacianType.RandomWalk:
    degree_norm = 1.0 / (degree + eps)
  elif laplacian_type == LaplacianType.GraphCut:
    degree_norm = 1.0 / (np.sqrt(degree) + eps)
  else:
    raise ValueError("Unsupported laplacian_type.")

  # Normalization can promote integer inputs. Reuse floating-point storage
  # when possible and never write into the caller's affinity matrix.
  dtype = np.result_type(laplacian, degree_norm)
  laplacian = laplacian.astype(dtype, copy=False)
  laplacian *= degree_norm[:, None]
  if laplacian_type == LaplacianType.GraphCut:
    laplacian *= degree_norm[None, :]
  return laplacian
