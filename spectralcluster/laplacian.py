"""Laplacian matrix."""

import enum
import numpy as np
from scipy import sparse
import typing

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


def compute_laplacian(
    affinity: typing.Union[np.ndarray, sparse.spmatrix],
    laplacian_type: LaplacianType = LaplacianType.GraphCut,
    eps: float = EPS) -> typing.Union[np.ndarray, sparse.csr_matrix]:
  """Compute the Laplacian matrix (supports both dense ndarray and sparse).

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

  if sparse.issparse(affinity):
    aff_csr = affinity.tocsr()
    degree = np.asarray(aff_csr.sum(axis=1)).ravel()
    lap_sp = sparse.diags(degree, format="csr") - aff_csr
    if laplacian_type == LaplacianType.Unnormalized:
      return lap_sp.tocsr()
    elif laplacian_type == LaplacianType.RandomWalk:
      degree_norm = sparse.diags(1.0 / (degree + eps), format="csr")
      return (degree_norm @ lap_sp).tocsr()
    elif laplacian_type == LaplacianType.GraphCut:
      degree_norm = sparse.diags(1.0 / (np.sqrt(degree) + eps), format="csr")
      return (degree_norm @ lap_sp @ degree_norm).tocsr()
    else:
      raise ValueError("Unsupported laplacian_type.")

  degree = np.sum(affinity, axis=1)
  laplacian = np.diag(degree) - affinity
  if laplacian_type == LaplacianType.Unnormalized:
    return laplacian
  elif laplacian_type == LaplacianType.RandomWalk:
    # Random walk normalized version
    degree_norm = 1.0 / (degree + eps)
    return degree_norm[:, None] * laplacian
  elif laplacian_type == LaplacianType.GraphCut:
    # Graph cut normalized version
    degree_norm = 1.0 / (np.sqrt(degree) + eps)
    return degree_norm[:, None] * laplacian * degree_norm[None, :]
  else:
    raise ValueError("Unsupported laplacian_type.")
