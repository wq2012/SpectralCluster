import unittest

import numpy as np
from scipy import sparse
from spectralcluster import laplacian
from spectralcluster import utils

LaplacianType = laplacian.LaplacianType


class TestComputeLaplacian(unittest.TestCase):
  """Tests for the compute_laplacian function."""

  def test_affinity(self):
    matrix = np.array([[3, 4], [-4, 3], [6, 8], [-3, -4]])
    affinity = utils.compute_affinity_matrix(matrix)
    result = laplacian.compute_laplacian(
        affinity, laplacian_type=LaplacianType.Affinity)
    np.testing.assert_equal(affinity, result)

  def test_laplacian(self):
    matrix = np.array([[3, 4], [-4, 3], [6, 8], [-3, -4]])
    affinity = utils.compute_affinity_matrix(matrix)
    laplacian_matrix = laplacian.compute_laplacian(
        affinity, laplacian_type=LaplacianType.Unnormalized)
    expected = np.array([[1.5, -0.5, -1, 0], [-0.5, 1.5, -0.5, -0.5],
                         [-1, -0.5, 1.5, 0], [0, -0.5, 0, 0.5]])
    np.testing.assert_equal(expected, laplacian_matrix)

  def test_normalized_laplacian(self):
    matrix = np.array([[3, 4], [-4, 3], [6, 8], [-3, -4]])
    affinity = utils.compute_affinity_matrix(matrix)
    laplacian_norm = laplacian.compute_laplacian(
        affinity, laplacian_type=LaplacianType.GraphCut)
    expected = np.array([[0.6, -0.2, -0.4, 0], [-0.2, 0.6, -0.2, -0.26],
                         [-0.4, -0.2, 0.6, 0], [0, -0.26, 0, 0.33]])
    np.testing.assert_allclose(expected, laplacian_norm, atol=0.01)

  def test_random_walk_normalized_laplacian(self):
    matrix = np.array([[3, 4], [-4, 3], [6, 8], [-3, -4]])
    affinity = utils.compute_affinity_matrix(matrix)
    laplacian_norm = laplacian.compute_laplacian(
        affinity, laplacian_type=LaplacianType.RandomWalk)
    expected = np.array([[0.6, -0.2, -0.4, 0], [-0.2, 0.6, -0.2, -0.2],
                         [-0.4, -0.2, 0.6, 0], [0, -0.33, 0, 0.33]])
    np.testing.assert_allclose(expected, laplacian_norm, atol=0.01)

  def test_matches_dense_formula_without_mutating_input(self):
    for dtype in (np.float32, np.float64, np.int8, np.bool_):
      affinity = np.array([[90, 40, 2], [1, 3, 0], [0, 0, 0]], dtype=dtype)
      affinity.setflags(write=False)
      degree = affinity.sum(axis=1)
      dense = np.diag(degree) - affinity
      walk = 1.0 / (degree + laplacian.EPS)
      cut = 1.0 / (np.sqrt(degree) + laplacian.EPS)
      for kind, expected in (
          (LaplacianType.Unnormalized, dense),
          (LaplacianType.RandomWalk, walk[:, None] * dense),
          (LaplacianType.GraphCut, cut[:, None] * dense * cut[None, :])):
        with self.subTest(dtype=dtype, kind=kind):
          result = laplacian.compute_laplacian(affinity, kind)
          self.assertEqual(result.dtype, expected.dtype)
          np.testing.assert_array_equal(result, expected)

  def test_sparse_laplacians_match_dense(self):
    matrix = np.array([[3, 4], [-4, 3], [6, 8], [-3, -4]], dtype=np.float64)
    affinity = utils.compute_affinity_matrix(matrix)
    aff_sp = sparse.csr_matrix(affinity)
    for kind in (
        LaplacianType.Affinity,
        LaplacianType.Unnormalized,
        LaplacianType.RandomWalk,
        LaplacianType.GraphCut,
    ):
      with self.subTest(kind=kind):
        dense_res = laplacian.compute_laplacian(affinity, kind)
        sparse_res = laplacian.compute_laplacian(aff_sp, kind)
        self.assertTrue(sparse.issparse(sparse_res))
        assert isinstance(sparse_res, sparse.spmatrix)
        np.testing.assert_allclose(dense_res, sparse_res.toarray(), atol=1e-12)

  def test_invalid_laplacian_type(self):
    affinity = np.eye(3)
    with self.assertRaises(TypeError):
      laplacian.compute_laplacian(
          affinity, laplacian_type=None)  # pytype: disable=wrong-arg-types


if __name__ == "__main__":
  unittest.main()
