import unittest

import numpy as np
from spectralcluster import utils


class TestComputeAffinityMatrix(unittest.TestCase):
  """Tests for the compute_affinity_matrix function."""

  def test_4by2_matrix(self):
    matrix = np.array([[3, 4], [-4, 3], [6, 8], [-3, -4]])
    affinity = utils.compute_affinity_matrix(matrix)
    expected = np.array([[1, 0.5, 1, 0], [0.5, 1, 0.5, 0.5], [1, 0.5, 1, 0],
                         [0, 0.5, 0, 1]])
    np.testing.assert_equal(expected, affinity)


class TestComputeSortedEigenvectors(unittest.TestCase):
  """Tests for the compute_sorted_eigenvectors function."""

  def test_3by2_matrix(self):
    matrix = np.array([[1, 2], [3, 4], [1, 3]])
    affinity = utils.compute_affinity_matrix(matrix)
    w, v = utils.compute_sorted_eigenvectors(affinity)
    self.assertEqual((3,), w.shape)
    self.assertEqual((3, 3), v.shape)
    self.assertGreater(w[0], w[1])
    self.assertGreater(w[1], w[2])

  def test_ascend(self):
    matrix = np.array([[1, 2], [3, 4], [1, 3]])
    affinity = utils.compute_affinity_matrix(matrix)
    w, v = utils.compute_sorted_eigenvectors(affinity, descend=False)
    self.assertEqual((3,), w.shape)
    self.assertEqual((3, 3), v.shape)
    self.assertLess(w[0], w[1])
    self.assertLess(w[1], w[2])

  def test_asymmetric_and_invalid_inputs(self):
    asymmetric = np.array([[1.0, 2.0], [0.5, 3.0]])
    w, v = utils.compute_sorted_eigenvectors(asymmetric, descend=True)
    self.assertEqual((2,), w.shape)
    self.assertEqual((2, 2), v.shape)
    self.assertGreater(w[0], w[1])

    with self.assertRaises(TypeError):
      utils.compute_sorted_eigenvectors(
          [[1.0, 0.0], [0.0, 1.0]])  # pytype: disable=wrong-arg-types
    with self.assertRaises(ValueError):
      utils.compute_sorted_eigenvectors(np.zeros((3,)))
    with self.assertRaises(ValueError):
      utils.compute_sorted_eigenvectors(np.zeros((2, 3)))


class TestComputeNumberOfClusters(unittest.TestCase):
  """Tests for the compute_number_of_clusters function."""

  def test_5_values(self):
    eigenvalues = np.array([1.0, 0.9, 0.8, 0.2, 0.1])
    result, max_delta_norm = utils.compute_number_of_clusters(eigenvalues)
    self.assertEqual(3, result)
    np.testing.assert_allclose(4.0, max_delta_norm, atol=0.01)

  def test_max_clusters(self):
    max_clusters = 2
    eigenvalues = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5])

    result_1, max_delta_norm_1 = utils.compute_number_of_clusters(eigenvalues)
    self.assertEqual(5, result_1)
    np.testing.assert_allclose(1.2, max_delta_norm_1, atol=0.01)

    result_2, max_delta_norm_2 = utils.compute_number_of_clusters(
        eigenvalues, max_clusters=max_clusters)
    self.assertEqual(max_clusters, result_2)
    np.testing.assert_allclose(1.125, max_delta_norm_2, atol=0.01)

  def test_ascend(self):
    eigenvalues = np.array([1.0, 0.9, 0.8, 0.2, 0.1])
    result, max_delta_norm = utils.compute_number_of_clusters(
        eigenvalues, max_clusters=3, descend=False)
    self.assertEqual(2, result)
    np.testing.assert_allclose(0.88, max_delta_norm, atol=0.01)

  def test_normalized_diff_ascend_and_errors(self):
    eigenvalues = np.array([0.0, 0.1, 0.2, 0.8, 1.0])
    result, max_delta_norm = utils.compute_number_of_clusters(
        eigenvalues,
        eigengap_type=utils.EigenGapType.NormalizedDiff,
        descend=False)
    self.assertEqual(3, result)
    np.testing.assert_allclose(0.6, max_delta_norm, atol=0.01)

    with self.assertRaises(TypeError):
      utils.compute_number_of_clusters(
          eigenvalues,
          eigengap_type="invalid")  # pytype: disable=wrong-arg-types

  def test_empty_and_single_eigenvalues(self):
    self.assertEqual((0, 0.0), utils.compute_number_of_clusters(np.array([])))
    self.assertEqual(
        (1, 0.0), utils.compute_number_of_clusters(np.array([1.0])))


class TestEnforceOrderedLabels(unittest.TestCase):
  """Tests for the enforce_ordered_labels function."""

  def test_small_array(self):
    labels = np.array([2, 2, 1, 0, 3, 3, 1])
    expected = np.array([0, 0, 1, 2, 3, 3, 1])
    result = utils.enforce_ordered_labels(labels)
    np.testing.assert_equal(expected, result)

  def test_empty_array(self):
    result = utils.enforce_ordered_labels(np.array([], dtype=int))
    self.assertEqual((0,), result.shape)


class TestGetClusterCentroids(unittest.TestCase):
  """Tests for the def get_cluster_centroids function."""

  def test_get_centroids(self):
    embeddings = np.array([
      [1, 2],
      [3, 4],
      [5, 6],
      [7, 8],
      [9, 0]])

    labels = np.array([0, 1, 1, 2, 0])

    expected = np.array([
      [5, 1],
      [4, 5],
      [7, 8]])

    centroids = utils.get_cluster_centroids(embeddings, labels)

    np.testing.assert_equal(expected, centroids)


class TestChainLabels(unittest.TestCase):
  """Tests for the chain_labels function."""

  def test_chain(self):
    pre_labels = np.array([
        0, 0, 1, 1, 2, 3, 1, 1, 5, 4,
    ])
    main_labels = np.array([
        0, 0, 1, 1, 1, 1,
    ])
    expected = np.array([
        0, 0, 0, 0, 1, 1, 0, 0, 1, 1,
    ])
    results = utils.chain_labels(pre_labels, main_labels)
    np.testing.assert_equal(expected, results)

  def test_bad_shape(self):
    pre_labels = np.array([
        0, 0, 1, 1, 2, 3, 1, 1, 5, 4,
    ])
    main_labels = np.array([
        0, 0, 1, 1, 1,
    ])
    with self.assertRaises(ValueError):
      utils.chain_labels(pre_labels, main_labels)


if __name__ == "__main__":
  unittest.main()
