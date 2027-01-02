import unittest
import numpy as np
from spectralcluster import custom_distance_kmeans
from spectralcluster import utils


class TestCustomDistanceKmeans(unittest.TestCase):
  """Tests for the run_kmeans function with the CustomKMeans class."""

  def setUp(self):
    super().setUp()
    np.random.seed(0)

  def test_6by2_matrix_cosine_dist(self):
    matrix = np.array([
        [1.0, 0.0],
        [1.1, 0.1],
        [0.0, 1.0],
        [0.1, 1.0],
        [0.9, -0.1],
        [0.0, 1.2],
    ])

    labels = custom_distance_kmeans.run_kmeans(
        matrix, n_clusters=2, max_iter=300, custom_dist="cosine")
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 0, 1, 1, 0, 1])
    np.testing.assert_equal(expected, labels)

  def test_6by2_matrix_euclidean_dist(self):
    matrix = np.array([
        [1.0, 0.0],
        [1.1, 0.1],
        [0.0, 1.0],
        [0.1, 1.0],
        [0.9, -0.1],
        [0.0, 1.2],
    ])

    labels = custom_distance_kmeans.run_kmeans(
        matrix, n_clusters=2, max_iter=300, custom_dist="euclidean")
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 0, 1, 1, 0, 1])
    np.testing.assert_equal(expected, labels)

  def test_1000by6_matrix_cosine_dist(self):
    matrix = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 400 +
                      [[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]] * 300 +
                      [[0.0, 0.0, 2.0, 0.0, 0.0, 0.0]] * 200 +
                      [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]] * 100)
    noisy = np.random.rand(1000, 6) * 2 - 1
    matrix = matrix + noisy * 0.1

    labels = custom_distance_kmeans.run_kmeans(
        matrix, n_clusters=4, max_iter=300, custom_dist="cosine")
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0] * 400 + [1] * 300 + [2] * 200 + [3] * 100)
    np.testing.assert_equal(expected, labels)

  def test_1000by6_matrix_euclidean_dist(self):
    matrix = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 400 +
                      [[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]] * 300 +
                      [[0.0, 0.0, 2.0, 0.0, 0.0, 0.0]] * 200 +
                      [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]] * 100)
    noisy = np.random.rand(1000, 6) * 2 - 1
    matrix = matrix + noisy * 0.1

    labels = custom_distance_kmeans.run_kmeans(
        matrix, n_clusters=4, max_iter=300, custom_dist="euclidean")
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0] * 400 + [1] * 300 + [2] * 200 + [3] * 100)
    np.testing.assert_equal(expected, labels)

  def test_6by2_matrix_default_kmeans(self):
    matrix = np.array([
        [1.0, 0.0],
        [1.1, 0.1],
        [0.0, 1.0],
        [0.1, 1.0],
        [0.9, -0.1],
        [0.0, 1.2],
    ])
    labels = custom_distance_kmeans.run_kmeans(
        matrix, n_clusters=2, max_iter=300, custom_dist="")
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 0, 1, 1, 0, 1])
    np.testing.assert_equal(expected, labels)

  def test_singleton_first_sample_updates_centroid(self):
    matrix = np.array([[0.0], [10.0], [11.0]])
    clusterer = custom_distance_kmeans.CustomKMeans(
        n_clusters=2, centroids=np.array([[2.0], [10.0]]),
        custom_dist="euclidean", max_iter=30)

    labels = clusterer.predict(matrix)

    np.testing.assert_equal(labels, [0, 1, 1])
    np.testing.assert_equal(clusterer.centroids, [[0.0], [10.5]])

  def test_fixed_centroids_are_sample_order_invariant(self):
    matrix = np.array([[0.0], [4.5], [11.5]])
    initial = np.array([[2.0], [5.0]])
    results = []
    for order in (np.arange(3), np.array([1, 0, 2])):
      clusterer = custom_distance_kmeans.CustomKMeans(
          n_clusters=2, centroids=initial.copy(),
          custom_dist="euclidean", max_iter=30)
      labels = clusterer.predict(matrix[order])
      restored = np.empty(3, dtype=int)
      restored[order] = labels
      results.append(restored)

    np.testing.assert_equal(results[0], [0, 1, 1])
    np.testing.assert_equal(results[1], results[0])

  def test_non_euclidean_singleton_preserves_empty_centroid(self):
    matrix = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 2.0]])
    initial = np.array([[1.0, 1.0], [0.0, 1.0], [-1.0, -1.0]])
    clusterer = custom_distance_kmeans.CustomKMeans(
        n_clusters=3, centroids=initial.copy(),
        custom_dist="cosine", max_iter=30)

    labels = clusterer.predict(matrix)

    np.testing.assert_equal(labels, [0, 1, 1])
    np.testing.assert_equal(clusterer.centroids,
                            [[1.0, 0.0], [0.0, 1.5], [-1.0, -1.0]])

  def test_custom_kmeans_init_centroids_and_errors(self):
    np.random.seed(0)
    matrix = np.array([
        [1.0, 0.0],
        [1.1, 0.1],
        [0.0, 1.0],
        [0.1, 1.0],
        [0.9, -0.1],
        [0.0, 1.2],
    ])
    clusterer = custom_distance_kmeans.CustomKMeans(n_clusters=2, max_iter=50)
    labels = clusterer.predict(matrix)
    self.assertEqual((6,), labels.shape)

    with self.assertRaises(ValueError):
      custom_distance_kmeans.CustomKMeans(
          n_clusters=2, max_iter=0).predict(matrix)

    with self.assertRaises(ValueError):
      custom_distance_kmeans.CustomKMeans(
          n_clusters=10, max_iter=10).predict(matrix)

    with self.assertRaises(ValueError):
      custom_distance_kmeans.CustomKMeans(
          n_clusters=2, centroids=np.zeros((3, 2))).predict(matrix)

    with self.assertRaises(ValueError):
      custom_distance_kmeans.CustomKMeans(
          n_clusters=2, centroids=np.zeros((2, 3))).predict(matrix)

  def test_edge_cases_single_cluster_empty_and_zero_vector(self):
    empty = np.zeros((0, 3))
    np.testing.assert_equal(
        np.array([], dtype=int),
        custom_distance_kmeans.run_kmeans(
            empty, n_clusters=2, custom_dist="cosine", max_iter=10))

    matrix = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    np.testing.assert_equal(
        np.zeros(3, dtype=int),
        custom_distance_kmeans.run_kmeans(
            matrix, n_clusters=1, custom_dist="cosine", max_iter=10))

    # Zero vector row should not cause NaN failure under cosine distance.
    labels = custom_distance_kmeans.run_kmeans(
        matrix, n_clusters=2, custom_dist="cosine", max_iter=10)
    self.assertEqual((3,), labels.shape)

    with self.assertRaises(ValueError):
      custom_distance_kmeans.CustomKMeans(n_clusters=0).predict(matrix)


if __name__ == "__main__":
  unittest.main()
