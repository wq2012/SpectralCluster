import unittest
import numpy as np
from spectralcluster import fallback_clusterer
from spectralcluster import utils

FallbackOptions = fallback_clusterer.FallbackOptions
FallbackClusterer = fallback_clusterer.FallbackClusterer
SingleClusterCondition = fallback_clusterer.SingleClusterCondition
FallbackClustererType = fallback_clusterer.FallbackClustererType


class TestFallbackClusterer(unittest.TestCase):

  def setUp(self):
    super().setUp()
    pass

  def test_6by2_matrix_naive(self):
    matrix = np.array([
        [1.0, 0.0],
        [1.1, 0.1],
        [0.0, 1.0],
        [0.1, 1.0],
        [0.9, -0.1],
        [0.0, 1.2],
    ])
    options = FallbackOptions(
        fallback_clusterer_type=FallbackClustererType.Naive,
        naive_threshold=0.5,
    )
    clusterer = FallbackClusterer(options)
    labels = clusterer.predict(matrix)
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 0, 1, 1, 0, 1])
    np.testing.assert_equal(expected, labels)

  def test_6by2_matrix_agglomerative(self):
    matrix = np.array([
        [1.0, 0.0],
        [1.1, 0.1],
        [0.0, 1.0],
        [0.1, 1.0],
        [0.9, -0.1],
        [0.0, 1.2],
    ])
    options = FallbackOptions(
        fallback_clusterer_type=FallbackClustererType.Agglomerative,
        agglomerative_threshold=0.5,
    )
    clusterer = FallbackClusterer(options)
    labels = clusterer.predict(matrix)
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 0, 1, 1, 0, 1])
    np.testing.assert_equal(expected, labels)

  def test_invalid_fallback_clusterer_type(self):
    options = FallbackOptions(
        fallback_clusterer_type=None)  # pytype: disable=wrong-arg-types
    with self.assertRaises(ValueError):
      FallbackClusterer(options)


class TestCheckSingleCluster(unittest.TestCase):

  def test_affinity_gmm_bic1(self):
    affinity = np.array([[1, 0.999, 1.001], [0.999, 1, 1], [1.001, 1, 1]])
    fallback_options = fallback_clusterer.FallbackOptions(
        single_cluster_condition=SingleClusterCondition.AffinityGmmBic)
    self.assertTrue(
        fallback_clusterer.check_single_cluster(
            fallback_options, None, affinity))

  def test_affinity_gmm_bic2(self):
    affinity = np.array([[1, 2, 2], [2, 1, 1], [2, 1, 1]])
    fallback_options = fallback_clusterer.FallbackOptions(
        single_cluster_condition=SingleClusterCondition.AffinityGmmBic)
    self.assertFalse(
        fallback_clusterer.check_single_cluster(
            fallback_options, None, affinity))

  def test_affinity_gmm_bic_invalid_offset(self):
    affinity = np.array([[1, 2, 2], [2, 1, 1], [2, 1, 1]])
    fallback_options = fallback_clusterer.FallbackOptions(
        single_cluster_condition=SingleClusterCondition.AffinityGmmBic,
        single_cluster_affinity_diagonal_offset=2)
    with self.assertRaises(ValueError):
      fallback_clusterer.check_single_cluster(
          fallback_options, None, affinity)

  def test_invalid_single_cluster_condition(self):
    affinity = np.array([[1, 2, 2], [2, 1, 1], [2, 1, 1]])
    fallback_options = fallback_clusterer.FallbackOptions(
        single_cluster_condition=None)  # pytype: disable=wrong-arg-types
    with self.assertRaises(TypeError):
      fallback_clusterer.check_single_cluster(
          fallback_options, None, affinity)

  def test_subsampled_and_sparse_single_cluster_check(self):
    from scipy import sparse
    from spectralcluster import affinity as aff_mod
    rng = np.random.default_rng(5)
    x1 = np.array([1.0, 0.0, 0.0, 0.0]) + 0.02 * rng.normal(size=(300, 4))
    x2 = np.vstack([
        np.array([1.0, 0.0, 0.0, 0.0]) + 0.02 * rng.normal(size=(150, 4)),
        np.array([0.0, 1.0, 0.0, 0.0]) + 0.02 * rng.normal(size=(150, 4)),
    ])
    w1 = aff_mod.compute_vmf_affinity(x1, sparse_output=True)
    w2 = aff_mod.compute_vmf_affinity(x2, sparse_output=True)
    self.assertTrue(sparse.issparse(w1))

    opts_fb = FallbackOptions(
        single_cluster_condition=SingleClusterCondition.FallbackClusterer,
        fallback_clusterer_type=FallbackClustererType.Agglomerative,
        agglomerative_threshold=0.5,
        single_cluster_max_samples=100)
    self.assertTrue(
        fallback_clusterer.check_single_cluster(opts_fb, x1, w1))
    self.assertFalse(
        fallback_clusterer.check_single_cluster(opts_fb, x2, w2))

    opts_bic = FallbackOptions(
        single_cluster_condition=SingleClusterCondition.AffinityGmmBic,
        single_cluster_max_samples=80)
    self.assertFalse(
        fallback_clusterer.check_single_cluster(opts_bic, x2, w2))


if __name__ == "__main__":
  unittest.main()
