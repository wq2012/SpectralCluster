import unittest
import numpy as np
from scipy import sparse
from spectralcluster import autotune
from spectralcluster import configs
from spectralcluster import constraint
from spectralcluster import fallback_clusterer
from spectralcluster import laplacian
from spectralcluster import refinement
from spectralcluster import spectral_clusterer
from spectralcluster import utils

AutoTuneProxy = autotune.AutoTuneProxy
RefinementName = refinement.RefinementName
ThresholdType = refinement.ThresholdType
SymmetrizeType = refinement.SymmetrizeType
LaplacianType = laplacian.LaplacianType
ConstraintName = constraint.ConstraintName
IntegrationType = constraint.IntegrationType
EigenGapType = utils.EigenGapType
FallbackOptions = fallback_clusterer.FallbackOptions
SingleClusterCondition = fallback_clusterer.SingleClusterCondition
FallbackClustererType = fallback_clusterer.FallbackClustererType
ICASSP2018_REFINEMENT_SEQUENCE = configs.ICASSP2018_REFINEMENT_SEQUENCE


class TestSpectralClusterer(unittest.TestCase):
  """Tests for the SpectralClusterer class."""

  def setUp(self):
    super().setUp()
    np.random.seed(0)

  def test_6by2_matrix(self):
    matrix = np.array([
        [1.0, 0.0],
        [1.1, 0.1],
        [0.0, 1.0],
        [0.1, 1.0],
        [0.9, -0.1],
        [0.0, 1.2],
    ])
    refinement_options = refinement.RefinementOptions(
        gaussian_blur_sigma=0,
        p_percentile=0.95,
        refinement_sequence=ICASSP2018_REFINEMENT_SEQUENCE)
    clusterer = spectral_clusterer.SpectralClusterer(
        refinement_options=refinement_options)
    labels = clusterer.predict(matrix)
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 0, 1, 1, 0, 1])
    np.testing.assert_equal(expected, labels)

  def test_1000by6_matrix(self):
    matrix = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 400 +
                      [[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]] * 300 +
                      [[0.0, 0.0, 2.0, 0.0, 0.0, 0.0]] * 200 +
                      [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]] * 100)
    noisy = np.random.rand(1000, 6) * 2 - 1
    matrix = matrix + noisy * 0.1
    refinement_options = refinement.RefinementOptions(
        gaussian_blur_sigma=0,
        p_percentile=0.2,
        refinement_sequence=ICASSP2018_REFINEMENT_SEQUENCE)
    clusterer = spectral_clusterer.SpectralClusterer(
        refinement_options=refinement_options, stop_eigenvalue=0.01)
    labels = clusterer.predict(matrix)
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0] * 400 + [1] * 300 + [2] * 200 + [3] * 100)
    np.testing.assert_equal(expected, labels)

  def test_1000by6_matrix_reduce_dimension(self):
    matrix = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 400 +
                      [[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]] * 300 +
                      [[0.0, 0.0, 2.0, 0.0, 0.0, 0.0]] * 200 +
                      [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]] * 100)
    noisy = np.random.rand(1000, 6) * 2 - 1
    matrix = matrix + noisy * 0.1
    refinement_options = refinement.RefinementOptions(
        gaussian_blur_sigma=0,
        p_percentile=0.2,
        refinement_sequence=ICASSP2018_REFINEMENT_SEQUENCE)
    clusterer = spectral_clusterer.SpectralClusterer(
        refinement_options=refinement_options,
        stop_eigenvalue=0.01,
        max_spectral_size=100)
    labels = clusterer.predict(matrix)
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0] * 400 + [1] * 300 + [2] * 200 + [3] * 100)
    np.testing.assert_equal(expected, labels)

  def test_6by2_matrix_eigengap_normalizeddiff(self):
    matrix = np.array([
        [1.0, 0.0],
        [1.1, 0.1],
        [0.0, 1.0],
        [0.1, 1.0],
        [0.9, -0.1],
        [0.0, 1.2],
    ])
    refinement_options = refinement.RefinementOptions(
        gaussian_blur_sigma=0,
        p_percentile=0.95,
        refinement_sequence=ICASSP2018_REFINEMENT_SEQUENCE)
    clusterer = spectral_clusterer.SpectralClusterer(
        refinement_options=refinement_options,
        eigengap_type=EigenGapType.NormalizedDiff)
    labels = clusterer.predict(matrix)
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 0, 1, 1, 0, 1])
    np.testing.assert_equal(expected, labels)

  def test_6by2_matrix_normalized_laplacian(self):
    matrix = np.array([
        [1.0, 0.0],
        [1.1, 0.1],
        [0.0, 1.0],
        [0.1, 1.0],
        [0.9, -0.1],
        [0.0, 1.2],
    ])

    refinement_sequence = []
    refinement_options = refinement.RefinementOptions(
        p_percentile=0.95, refinement_sequence=refinement_sequence)
    clusterer = spectral_clusterer.SpectralClusterer(
        max_clusters=2,
        refinement_options=refinement_options,
        laplacian_type=LaplacianType.GraphCut,
        row_wise_renorm=True)
    labels = clusterer.predict(matrix)
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 0, 1, 1, 0, 1])
    np.testing.assert_equal(expected, labels)

  def test_1000by6_matrix_normalized_laplacian(self):
    matrix = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 400 +
                      [[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]] * 300 +
                      [[0.0, 0.0, 2.0, 0.0, 0.0, 0.0]] * 200 +
                      [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]] * 100)
    noisy = np.random.rand(1000, 6) * 2 - 1
    matrix = matrix + noisy * 0.1

    refinement_sequence = []
    refinement_options = refinement.RefinementOptions(
        p_percentile=0.95, refinement_sequence=refinement_sequence)
    clusterer = spectral_clusterer.SpectralClusterer(
        max_clusters=4,
        refinement_options=refinement_options,
        laplacian_type=LaplacianType.GraphCut,
        row_wise_renorm=True)
    labels = clusterer.predict(matrix)
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0] * 400 + [1] * 300 + [2] * 200 + [3] * 100)
    np.testing.assert_equal(expected, labels)

  def test_6by2_matrix_auto_tune(self):
    matrix = np.array([
        [1.0, 0.0],
        [1.1, 0.1],
        [0.0, 1.0],
        [0.1, 1.0],
        [0.9, -0.1],
        [0.0, 1.2],
    ])

    refinement_sequence = [RefinementName.RowWiseThreshold]
    refinement_options = refinement.RefinementOptions(
        thresholding_type=ThresholdType.Percentile,
        refinement_sequence=refinement_sequence)
    auto_tune = autotune.AutoTune(
        p_percentile_min=0.60,
        p_percentile_max=0.95,
        init_search_step=0.05,
        search_level=1)
    clusterer = spectral_clusterer.SpectralClusterer(
        max_clusters=2,
        refinement_options=refinement_options,
        autotune=auto_tune,
        laplacian_type=LaplacianType.GraphCut,
        row_wise_renorm=True)
    labels = clusterer.predict(matrix)
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 0, 1, 1, 0, 1])
    np.testing.assert_equal(expected, labels)

  def test_2by2_matrix_auto_tune(self):
    matrix = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
    ])
    refinement_sequence = [RefinementName.RowWiseThreshold]
    refinement_options = refinement.RefinementOptions(
        thresholding_type=ThresholdType.Percentile,
        refinement_sequence=refinement_sequence)
    auto_tune = autotune.AutoTune(
        p_percentile_min=0.60,
        p_percentile_max=0.95,
        init_search_step=0.05,
        search_level=1,
        proxy=AutoTuneProxy.PercentileOverNME)
    fallback_options = fallback_clusterer.FallbackOptions(
        spectral_min_embeddings=3)
    clusterer = spectral_clusterer.SpectralClusterer(
        max_clusters=2,
        refinement_options=refinement_options,
        autotune=auto_tune,
        fallback_options=fallback_options,
        laplacian_type=LaplacianType.GraphCut,
        row_wise_renorm=True)
    labels = clusterer.predict(matrix)
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 1])
    np.testing.assert_equal(expected, labels)

  def test_1000by6_matrix_auto_tune(self):
    matrix = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 400 +
                      [[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]] * 300 +
                      [[0.0, 0.0, 2.0, 0.0, 0.0, 0.0]] * 200 +
                      [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]] * 100)
    noisy = np.random.rand(1000, 6) * 2 - 1
    matrix = matrix + noisy * 0.1

    refinement_sequence = [RefinementName.RowWiseThreshold]
    refinement_options = refinement.RefinementOptions(
        thresholding_type=ThresholdType.Percentile,
        refinement_sequence=refinement_sequence)
    auto_tune = autotune.AutoTune(
        p_percentile_min=0.9,
        p_percentile_max=0.95,
        init_search_step=0.03,
        search_level=1)
    clusterer = spectral_clusterer.SpectralClusterer(
        max_clusters=4,
        refinement_options=refinement_options,
        autotune=auto_tune,
        laplacian_type=LaplacianType.GraphCut,
        row_wise_renorm=True)
    labels = clusterer.predict(matrix)
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0] * 400 + [1] * 300 + [2] * 200 + [3] * 100)
    np.testing.assert_equal(expected, labels)

  def test_6by2_matrix_affinity_integration(self):
    matrix = np.array([
        [1.0, 0.0],
        [1.1, 0.1],
        [0.0, 1.0],
        [0.1, 1.0],
        [0.9, -0.1],
        [0.0, 1.2],
    ])

    constraint_matrix = np.array([
        [1, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 1, 1, 1, 1],
        [0, 0, 1, 1, 1, 1],
        [0, 0, 1, 1, 1, 1],
        [0, 0, 1, 1, 1, 1],
    ])

    refinement_sequence = [
        RefinementName.RowWiseThreshold, RefinementName.Symmetrize
    ]
    refinement_options = refinement.RefinementOptions(
        p_percentile=0.95,
        thresholding_type=ThresholdType.Percentile,
        thresholding_with_binarization=True,
        thresholding_preserve_diagonal=True,
        symmetrize_type=SymmetrizeType.Average,
        refinement_sequence=refinement_sequence)
    constraint_options = constraint.ConstraintOptions(
        constraint_name=ConstraintName.AffinityIntegration,
        apply_before_refinement=False,
        integration_type=IntegrationType.Max)
    clusterer = spectral_clusterer.SpectralClusterer(
        max_clusters=2,
        refinement_options=refinement_options,
        constraint_options=constraint_options,
        laplacian_type=LaplacianType.GraphCut,
        row_wise_renorm=True)
    labels = clusterer.predict(matrix, constraint_matrix)
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 0, 1, 1, 1, 1])
    np.testing.assert_equal(expected, labels)

  def test_6by2_matrix_constraint_propagation(self):
    matrix = np.array([
        [1.0, 0.0],
        [1.1, 0.1],
        [0.0, 1.0],
        [0.1, 1.0],
        [0.9, -0.1],
        [0.0, 1.2],
    ])

    constraint_matrix = np.array([
        [1, 1, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 1, -1],
        [0, 0, 0, 0, -1, 1],
    ])
    refinement_sequence = [
        RefinementName.RowWiseThreshold, RefinementName.Symmetrize
    ]
    refinement_options = refinement.RefinementOptions(
        p_percentile=0.95,
        thresholding_type=ThresholdType.Percentile,
        thresholding_with_binarization=True,
        thresholding_preserve_diagonal=True,
        symmetrize_type=SymmetrizeType.Average,
        refinement_sequence=refinement_sequence)
    constraint_options = constraint.ConstraintOptions(
        constraint_name=ConstraintName.ConstraintPropagation,
        apply_before_refinement=True,
        constraint_propagation_alpha=0.6)
    clusterer = spectral_clusterer.SpectralClusterer(
        max_clusters=2,
        refinement_options=refinement_options,
        constraint_options=constraint_options,
        laplacian_type=LaplacianType.GraphCut,
        row_wise_renorm=True)
    labels = clusterer.predict(matrix, constraint_matrix)
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 0, 1, 1, 0, 1])
    np.testing.assert_equal(expected, labels)

  def test_6by2_matrix_single_cluster(self):
    matrix = np.array([
        [1.0, 0.0],
        [1.1, 0.1],
        [1.0, 0.0],
        [1.1, 0.0],
        [0.9, -0.1],
        [1.0, 0.2],
    ])
    refinement_options = refinement.RefinementOptions(
        gaussian_blur_sigma=0,
        p_percentile=0.95,
        refinement_sequence=ICASSP2018_REFINEMENT_SEQUENCE)
    clusterer = spectral_clusterer.SpectralClusterer(
        min_clusters=1,
        refinement_options=refinement_options)
    labels = clusterer.predict(matrix)
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 0, 0, 0, 0, 0])
    np.testing.assert_equal(expected, labels)

  def test_6by2_matrix_single_cluster_all_affinity(self):
    matrix = np.array([
        [1.0, 0.0],
        [1.1, 0.1],
        [1.0, 0.0],
        [1.1, 0.0],
        [0.9, -0.1],
        [1.0, 0.5],
    ])
    # High threshold.
    fallback_options = FallbackOptions(
        single_cluster_condition=SingleClusterCondition.AllAffinity,
        single_cluster_affinity_threshold=0.93)
    clusterer = spectral_clusterer.SpectralClusterer(
        min_clusters=1,
        laplacian_type=LaplacianType.GraphCut,
        refinement_options=None,
        fallback_options=fallback_options)
    labels = clusterer.predict(matrix)
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 0, 0, 0, 0, 1])
    np.testing.assert_equal(expected, labels)

    # Low threshold.
    fallback_options = FallbackOptions(
        single_cluster_condition=SingleClusterCondition.AllAffinity,
        single_cluster_affinity_threshold=0.91)
    clusterer = spectral_clusterer.SpectralClusterer(
        min_clusters=1,
        laplacian_type=LaplacianType.GraphCut,
        refinement_options=None,
        fallback_options=fallback_options)
    labels = clusterer.predict(matrix)
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 0, 0, 0, 0, 0])
    np.testing.assert_equal(expected, labels)

  def test_6by2_matrix_single_cluster_neighbor_affinity(self):
    matrix = np.array([
        [1.0, 0.0],
        [1.1, 0.1],
        [1.0, 0.0],
        [1.0, 0.5],
        [1.1, 0.0],
        [0.9, -0.1],
    ])
    # High threshold.
    fallback_options = FallbackOptions(
        single_cluster_condition=SingleClusterCondition.NeighborAffinity,
        single_cluster_affinity_threshold=0.96)
    clusterer = spectral_clusterer.SpectralClusterer(
        min_clusters=1,
        laplacian_type=LaplacianType.GraphCut,
        refinement_options=None,
        fallback_options=fallback_options)
    labels = clusterer.predict(matrix)
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 0, 0, 1, 0, 0])
    np.testing.assert_equal(expected, labels)

    # Low threshold.
    fallback_options = FallbackOptions(
        single_cluster_condition=SingleClusterCondition.NeighborAffinity,
        single_cluster_affinity_threshold=0.94)
    clusterer = spectral_clusterer.SpectralClusterer(
        min_clusters=1,
        laplacian_type=LaplacianType.GraphCut,
        refinement_options=None,
        fallback_options=fallback_options)
    labels = clusterer.predict(matrix)
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 0, 0, 0, 0, 0])
    np.testing.assert_equal(expected, labels)

  def test_6by2_matrix_single_cluster_affinity_std(self):
    matrix = np.array([
        [1.0, 0.0],
        [1.1, 0.1],
        [1.0, 0.0],
        [1.0, 0.5],
        [1.1, 0.0],
        [0.9, -0.1],
    ])
    # Low threshold.
    fallback_options = FallbackOptions(
        single_cluster_condition=SingleClusterCondition.AffinityStd,
        single_cluster_affinity_threshold=0.02)
    clusterer = spectral_clusterer.SpectralClusterer(
        min_clusters=1,
        laplacian_type=LaplacianType.GraphCut,
        refinement_options=None,
        fallback_options=fallback_options)
    labels = clusterer.predict(matrix)
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 0, 0, 1, 0, 0])
    np.testing.assert_equal(expected, labels)

    # High threshold.
    fallback_options = FallbackOptions(
        single_cluster_condition=SingleClusterCondition.AffinityStd,
        single_cluster_affinity_threshold=0.03)
    clusterer = spectral_clusterer.SpectralClusterer(
        min_clusters=1,
        laplacian_type=LaplacianType.GraphCut,
        refinement_options=None,
        fallback_options=fallback_options)
    labels = clusterer.predict(matrix)
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 0, 0, 0, 0, 0])
    np.testing.assert_equal(expected, labels)

  def test_6by2_matrix_single_cluster_fallback_naive(self):
    matrix = np.array([
        [1.0, 0.0],
        [1.1, 0.1],
        [1.0, 0.0],
        [1.0, 0.5],
        [1.1, 0.0],
        [0.9, -0.1],
    ])
    # High threshold.
    fallback_options = FallbackOptions(
        single_cluster_condition=SingleClusterCondition.FallbackClusterer,
        fallback_clusterer_type=FallbackClustererType.Naive,
        naive_threshold=0.95)
    clusterer = spectral_clusterer.SpectralClusterer(
        min_clusters=1,
        laplacian_type=LaplacianType.GraphCut,
        refinement_options=None,
        fallback_options=fallback_options)
    labels = clusterer.predict(matrix)
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 0, 0, 1, 0, 0])
    np.testing.assert_equal(expected, labels)

    # Low threshold.
    fallback_options = FallbackOptions(
        single_cluster_condition=SingleClusterCondition.FallbackClusterer,
        fallback_clusterer_type=FallbackClustererType.Naive,
        naive_threshold=0.9)
    clusterer = spectral_clusterer.SpectralClusterer(
        min_clusters=1,
        laplacian_type=LaplacianType.GraphCut,
        refinement_options=None,
        fallback_options=fallback_options)
    labels = clusterer.predict(matrix)
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 0, 0, 0, 0, 0])
    np.testing.assert_equal(expected, labels)

  def test_fit_predict_and_predict_with_affinity(self):
    matrix = np.array([
        [1.0, 0.0],
        [1.1, 0.1],
        [0.0, 1.0],
        [0.1, 1.0],
        [0.9, -0.1],
        [0.0, 1.2],
    ])
    refinement_options = refinement.RefinementOptions(
        gaussian_blur_sigma=0,
        p_percentile=0.95,
        refinement_sequence=ICASSP2018_REFINEMENT_SEQUENCE)
    clusterer = spectral_clusterer.SpectralClusterer(
        refinement_options=refinement_options, random_state=42)
    labels_fit = utils.enforce_ordered_labels(clusterer.fit_predict(matrix))
    affinity = utils.compute_affinity_matrix(matrix)
    labels_aff = utils.enforce_ordered_labels(
        clusterer.predict_with_affinity(affinity))
    expected = np.array([0, 0, 1, 1, 0, 1])
    np.testing.assert_equal(expected, labels_fit)
    np.testing.assert_equal(expected, labels_aff)

    with self.assertRaises(TypeError):
      clusterer.predict_with_affinity(
          [[1.0, 0.0], [0.0, 1.0]])  # pytype: disable=wrong-arg-types
    with self.assertRaises(ValueError):
      clusterer.predict_with_affinity(np.zeros((2, 3)))

    fallback_options = FallbackOptions(
        single_cluster_condition=SingleClusterCondition.FallbackClusterer)
    single_clusterer = spectral_clusterer.SpectralClusterer(
        min_clusters=1, fallback_options=fallback_options)
    with self.assertRaises(ValueError):
      single_clusterer.predict_with_affinity(affinity)

  def test_percentile_over_nme_and_validation_errors(self):
    matrix = np.array([
        [1.0, 0.0],
        [1.1, 0.1],
        [0.0, 1.0],
        [0.1, 1.0],
        [0.9, -0.1],
        [0.0, 1.2],
    ])
    refinement_options = refinement.RefinementOptions(
        thresholding_type=ThresholdType.Percentile,
        refinement_sequence=[RefinementName.RowWiseThreshold])
    auto_tune = autotune.AutoTune(
        p_percentile_min=0.60,
        p_percentile_max=0.95,
        init_search_step=0.05,
        search_level=1,
        proxy=AutoTuneProxy.PercentileOverNME)
    clusterer = spectral_clusterer.SpectralClusterer(
        max_clusters=2,
        refinement_options=refinement_options,
        autotune=auto_tune,
        laplacian_type=LaplacianType.GraphCut,
        row_wise_renorm=True)
    labels = utils.enforce_ordered_labels(clusterer.predict(matrix))
    np.testing.assert_equal(np.array([0, 0, 1, 1, 0, 1]), labels)

    with self.assertRaises(TypeError):
      clusterer.predict([[1.0, 0.0]])  # pytype: disable=wrong-arg-types
    with self.assertRaises(ValueError):
      clusterer.predict(np.array([1.0, 0.0]))

    bad_size_clusterer = spectral_clusterer.SpectralClusterer(
        max_clusters=4, max_spectral_size=3)
    with self.assertRaises(ValueError):
      bad_size_clusterer.predict(matrix)
    with self.assertRaises(RuntimeError):
      with self.assertWarns(UserWarning):
        bad_size_clusterer.predict(matrix, constraint_matrix=np.eye(6))

    no_thresh_clusterer = spectral_clusterer.SpectralClusterer(
        autotune=auto_tune,
        refinement_options=refinement.RefinementOptions(refinement_sequence=[]))
    with self.assertRaises(ValueError):
      no_thresh_clusterer.predict(matrix)

    custom_clusterer = spectral_clusterer.SpectralClusterer(
        max_clusters=2,
        post_eigen_cluster_function=lambda **kwargs: np.zeros(
            kwargs["spectral_embeddings"].shape[0], dtype=int))
    np.testing.assert_equal(np.zeros(6, dtype=int),
                            custom_clusterer.predict(matrix))

  def test_affinity_integration_cannot_link_and_smooth(self):
    # Sample 4 ([0.8, 0.6]) is closer to cluster 0 ({0, 1}) than cluster 1
    # ({2, 3, 5}), so unconstrained clustering gives [0, 0, 1, 1, 0, 1].
    matrix = np.array([
        [1.0, 0.0],
        [1.0, 0.1],
        [0.0, 1.0],
        [0.1, 1.0],
        [0.8, 0.6],
        [0.0, 1.1],
    ])
    refinement_options = refinement.RefinementOptions(
        p_percentile=0.6,
        thresholding_type=ThresholdType.Percentile,
        thresholding_with_binarization=True,
        thresholding_preserve_diagonal=True,
        symmetrize_type=SymmetrizeType.Average,
        refinement_sequence=[
            RefinementName.RowWiseThreshold, RefinementName.Symmetrize
        ])
    unconstrained_clusterer = spectral_clusterer.SpectralClusterer(
        min_clusters=2,
        max_clusters=2,
        refinement_options=refinement_options,
        laplacian_type=LaplacianType.GraphCut,
        row_wise_renorm=True)
    unconstrained_labels = utils.enforce_ordered_labels(
        unconstrained_clusterer.predict(matrix))
    np.testing.assert_equal(
        np.array([0, 0, 1, 1, 0, 1]), unconstrained_labels)

    # Cannot-Link between sample 4 and {0, 1} pushes sample 4 into cluster 1.
    cl_matrix = np.zeros((6, 6))
    cl_matrix[0, 4] = -1.0
    cl_matrix[4, 0] = -1.0
    cl_matrix[1, 4] = -1.0
    cl_matrix[4, 1] = -1.0
    for integration_type in [IntegrationType.Max, IntegrationType.Smooth]:
      constraint_options = constraint.ConstraintOptions(
          constraint_name=ConstraintName.AffinityIntegration,
          apply_before_refinement=False,
          integration_type=integration_type)
      clusterer = spectral_clusterer.SpectralClusterer(
          min_clusters=2,
          max_clusters=2,
          refinement_options=refinement_options,
          constraint_options=constraint_options,
          laplacian_type=LaplacianType.GraphCut,
          row_wise_renorm=True)
      labels = utils.enforce_ordered_labels(
          clusterer.predict(matrix, cl_matrix))
      np.testing.assert_equal(np.array([0, 0, 1, 1, 1, 1]), labels)

  def test_normalized_constraint_propagation_must_link(self):
    # Unconstrained clustering assigns sample 4 ([0.9, -0.1]) to cluster 0:
    # [0, 0, 1, 1, 0, 1]. A single Must-Link constraint ML(4, 5) pulls
    # sample 4 into cluster 1: [0, 0, 1, 1, 1, 1].
    matrix = np.array([
        [1.0, 0.0],
        [1.1, 0.1],
        [0.0, 1.0],
        [0.1, 1.0],
        [0.9, -0.1],
        [0.0, 1.2],
    ])
    ml_matrix = np.zeros((6, 6))
    ml_matrix[4, 5] = 1.0
    ml_matrix[5, 4] = 1.0
    refinement_options = refinement.RefinementOptions(
        p_percentile=0.95,
        thresholding_type=ThresholdType.Percentile,
        thresholding_with_binarization=True,
        thresholding_preserve_diagonal=True,
        symmetrize_type=SymmetrizeType.Average,
        refinement_sequence=[
            RefinementName.RowWiseThreshold, RefinementName.Symmetrize
        ])
    constraint_options = constraint.ConstraintOptions(
        constraint_name=ConstraintName.NormalizedConstraintPropagation,
        apply_before_refinement=True,
        constraint_propagation_alpha=0.6)
    clusterer = spectral_clusterer.SpectralClusterer(
        min_clusters=2,
        max_clusters=2,
        refinement_options=refinement_options,
        constraint_options=constraint_options,
        laplacian_type=LaplacianType.GraphCut,
        row_wise_renorm=True)
    labels = utils.enforce_ordered_labels(
        clusterer.predict(matrix, ml_matrix))
    np.testing.assert_equal(np.array([0, 0, 1, 1, 1, 1]), labels)

  def test_normalized_constraint_propagation_cannot_link(self):
    # A single Cannot-Link CL(0, 4) propagates to neighbor (1, 4) and pushes
    # boundary sample 4 ([0.8, 0.6]) out of cluster 0 into cluster 1.
    matrix = np.array([
        [1.0, 0.0],
        [1.0, 0.1],
        [0.0, 1.0],
        [0.1, 1.0],
        [0.8, 0.6],
        [0.0, 1.1],
    ])
    cl_matrix = np.zeros((6, 6))
    cl_matrix[0, 4] = -1.0
    cl_matrix[4, 0] = -1.0
    refinement_options = refinement.RefinementOptions(
        p_percentile=0.6,
        thresholding_type=ThresholdType.Percentile,
        thresholding_with_binarization=True,
        thresholding_preserve_diagonal=True,
        symmetrize_type=SymmetrizeType.Average,
        refinement_sequence=[
            RefinementName.RowWiseThreshold, RefinementName.Symmetrize
        ])
    constraint_options = constraint.ConstraintOptions(
        constraint_name=ConstraintName.NormalizedConstraintPropagation,
        apply_before_refinement=True,
        constraint_propagation_alpha=0.6)
    clusterer = spectral_clusterer.SpectralClusterer(
        min_clusters=2,
        max_clusters=2,
        refinement_options=refinement_options,
        constraint_options=constraint_options,
        laplacian_type=LaplacianType.GraphCut,
        row_wise_renorm=True)
    labels = utils.enforce_ordered_labels(
        clusterer.predict(matrix, cl_matrix))
    np.testing.assert_equal(np.array([0, 0, 1, 1, 1, 1]), labels)

  def test_speaker_turn_constraint_matrix_clustering(self):
    # 6 sequential turns: turns 0, 1 are Speaker 0; turn 2 ([0.8, 0.6]) is
    # acoustically closer to Speaker 0, but speaker_turn_scores indicate a
    # high-confidence speaker turn between 1 and 2 (score=5.0 > 1.0 -> CL)
    # and no speaker turn between 2 and 3 (score=0.0 -> ML).
    matrix = np.array([
        [1.0, 0.0],
        [1.0, 0.1],
        [0.8, 0.6],
        [0.0, 1.0],
        [0.1, 1.0],
        [0.0, 1.1],
    ])
    # Scores: (0,1)=0 (ML), (1,2)=5.0 (CL), (2,3)=0 (ML),
    # (3,4)=0.2 (unconstrained), (4,5)=0.2 (unconstrained)
    speaker_turn_scores = [0.0, 0.0, 5.0, 0.0, 0.2, 0.2]
    constraint_matrix = constraint.ConstraintMatrix(
        speaker_turn_scores, threshold=1.0).compute_diagonals()
    refinement_options = refinement.RefinementOptions(
        p_percentile=0.6,
        thresholding_type=ThresholdType.Percentile,
        thresholding_with_binarization=True,
        thresholding_preserve_diagonal=True,
        symmetrize_type=SymmetrizeType.Average,
        refinement_sequence=[
            RefinementName.RowWiseThreshold, RefinementName.Symmetrize
        ])
    unconstrained_clusterer = spectral_clusterer.SpectralClusterer(
        min_clusters=2,
        max_clusters=2,
        refinement_options=refinement_options,
        laplacian_type=LaplacianType.GraphCut,
        row_wise_renorm=True)
    unconstrained_labels = utils.enforce_ordered_labels(
        unconstrained_clusterer.predict(matrix))
    np.testing.assert_equal(
        np.array([0, 0, 0, 1, 1, 1]), unconstrained_labels)

    for constraint_name in [
        ConstraintName.ConstraintPropagation,
        ConstraintName.NormalizedConstraintPropagation,
        ConstraintName.AffinityIntegration,
    ]:
      constraint_options = constraint.ConstraintOptions(
          constraint_name=constraint_name,
          apply_before_refinement=(
              constraint_name != ConstraintName.AffinityIntegration),
          constraint_propagation_alpha=0.4)
      clusterer = spectral_clusterer.SpectralClusterer(
          min_clusters=2,
          max_clusters=2,
          refinement_options=refinement_options,
          constraint_options=constraint_options,
          laplacian_type=LaplacianType.GraphCut,
          row_wise_renorm=True)
      labels = utils.enforce_ordered_labels(
          clusterer.predict(matrix, constraint_matrix))
      np.testing.assert_equal(np.array([0, 0, 1, 1, 1, 1]), labels)

  def test_degenerate_and_small_inputs(self):
    clusterer = spectral_clusterer.SpectralClusterer(
        min_clusters=1,
        max_clusters=4,
        laplacian_type=LaplacianType.GraphCut,
        refinement_options=refinement.RefinementOptions(
            thresholding_type=ThresholdType.Percentile,
            refinement_sequence=[RefinementName.RowWiseThreshold]),
        autotune=autotune.AutoTune(
            p_percentile_min=0.5,
            p_percentile_max=0.9,
            init_search_step=0.1,
            search_level=1))

    # Empty input.
    np.testing.assert_equal(
        np.array([], dtype=int), clusterer.predict(np.zeros((0, 4))))
    np.testing.assert_equal(
        np.array([], dtype=int),
        clusterer.predict_with_affinity(np.zeros((0, 0))))

    # Single sample.
    np.testing.assert_equal(
        np.array([0], dtype=int), clusterer.predict(np.array([[1.0, 0.0]])))
    np.testing.assert_equal(
        np.array([0], dtype=int),
        clusterer.predict_with_affinity(np.array([[1.0]])))

    # Two samples with AffinityGmmBic and Laplacian should not crash.
    labels_2 = clusterer.predict(np.array([[1.0, 0.0], [0.0, 1.0]]))
    self.assertEqual((2,), labels_2.shape)

    # Identical embeddings (degenerate zero eigengap) should not crash.
    identical = np.ones((6, 4))
    labels_id = clusterer.predict(identical)
    self.assertEqual((6,), labels_id.shape)

    # Fixed single cluster.
    one_clusterer = spectral_clusterer.SpectralClusterer(
        min_clusters=1,
        max_clusters=1,
        laplacian_type=LaplacianType.GraphCut)
    np.testing.assert_equal(
        np.zeros(4, dtype=int),
        one_clusterer.predict(np.eye(4)))

    # Invalid min/max clusters.
    with self.assertRaises(ValueError):
      spectral_clusterer.SpectralClusterer(min_clusters=0)
    with self.assertRaises(ValueError):
      spectral_clusterer.SpectralClusterer(max_clusters=0)
    with self.assertRaises(ValueError):
      spectral_clusterer.SpectralClusterer(min_clusters=5, max_clusters=2)

  def test_random_walk_symmetric_fast_path_and_autotune_presort(self):
    rng = np.random.default_rng(1)
    centers = np.eye(3)
    y = np.repeat(np.arange(3), 50)
    x = centers[y] + 0.1 * rng.normal(size=(150, 3))
    ref_opts = refinement.RefinementOptions(
        gaussian_blur_sigma=0.5,
        thresholding_type=ThresholdType.Percentile,
        thresholding_with_binarization=True,
        thresholding_preserve_diagonal=True,
        symmetrize_type=SymmetrizeType.Average,
        refinement_sequence=[
            RefinementName.CropDiagonal,
            RefinementName.GaussianBlur,
            RefinementName.RowWiseThreshold,
            RefinementName.Symmetrize,
        ])
    at = autotune.AutoTune(
        p_percentile_min=0.5,
        p_percentile_max=0.9,
        init_search_step=0.1,
        search_level=1)
    clusterer = spectral_clusterer.SpectralClusterer(
        min_clusters=2,
        max_clusters=5,
        refinement_options=ref_opts,
        autotune=at,
        laplacian_type=LaplacianType.RandomWalk,
        row_wise_renorm=True)
    labels = utils.enforce_ordered_labels(clusterer.predict(x))
    np.testing.assert_equal(y, labels)

  def test_sklearn_compatibility_fitted_attrs_and_clone(self):
    from sklearn.base import clone
    rng = np.random.default_rng(3)
    x = np.vstack([
        np.array([1.0, 0.0]) + 0.05 * rng.normal(size=(15, 2)),
        np.array([0.0, 1.0]) + 0.05 * rng.normal(size=(15, 2)),
    ])
    cl = spectral_clusterer.SpectralClusterer.from_preset(
        "general", min_clusters=2, max_clusters=5)
    params = cl.get_params()
    self.assertEqual(2, params["min_clusters"])
    self.assertEqual(5, params["max_clusters"])

    cl_cloned = clone(cl)
    cl_cloned.set_params(max_clusters=6)
    self.assertEqual(6, cl_cloned.max_clusters)

    ret = cl_cloned.fit(x)
    self.assertIs(ret, cl_cloned)
    self.assertEqual((30,), cl_cloned.labels_.shape)
    self.assertEqual(2, cl_cloned.n_clusters_)
    expected = np.array([0] * 15 + [1] * 15)
    np.testing.assert_equal(
        expected, utils.enforce_ordered_labels(cl_cloned.labels_))

    # fit_predict with y=None (sklearn convention).
    fp = utils.enforce_ordered_labels(cl_cloned.fit_predict(x, y=None))
    np.testing.assert_equal(expected, fp)

    with self.assertRaises(ValueError):
      cl_cloned.set_params(unknown_param=1)

  def test_sample_weight_and_sparse_affinity(self):
    from spectralcluster import affinity as aff_mod
    rng = np.random.default_rng(9)
    x = np.vstack([
        np.array([1.0, 0.0, 0.0]) + 0.05 * rng.normal(size=(20, 3)),
        np.array([0.0, 1.0, 0.0]) + 0.05 * rng.normal(size=(20, 3)),
    ])
    weights = np.concatenate([np.full(20, 2.0), np.full(20, 0.5)])
    cl = spectral_clusterer.SpectralClusterer.from_preset("general")
    labels = utils.enforce_ordered_labels(cl.predict(x, sample_weight=weights))
    np.testing.assert_equal(np.array([0] * 20 + [1] * 20), labels)

    # Direct sparse affinity matrix in predict_with_affinity.
    sp_aff = aff_mod.compute_self_tuning_affinity(
        x, n_neighbors=8, sparse_output=True)
    labels_sp = utils.enforce_ordered_labels(
        cl.predict_with_affinity(sp_aff, sample_weight=weights))
    np.testing.assert_equal(np.array([0] * 20 + [1] * 20), labels_sp)

    # Weighted max_spectral_size pre-clustering path.
    cl_red = spectral_clusterer.SpectralClusterer(
        min_clusters=2,
        max_clusters=4,
        max_spectral_size=12,
        laplacian_type=LaplacianType.GraphCut,
        row_wise_renorm=True)
    labels_red = utils.enforce_ordered_labels(
        cl_red.predict(x, sample_weight=weights))
    np.testing.assert_equal(np.array([0] * 20 + [1] * 20), labels_red)

    with self.assertRaises(ValueError):
      cl.predict(x, sample_weight=np.ones(5))
    with self.assertRaises(ValueError):
      cl.predict(x, sample_weight=-np.ones(40))

  def test_symmetrize_min_product_and_adaptive_autotune(self):
    mat = np.array([[1.0, 0.8, 0.2], [0.4, 1.0, 0.0], [0.2, 0.6, 1.0]])
    np.testing.assert_allclose(
        np.minimum(mat, mat.T),
        refinement.Symmetrize(SymmetrizeType.Min).refine(mat))
    np.testing.assert_allclose(
        np.sqrt(mat * mat.T),
        refinement.Symmetrize(SymmetrizeType.Product).refine(mat))

    at = autotune.AutoTune(
        p_percentile_min=0.4,
        p_percentile_max=0.95,
        init_search_step=0.05,
        min_neighbors=10,
        max_neighbor_fraction=0.25)
    p_min_small, p_max_small = at.resolve_for_size(25)
    p_min_large, p_max_large = at.resolve_for_size(1000)
    self.assertAlmostEqual(0.75, p_min_small)
    self.assertAlmostEqual(0.75, p_max_small)
    self.assertAlmostEqual(0.75, p_min_large)
    self.assertAlmostEqual(0.99, p_max_large)

  def test_row_wise_normalize_symmetric_parity_and_direct_graphcut(self):
    # Verify that the fast symmetric similarity transform for RowWiseNormalize
    # (ICASSP 2018) matches explicit dense np.linalg.eig to machine precision.
    rng = np.random.default_rng(17)
    centers = np.eye(4, 12)
    x = np.vstack([c + 0.1 * rng.normal(size=(40, 12)) for c in centers])
    aff = utils.compute_affinity_matrix(x)
    from spectralcluster import configs
    pre = aff
    for name in configs.ICASSP2018_REFINEMENT_SEQUENCE[:-1]:
      op = configs.icassp2018_refinement_options.get_refinement_operator(name)
      pre = op.refine(pre)
    explicit_norm = refinement.RowWiseNormalize().refine(pre)
    w_ref, v_ref = np.linalg.eig(explicit_norm)
    idx_ref = np.argsort(-w_ref.real)
    w_ref = w_ref.real[idx_ref]
    v_ref = v_ref.real[:, idx_ref]

    cl = spectral_clusterer.SpectralClusterer.from_preset("icassp2018")
    vecs, k_est, _ = cl._compute_eigenvectors_ncluster(aff)
    self.assertEqual(4, k_est)
    # Check eigenvector subspace residual: explicit_norm @ col == lam * col
    for j in range(4):
      col = vecs[:, j]
      proj = explicit_norm @ col
      lam = float(np.dot(col, proj) / np.dot(col, col))
      self.assertAlmostEqual(float(w_ref[j]), lam, places=7)
      self.assertLess(float(np.linalg.norm(proj - lam * col)), 1e-6)

    # Verify direct GraphCut & RandomWalk similarity path matches explicit
    # compute_laplacian + eigh.
    from spectralcluster import affinity as aff_mod
    from spectralcluster import laplacian as lap_mod
    w_sp = aff_mod.compute_vmf_affinity(x, sparse_output=True)
    for ltype in (LaplacianType.GraphCut, LaplacianType.RandomWalk):
      cl_fast = spectral_clusterer.SpectralClusterer(
          min_clusters=1,
          max_clusters=8,
          laplacian_type=ltype,
          eigengap_type=EigenGapType.RegularizedRatio,
          row_wise_renorm=True)
      vecs_fast, k_fast, _ = cl_fast._compute_eigenvectors_ncluster(w_sp)
      self.assertEqual(4, k_fast)
      lap_dense = lap_mod.compute_laplacian(
          w_sp.toarray(), laplacian_type=ltype)
      w_dense, _ = utils.compute_sorted_eigenvectors(lap_dense, descend=False)
      for j in range(4):
        col = vecs_fast[:, j]
        res = lap_dense @ col - w_dense[j] * col
        self.assertLess(float(np.linalg.norm(res)), 1e-5)

  def test_many_separated_clusters(self):
    rng = np.random.default_rng(2)
    labels = rng.integers(16, size=480)
    noise = rng.random((480, 480))
    affinity = np.where(
        labels[:, None] == labels[None, :], 1 - 0.15 * (noise + noise.T), 0.0)
    np.fill_diagonal(affinity, 1.0)
    clusterer = spectral_clusterer.SpectralClusterer(
        min_clusters=2, max_clusters=20, laplacian_type=LaplacianType.GraphCut)
    for matrix in (affinity, sparse.csr_matrix(affinity)):
      predicted = clusterer.predict_with_affinity(matrix)
      np.testing.assert_array_equal(
          utils.enforce_ordered_labels(labels),
          utils.enforce_ordered_labels(predicted))

  def test_diarization_preset_single_and_multi_speaker(self):
    rng = np.random.default_rng(23)
    # Single tight speaker cluster (min_clusters=1).
    x_single = np.array([1.0, 0.0, 0.0, 0.0]) + 0.03 * rng.normal(size=(60, 4))
    cl = spectral_clusterer.SpectralClusterer.from_preset("diarization")
    y_single = cl.predict(x_single)
    self.assertEqual(1, cl.n_clusters_)
    np.testing.assert_equal(np.zeros(60, dtype=int), y_single)

    # Five distinct speakers.
    centers = np.eye(5, 16)
    x_multi = np.vstack([c + 0.08 * rng.normal(size=(30, 16)) for c in centers])
    y_multi = utils.enforce_ordered_labels(cl.predict(x_multi))
    self.assertEqual(5, cl.n_clusters_)
    np.testing.assert_equal(np.repeat(np.arange(5), 30), y_multi)

  def test_hard_constraints_realistic_scale_and_auto_enable_warning(self):
    import warnings
    rng = np.random.default_rng(42)
    centers = np.eye(3, 8)
    x = np.vstack([c + 0.08 * rng.normal(size=(20, 8)) for c in centers])
    x /= np.linalg.norm(x, axis=1, keepdims=True)

    # 1. Single strong Must-Link across tight clusters + single strong CL
    # inside a tight cluster + transitive ML chain (0-20-40) + 3-CL clique.
    z = np.zeros((60, 60))
    z[0, 20] = z[20, 0] = 1.0
    z[20, 40] = z[40, 20] = 1.0
    for a, b in [(1, 2), (2, 3), (1, 3)]:
      z[a, b] = z[b, a] = -1.0

    # Passing constraint_matrix with constraint_options=None must warn
    # (non-blocking) AND auto-enable HardConstrained enforcement.
    cl_auto = spectral_clusterer.SpectralClusterer.from_preset(
        "diarization", min_clusters=3, max_clusters=3)
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      y_auto = cl_auto.predict(x, constraint_matrix=z)
    self.assertTrue(any(issubclass(w.category, UserWarning) for w in caught))
    self.assertEqual(y_auto[0], y_auto[20])
    self.assertEqual(y_auto[20], y_auto[40])
    self.assertEqual(3, len({y_auto[1], y_auto[2], y_auto[3]}))

    # 2. Explicit HardConstrained preset (no warning) + AutoTune compatibility.
    cl_hard = spectral_clusterer.SpectralClusterer.from_preset(
        "diarization_hard_constrained", min_clusters=3, max_clusters=3)
    with warnings.catch_warnings(record=True) as caught_hard:
      warnings.simplefilter("always")
      y_hard = cl_hard.predict(x, constraint_matrix=z)
    self.assertFalse(
        any(issubclass(w.category, UserWarning) for w in caught_hard))
    self.assertEqual(y_hard[0], y_hard[20])
    self.assertEqual(y_hard[20], y_hard[40])
    self.assertEqual(3, len({y_hard[1], y_hard[2], y_hard[3]}))

    # Also works with AutoTune + RowWiseThreshold refinement!
    cl_at = spectral_clusterer.SpectralClusterer.from_preset(
        "turntodiarize",
        min_clusters=3,
        max_clusters=3,
        constraint_options=constraint.ConstraintOptions(
            constraint_name=ConstraintName.NormalizedConstraintPropagation,
            apply_before_refinement=True,
            constraint_propagation_alpha=0.4,
            enforce_hard_constraints=True))
    y_at = cl_at.predict(x, constraint_matrix=z)
    self.assertEqual(y_at[0], y_at[20])
    self.assertEqual(y_at[20], y_at[40])
    self.assertEqual(3, len({y_at[1], y_at[2], y_at[3]}))

    # 3. Precomputed affinity path (predict_with_affinity) enforces ML & CL.
    aff = utils.compute_affinity_matrix(x)
    y_aff = cl_hard.predict_with_affinity(aff, constraint_matrix=z)
    self.assertEqual(y_aff[0], y_aff[20])
    self.assertEqual(y_aff[20], y_aff[40])
    self.assertEqual(3, len({y_aff[1], y_aff[2], y_aff[3]}))

    # 4. Single-speaker tight cluster with min_clusters=1 MUST NOT collapse
    # when a hard Cannot-Link is present.
    x1 = centers[0] + 0.02 * rng.normal(size=(30, 8))
    x1 /= np.linalg.norm(x1, axis=1, keepdims=True)
    z1 = np.zeros((30, 30))
    z1[0, 1] = z1[1, 0] = -1.0
    cl_1 = spectral_clusterer.SpectralClusterer.from_preset(
        "diarization_hard_constrained")
    y1 = cl_1.predict(x1, constraint_matrix=z1)
    self.assertNotEqual(y1[0], y1[1])
    self.assertGreaterEqual(cl_1.n_clusters_, 2)

    # 5. Infeasible 4-clique Cannot-Link with max_clusters=3 raises ValueError.
    z_infeas = np.zeros((60, 60))
    for a in range(4):
      for b in range(a + 1, 4):
        z_infeas[a, b] = z_infeas[b, a] = -1.0
    with self.assertRaises(ValueError):
      cl_hard.predict(x, constraint_matrix=z_infeas)

    # 6. Auto-K bumps K above eigengap estimate when CL clique requires it.
    cl_bump = spectral_clusterer.SpectralClusterer.from_preset(
        "diarization_hard_constrained", min_clusters=1, max_clusters=6)
    y_bump = cl_bump.predict(x, constraint_matrix=z_infeas)
    self.assertGreaterEqual(cl_bump.n_clusters_, 4)
    self.assertEqual(
        4, len({y_bump[0], y_bump[1], y_bump[2], y_bump[3]}))

    # 7. All samples Must-Linked -> single cluster.
    z_all_ml = np.zeros((10, 10))
    for i in range(9):
      z_all_ml[i, i + 1] = z_all_ml[i + 1, i] = 1.0
    y_all = cl_bump.predict(x[:10], constraint_matrix=z_all_ml)
    np.testing.assert_equal(np.zeros(10, dtype=int), y_all)


if __name__ == "__main__":
  unittest.main()
