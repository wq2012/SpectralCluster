import unittest

import numpy as np
from spectralcluster import configs
from spectralcluster import constraint
from spectralcluster import utils


class Icassp2018Test(unittest.TestCase):
  """Tests for ICASSP 2018 configs."""

  def setUp(self):
    super().setUp()
    np.random.seed(0)

  def test_1000by6_matrix(self):
    matrix = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 400 +
                      [[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]] * 300 +
                      [[0.0, 0.0, 2.0, 0.0, 0.0, 0.0]] * 200 +
                      [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]] * 100)
    noisy = np.random.rand(1000, 6) * 2 - 1
    matrix = matrix + noisy * 0.1
    labels = configs.icassp2018_clusterer.predict(matrix)
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0] * 400 + [1] * 300 + [2] * 200 + [3] * 100)
    np.testing.assert_equal(expected, labels)


class TurnToDiarizeTest(unittest.TestCase):
  """Tests for Turn-To-Diarize system configs."""

  def test_6by2_matrix(self):
    matrix = np.array([
        [1.0, 0.0],
        [1.1, 0.1],
        [0.0, 1.0],
        [0.1, 1.0],
        [0.9, -0.1],
        [0.0, 1.2],
    ])
    speaker_turn_scores = [0, 0, 1.5, 0, 1.5, 1.5]
    constraint_matrix = constraint.ConstraintMatrix(
        speaker_turn_scores, threshold=1).compute_diagonals()
    labels = configs.turntodiarize_clusterer.predict(
        matrix, constraint_matrix)
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 0, 1, 1, 0, 1])
    np.testing.assert_equal(expected, labels)

  def test_6by2_matrix_no_constraint(self):
    matrix = np.array([
        [1.0, 0.0],
        [1.1, 0.1],
        [0.0, 1.0],
        [0.1, 1.0],
        [0.9, -0.1],
        [0.0, 1.2],
    ])
    labels = configs.turntodiarize_clusterer.predict(
        matrix, constraint_matrix=None)
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 0, 1, 1, 0, 1])
    np.testing.assert_equal(expected, labels)


class PresetsAndNewConfigsTest(unittest.TestCase):
  """Tests for NME-SC 2019, diarization, general, and streaming presets."""

  def _make_clustered_embeddings(self, n_per=25, k=3):
    rng = np.random.default_rng(12)
    centers = np.eye(k)
    y = np.repeat(np.arange(k), n_per)
    x = centers[y] + 0.08 * rng.normal(size=(n_per * k, k))
    return x, y

  def test_all_spectral_presets(self):
    x, y = self._make_clustered_embeddings(n_per=40, k=3)
    for preset in (
        "diarization",
        "diarization_farfield",
        "diarization_large",
        "diarization_constrained",
        "diarization_hard_constrained",
        "general",
        "icassp2018",
        "turntodiarize",
        "nme2019",
    ):
      cl = configs.SpectralClusterer.from_preset(preset)
      labels = utils.enforce_ordered_labels(cl.predict(x))
      np.testing.assert_equal(y, labels)

    # Preset overrides should take effect without mutating global singletons.
    cl_override = configs.SpectralClusterer.from_preset(
        "diarization", max_clusters=4)
    self.assertEqual(4, cl_override.max_clusters)
    self.assertEqual(15, configs.diarization_clusterer.max_clusters)

    with self.assertRaises(ValueError):
      configs.SpectralClusterer.from_preset("nonexistent_preset")

  def test_multistage_presets(self):
    x, y = self._make_clustered_embeddings(n_per=10, k=2)
    for preset in ("diarization", "diarization_constrained", "multistage2022"):
      ms = configs.MultiStageClusterer.from_preset(preset, L=6, U1=12, U2=16)
      labels = utils.enforce_ordered_labels(ms.streaming_predict_sequence(x))
      np.testing.assert_equal(y, labels)

    with self.assertRaises(ValueError):
      configs.MultiStageClusterer.from_preset("invalid_ms_preset")


if __name__ == "__main__":
  unittest.main()
