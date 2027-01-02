"""Tests for deterministic spectral discretization and alignment cost."""

import unittest

import numpy as np
from spectralcluster import discretize
from spectralcluster import utils


class TestDiscretize(unittest.TestCase):
  """Tests for run_cluster_qr, run_discretize, and alignment cost."""

  def _make_rotated_indicators(self, sizes=(10, 20, 30)):
    n = sum(sizes)
    k = len(sizes)
    true_labels = np.concatenate(
        [np.full(sz, i, dtype=int) for i, sz in enumerate(sizes)])
    ind = np.zeros((n, k), dtype=np.float64)
    ind[np.arange(n), true_labels] = 1.0
    # Random orthogonal rotation + mild noise.
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(k, k)))
    vecs = ind @ q + 0.05 * rng.normal(size=(n, k))
    return vecs, true_labels

  def test_run_cluster_qr_and_discretize_imbalanced(self):
    vecs, true_labels = self._make_rotated_indicators((8, 25, 60))
    lbl_qr = utils.enforce_ordered_labels(
        discretize.run_cluster_qr(vecs, n_clusters=3))
    lbl_ys = utils.enforce_ordered_labels(
        discretize.run_discretize(vecs, n_clusters=3))
    np.testing.assert_equal(true_labels, lbl_qr)
    np.testing.assert_equal(true_labels, lbl_ys)

    # Determinism check.
    np.testing.assert_equal(
        discretize.run_cluster_qr(vecs, n_clusters=3),
        discretize.run_cluster_qr(vecs, n_clusters=3))
    np.testing.assert_equal(
        discretize.run_discretize(vecs, n_clusters=3),
        discretize.run_discretize(vecs, n_clusters=3))

  def test_select_n_clusters_by_alignment(self):
    vecs, _ = self._make_rotated_indicators((15, 15, 15))
    # Append 3 noise columns to simulate higher non-cluster eigenvectors.
    rng = np.random.default_rng(1)
    extra = rng.normal(size=(45, 3))
    full_vecs = np.hstack([vecs, extra])
    best_k, quality = discretize.select_n_clusters_by_alignment(
        full_vecs, min_clusters=2, max_clusters=6, tol=0.05)
    self.assertEqual(3, best_k)
    self.assertGreater(quality, 0.5)

  def test_edge_cases(self):
    empty = np.zeros((0, 3))
    np.testing.assert_equal(
        np.array([], dtype=int), discretize.run_cluster_qr(empty, 2))
    np.testing.assert_equal(
        np.array([], dtype=int), discretize.run_discretize(empty, 2))

    small = np.ones((5, 2))
    np.testing.assert_equal(
        np.zeros(5, dtype=int), discretize.run_cluster_qr(small, 1))
    np.testing.assert_equal(
        np.zeros(5, dtype=int), discretize.run_discretize(small, 1))


if __name__ == "__main__":
  unittest.main()
