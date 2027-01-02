"""Tests for Sparse Landmark Spectral Clustering (LSC / Nystrom)."""

import unittest

import numpy as np
from sklearn import metrics
from spectralcluster import configs
from spectralcluster import nystrom
from spectralcluster import utils
from spectralcluster import vbx


class TestNystromLsc(unittest.TestCase):
  """Tests for NystromOptions, landmark_spectral_embedding, and preset."""

  def _make_hypersphere(self, n=600, k=4, dim=16, noise=0.08):
    rng = np.random.default_rng(123)
    centers = np.eye(k, dim)
    y = rng.integers(0, k, size=n)
    x = centers[y] + noise * rng.normal(size=(n, dim))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x, y

  def test_nystrom_options_validation(self):
    opts = nystrom.NystromOptions()
    self.assertEqual(250, opts.n_landmarks)
    for bad in (
        dict(n_landmarks=1),
        dict(n_anchor_neighbors=0),
        dict(temperature=0.0),
        dict(temperature=-0.5),
        dict(min_samples=1),
        dict(metric="manhattan"),
        dict(kmeans_iters=-1),
        dict(prune_min_count=-1),
    ):
      with self.subTest(bad=bad):
        with self.assertRaises(ValueError):
          nystrom.NystromOptions(**bad)

  def test_landmark_spectral_embedding_cosine_and_euclidean(self):
    x, y = self._make_hypersphere(n=500, k=4, dim=16, noise=0.08)

    # Cosine metric with k-means landmark refinement + sample_weight.
    w = np.linspace(0.5, 2.0, x.shape[0])
    evals, evecs = nystrom.landmark_spectral_embedding(
        x,
        options=nystrom.NystromOptions(
            n_landmarks=60, n_anchor_neighbors=10, temperature=0.10,
            metric="cosine", kmeans_iters=3, random_state=0),
        n_components=10,
        sample_weight=w)
    self.assertEqual((10,), evals.shape)
    self.assertEqual((500, 10), evecs.shape)
    self.assertTrue(np.all(evals >= -1e-9))
    self.assertTrue(np.all(evals <= 1.0 + 1e-9))
    # Four tight clusters => first 4 eigenvalues near 0, 5th much larger.
    self.assertLess(float(evals[3]), 0.15)
    self.assertGreater(float(evals[4]), 0.50)

    # Cosine auto-temperature (None) + zero k-means iterations.
    evals_auto, evecs_auto = nystrom.landmark_spectral_embedding(
        x,
        options=nystrom.NystromOptions(
            n_landmarks=40, n_anchor_neighbors=8, temperature=None,
            metric="cosine", kmeans_iters=0, prune_min_count=0,
            random_state=1),
        n_components=6)
    self.assertEqual((6,), evals_auto.shape)
    self.assertEqual((500, 6), evecs_auto.shape)

    # Euclidean metric (both automatic per-row scale and fixed temperature).
    rng = np.random.default_rng(9)
    centers_e = np.array([[0.0, 0.0], [10.0, 0.0], [5.0, 9.0]])
    y_e = np.repeat(np.arange(3), 80)
    x_e = centers_e[y_e] + 0.4 * rng.normal(size=(240, 2))
    ev_e1, vec_e1 = nystrom.landmark_spectral_embedding(
        x_e,
        options=nystrom.NystromOptions(
            n_landmarks=40, n_anchor_neighbors=8, temperature=None,
            metric="euclidean", kmeans_iters=3, random_state=0),
        n_components=8)
    self.assertLess(float(ev_e1[2]), 0.15)
    self.assertGreater(float(ev_e1[3]), 0.40)
    self.assertEqual((240, 8), vec_e1.shape)

    ev_e2, _ = nystrom.landmark_spectral_embedding(
        x_e,
        options=nystrom.NystromOptions(
            n_landmarks=40, n_anchor_neighbors=8, temperature=1.5,
            metric="euclidean", kmeans_iters=2, random_state=0),
        n_components=6)
    self.assertLess(float(ev_e2[2]), 0.15)

  def test_landmark_embedding_edge_cases_and_errors(self):
    e0, v0 = nystrom.landmark_spectral_embedding(np.zeros((0, 4)))
    self.assertEqual((0,), e0.shape)
    self.assertEqual((0, 0), v0.shape)

    e1, v1 = nystrom.landmark_spectral_embedding(np.ones((1, 4)))
    self.assertEqual((1,), e1.shape)
    self.assertEqual((1, 1), v1.shape)

    # Small input (n < n_landmarks and n < n_anchor_neighbors) + zero weights.
    e_sm, v_sm = nystrom.landmark_spectral_embedding(
        np.eye(5, 8),
        options=nystrom.NystromOptions(n_landmarks=10, n_anchor_neighbors=12),
        n_components=4,
        sample_weight=np.zeros(5))
    self.assertEqual((4,), e_sm.shape)
    self.assertEqual((5, 4), v_sm.shape)

    with self.assertRaises(ValueError):
      nystrom.landmark_spectral_embedding(np.ones(4))
    with self.assertRaises(ValueError):
      nystrom.landmark_spectral_embedding(
          np.ones((5, 4)), sample_weight=np.ones(3))
    with self.assertRaises(ValueError):
      nystrom.landmark_spectral_embedding(
          np.ones((5, 4)), sample_weight=np.array([1.0, -1.0, 1.0, 1.0, 1.0]))

  def test_diarization_large_preset_autok_alignment_and_vbx(self):
    x, y = self._make_hypersphere(n=600, k=4, dim=16, noise=0.08)

    # Activate Nystrom path cleanly on N=600 via min_samples=200.
    cl = configs.SpectralClusterer.from_preset(
        "diarization_large",
        nystrom_options=nystrom.NystromOptions(
            n_landmarks=80, n_anchor_neighbors=10, temperature=0.10,
            min_samples=200, random_state=0))
    pred = cl.predict(x)
    self.assertEqual(4, cl.n_clusters_)
    self.assertGreater(metrics.adjusted_rand_score(y, pred), 0.99)

    # AlignmentCost Auto-K on Nystrom eigenvectors.
    cl_align = configs.SpectralClusterer.from_preset(
        "diarization_large",
        min_clusters=2,
        eigengap_type=utils.EigenGapType.AlignmentCost,
        nystrom_options=nystrom.NystromOptions(
            n_landmarks=80, n_anchor_neighbors=10, temperature=0.10,
            min_samples=200, random_state=0))
    pred_a = cl_align.predict(x)
    self.assertEqual(4, cl_align.n_clusters_)
    self.assertGreater(metrics.adjusted_rand_score(y, pred_a), 0.99)

    # Single-speaker fallback under Nystrom path.
    x_one = np.ones((220, 8)) + 0.01 * np.random.default_rng(0).normal(
        size=(220, 8))
    pred_one = cl.predict(x_one)
    self.assertEqual(1, cl.n_clusters_)
    np.testing.assert_equal(np.zeros(220, dtype=int), pred_one)

    # Combined Nystrom + VBx refinement path.
    cl_vbx = configs.SpectralClusterer.from_preset(
        "diarization_large",
        vbx_options=vbx.VbxOptions(p_loop=0.0, init_overcluster=6),
        nystrom_options=nystrom.NystromOptions(
            n_landmarks=80, n_anchor_neighbors=10, temperature=0.10,
            min_samples=200, random_state=0))
    pred_v = cl_vbx.predict(x)
    self.assertEqual(4, cl_vbx.n_clusters_)
    self.assertIsNotNone(cl_vbx.proba_)
    self.assertGreater(metrics.adjusted_rand_score(y, pred_v), 0.99)


if __name__ == "__main__":
  unittest.main()
