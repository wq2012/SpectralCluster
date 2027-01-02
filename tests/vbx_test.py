"""Tests for pure-NumPy Variational Bayes HMM (VBx) refinement."""

import unittest

import numpy as np
from spectralcluster import configs
from spectralcluster import utils
from spectralcluster import vbx


class TestVbxRefinement(unittest.TestCase):
  """Tests for VbxOptions, vbx_refine, and diarization_farfield preset."""

  def _make_temporal_speakers(self, n_per_block=25, n_blocks=6, k=3, noise=0.2):
    rng = np.random.default_rng(42)
    centers = np.eye(k, 16)
    xs, ys = [], []
    for b in range(n_blocks):
      spk = b % k
      xs.append(centers[spk] + noise * rng.normal(size=(n_per_block, 16)))
      ys.append(np.full(n_per_block, spk, dtype=int))
    x = np.vstack(xs)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-10)
    return x, np.concatenate(ys)

  def test_vbx_options_validation(self):
    opts = vbx.VbxOptions()
    self.assertAlmostEqual(0.35, opts.fa)
    for bad in (
        dict(fa=0.0),
        dict(fb=-1.0),
        dict(p_loop=1.0),
        dict(p_loop=-0.1),
        dict(snr=0.0),
        dict(init_overcluster=-1),
        dict(max_iters=0),
        dict(min_speaker_weight=1.0),
        dict(tol=-1e-3),
    ):
      with self.subTest(bad=bad):
        with self.assertRaises(ValueError):
          vbx.VbxOptions(**bad)

  def test_vbx_prunes_overclustered_and_cleans_glitches(self):
    x, y_true = self._make_temporal_speakers(
        n_per_block=30, n_blocks=6, k=3, noise=0.12)
    # Inject isolated noisy single-frame glitches in the middle of clean runs.
    rng = np.random.default_rng(7)
    x_noisy = x.copy()
    glitch_idx = [10, 45, 75, 105, 135, 165]
    for gi in glitch_idx:
      x_noisy[gi] = rng.normal(size=16)
      x_noisy[gi] /= np.linalg.norm(x_noisy[gi])

    # Over-clustered init: split each speaker into 2 sub-clusters (K=6).
    init_over = y_true.copy()
    init_over[90:] += 3
    labels, proba = vbx.vbx_refine(
        x_noisy,
        init_over,
        options=vbx.VbxOptions(fa=0.35, fb=12.0, p_loop=0.90, snr=1.5),
        return_proba=True)
    self.assertEqual(3, len(np.unique(labels)))
    self.assertEqual((x.shape[0], 3), proba.shape)
    np.testing.assert_allclose(
        proba.sum(axis=1), np.ones(x.shape[0]), atol=1e-6)
    # Temporal HMM smoothing recovers >98% frame accuracy despite glitches.
    ordered = utils.enforce_ordered_labels(labels)
    acc = float(np.mean(ordered == utils.enforce_ordered_labels(y_true)))
    self.assertGreater(acc, 0.98)

    # Order-invariant GMM mode (p_loop=0.0) and sample_weight support.
    w = np.linspace(0.5, 2.0, x.shape[0])
    labels_gmm = vbx.vbx_refine(
        x,
        init_over,
        options=vbx.VbxOptions(p_loop=0.0, fb=12.0),
        sample_weight=w)
    self.assertEqual(3, len(np.unique(labels_gmm)))

  def test_vbx_edge_cases_and_validation(self):
    y0, p0 = vbx.vbx_refine(np.zeros((0, 4)), np.array([], dtype=int),
                            return_proba=True)
    self.assertEqual((0,), y0.shape)
    self.assertEqual((0, 0), p0.shape)
    self.assertEqual((0,), vbx.vbx_refine(np.zeros((0, 4)), np.array([])).shape)

    y2, p2 = vbx.vbx_refine(np.eye(2, 4), np.array([0, 1]), return_proba=True)
    self.assertEqual((2,), y2.shape)
    self.assertEqual((2, 2), p2.shape)
    self.assertEqual((2,), vbx.vbx_refine(np.eye(2, 4), np.array([0, 1])).shape)

    # Single-cluster shortcut.
    y1, p1 = vbx.vbx_refine(np.ones((5, 4)), np.zeros(5, dtype=int),
                            return_proba=True)
    np.testing.assert_equal(np.zeros(5, dtype=int), y1)
    self.assertEqual((5, 1), p1.shape)

    # min_clusters floor prevents pruning below pinned K.
    x_same = np.ones((12, 4))
    y_pin = vbx.vbx_refine(
        x_same, np.array([0] * 6 + [1] * 6),
        options=vbx.VbxOptions(min_speaker_weight=0.4),
        min_clusters=2)
    self.assertEqual((12,), y_pin.shape)

    with self.assertRaises(ValueError):
      vbx.vbx_refine(np.zeros((4,)), np.zeros(4, dtype=int))
    with self.assertRaises(ValueError):
      vbx.vbx_refine(np.zeros((4, 3)), np.zeros(3, dtype=int))
    with self.assertRaises(ValueError):
      vbx.vbx_refine(np.zeros((4, 3)), np.zeros(4, dtype=int),
                     sample_weight=np.ones(2))
    with self.assertRaises(ValueError):
      vbx.vbx_refine(np.zeros((4, 3)), np.zeros(4, dtype=int),
                     sample_weight=np.array([1.0, -1.0, 1.0, 1.0]))

  def test_diarization_farfield_preset_auto_and_fixed_k(self):
    x, y_true = self._make_temporal_speakers(
        n_per_block=25, n_blocks=6, k=3, noise=0.15)
    cl = configs.SpectralClusterer.from_preset("diarization_farfield")
    labels = cl.predict(x)
    self.assertEqual(3, cl.n_clusters_)
    self.assertIsNotNone(cl.proba_)
    assert cl.proba_ is not None
    self.assertEqual((x.shape[0], 3), cl.proba_.shape)
    acc = float(np.mean(
        utils.enforce_ordered_labels(labels) ==
        utils.enforce_ordered_labels(y_true)))
    self.assertGreater(acc, 0.98)

    # Fixed-K + init_overcluster=0 paths.
    cl_pin = configs.SpectralClusterer.from_preset(
        "diarization_farfield", min_clusters=3, max_clusters=3)
    labels_pin = cl_pin.predict(x)
    self.assertEqual(3, len(np.unique(labels_pin)))


if __name__ == "__main__":
  unittest.main()
