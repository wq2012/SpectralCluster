"""Tests for predict_proba, predict_top_k, and predict_with_enrollment."""

import unittest

import numpy as np
from spectralcluster import configs


class TestProbaAndEnrollment(unittest.TestCase):
  """Tests for soft probabilities, overlap top-k, and enrolled clustering."""

  def _make_speakers(self, n_per=25, k=4, dim=16, noise=0.06):
    rng = np.random.default_rng(17)
    centers = np.eye(k, dim)
    y = np.repeat(np.arange(k), n_per)
    x = centers[y] + noise * rng.normal(size=(n_per * k, dim))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x, y, centers

  def test_predict_proba_and_top_k_overlap(self):
    x, y, centers = self._make_speakers(n_per=25, k=3, dim=16, noise=0.05)
    # Append 2 synthetic 50/50 overlap windows between speakers 0 and 1.
    ov = np.vstack([
        (0.52 * centers[0] + 0.48 * centers[1]),
        (0.48 * centers[0] + 0.52 * centers[1]),
    ])
    ov /= np.linalg.norm(ov, axis=1, keepdims=True)
    x_all = np.vstack([x, ov])

    cl = configs.SpectralClusterer.from_preset("diarization")
    proba = cl.predict_proba(x_all)
    self.assertEqual((x_all.shape[0], 3), proba.shape)
    np.testing.assert_allclose(
        proba.sum(axis=1), np.ones(x_all.shape[0]), atol=1e-6)
    # Clean frames have sharp confidence (>0.9), overlap 2nd prob >0.3.
    clean_max = float(np.median(np.max(proba[:75], axis=1)))
    ov_2nd = float(np.mean(np.sort(proba[75:], axis=1)[:, -2]))
    self.assertGreater(clean_max, 0.90)
    self.assertGreater(ov_2nd, 0.30)

    # predict_top_k masks low-prob secondary speakers with -1 while keeping
    # overlapping windows as dual-speaker assignments.
    top_l, top_p = cl.predict_top_k(x_all, top_k=2, min_prob=0.25)
    self.assertEqual((x_all.shape[0], 2), top_l.shape)
    self.assertEqual((x_all.shape[0], 2), top_p.shape)
    self.assertTrue(np.all(top_l[:75, 1] == -1))
    self.assertTrue(np.all(top_l[75:, 1] >= 0))

    # VBx preset uses exact VBx posteriors seamlessly.
    cl_vbx = configs.SpectralClusterer.from_preset("diarization_farfield")
    p_vbx = cl_vbx.predict_proba(x)
    self.assertEqual((x.shape[0], cl_vbx.n_clusters_), p_vbx.shape)
    np.testing.assert_allclose(
        p_vbx.sum(axis=1), np.ones(x.shape[0]), atol=1e-6)

  def test_predict_proba_edge_cases(self):
    cl = configs.SpectralClusterer.from_preset("diarization")
    p0 = cl.predict_proba(np.zeros((0, 4)))
    self.assertEqual((0, 0), p0.shape)
    tl0, tp0 = cl.predict_top_k(np.zeros((0, 4)), top_k=2)
    self.assertEqual((0, 0), tl0.shape)
    self.assertEqual((0, 0), tp0.shape)

    # Single-cluster input returns (N, 1) ones.
    p1 = cl.predict_proba(np.ones((6, 4)))
    self.assertEqual((6, 1), p1.shape)
    np.testing.assert_allclose(p1, np.ones((6, 1)))

    with self.assertRaises(ValueError):
      cl.predict_proba(np.ones((4, 4)), temperature=0.0)
    with self.assertRaises(ValueError):
      cl.predict_top_k(np.ones((4, 4)), top_k=0)
    with self.assertRaises(ValueError):
      cl.predict_top_k(np.ones((4, 4)), min_prob=1.5)

  def test_predict_with_enrollment_present_absent_and_unknown(self):
    x, y, centers = self._make_speakers(n_per=25, k=4, dim=16, noise=0.05)
    # Enroll Alice (spk 0, multi-utterance 2D), Bob (spk 2, 1D), and Absent
    # Charlie (orthogonal voiceprint in dim 10 — never speaks in x!).
    alice_utts = np.vstack([
        centers[0] + 0.02 * np.ones(16),
        centers[0] - 0.02 * np.ones(16),
    ])
    charlie = np.zeros(16)
    charlie[10] = 1.0
    enrollment = {
        "Alice": alice_utts,
        "Bob": centers[2],
        "Charlie": charlie,
    }

    cl = configs.SpectralClusterer.from_preset("diarization")
    labels, names = cl.predict_with_enrollment(
        x, enrollment, enrollment_threshold=0.50)
    self.assertEqual((100,), labels.shape)
    # Alice -> ID 0, Bob -> ID 1, Charlie (ID 2) gets ZERO frames!
    self.assertEqual("Alice", names[0])
    self.assertEqual("Bob", names[1])
    self.assertNotIn(2, names)
    self.assertEqual(0, int(np.sum(labels == 2)))
    np.testing.assert_equal(np.zeros(25, dtype=int), labels[:25])
    np.testing.assert_equal(np.ones(25, dtype=int), labels[50:75])
    # Two unknown speakers (spk 1 & spk 3) discovered with IDs 3 and 4.
    unk_ids = set(labels[25:50].tolist()) | set(labels[75:100].tolist())
    self.assertEqual({3, 4}, unk_ids)
    self.assertTrue(all(names[u].startswith("unknown_") for u in unk_ids))

    # Array enrollment (1D single speaker and 2D multi-speaker) + empty X.
    lbl_arr, nm_arr = cl.predict_with_enrollment(x, centers[0])
    self.assertEqual("enrolled_0", nm_arr[0])
    np.testing.assert_equal(np.zeros(25, dtype=int), lbl_arr[:25])

    lbl_arr2, nm_arr2 = cl.predict_with_enrollment(x, centers[:2])
    self.assertEqual("enrolled_0", nm_arr2[0])
    self.assertEqual("enrolled_1", nm_arr2[1])
    self.assertEqual((100,), lbl_arr2.shape)

    lbl_empty, nm_empty = cl.predict_with_enrollment(
        np.zeros((0, 16)), enrollment)
    self.assertEqual((0,), lbl_empty.shape)
    self.assertEqual({}, nm_empty)

  def test_predict_with_enrollment_validation_errors(self):
    cl = configs.SpectralClusterer.from_preset("diarization")
    x = np.ones((6, 4))
    with self.assertRaises(ValueError):
      cl.predict_with_enrollment(np.ones(4), {"a": np.ones(4)})
    with self.assertRaises(ValueError):
      cl.predict_with_enrollment(x, {"a": np.ones(4)}, enrollment_threshold=1.5)
    with self.assertRaises(ValueError):
      cl.predict_with_enrollment(x, {})
    with self.assertRaises(ValueError):
      cl.predict_with_enrollment(x, {"a": np.ones((2, 2, 4))})
    with self.assertRaises(ValueError):
      cl.predict_with_enrollment(x, {"a": np.ones(8)})
    with self.assertRaises(ValueError):
      cl.predict_with_enrollment(x, np.zeros((0, 4)))
    with self.assertRaises(ValueError):
      cl.predict_with_enrollment(x, np.ones((2, 8)))


if __name__ == "__main__":
  unittest.main()
