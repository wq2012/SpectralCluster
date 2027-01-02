import unittest

import numpy as np
from spectralcluster import configs
from spectralcluster import multi_stage_clusterer
from spectralcluster import refinement
from spectralcluster import spectral_clusterer
from spectralcluster import utils


class TestMatchLabels(unittest.TestCase):
  """Tests for the match_labels function."""
  def test_short(self):
    current = np.array([1, 0])
    previous = np.array([0])
    expected = np.array([0, 1])
    np.testing.assert_equal(expected, multi_stage_clusterer.match_labels(
        current, previous))

  def test_current_more(self):
    current = np.array([0, 1, 2, 3, 4, 5])
    previous = np.array([0, 0, 0, 1, 2])
    expected = np.array([0, 3, 4, 1, 2, 5])
    np.testing.assert_equal(expected, multi_stage_clusterer.match_labels(
        current, previous))

  def test_previous_more(self):
    current = np.array([0, 0, 0, 1, 1, 1, 2, 2])
    previous = np.array([0, 0, 1, 2, 2, 3, 4])
    expected = np.array([0, 0, 0, 2, 2, 2, 4, 4])
    np.testing.assert_equal(expected, multi_stage_clusterer.match_labels(
        current, previous))

  def test_medium(self):
    current = np.array([1, 1, 1, 0, 0, 1])
    previous = np.array([0, 0, 0, 1, 1])
    expected = np.array([0, 0, 0, 1, 1, 0])
    np.testing.assert_equal(expected, multi_stage_clusterer.match_labels(
        current, previous))

  def test_medium_new_speaker(self):
    current = np.array([1, 1, 1, 0, 0, 2])
    previous = np.array([0, 0, 0, 1, 1])
    expected = np.array([0, 0, 0, 1, 1, 2])
    np.testing.assert_equal(expected, multi_stage_clusterer.match_labels(
        current, previous))

  def test_medium_no_order_based(self):
    current = np.array([0, 1, 1, 0, 0, 2])
    previous = np.array([0, 0, 0, 1, 1])
    expected = np.array([1, 0, 0, 1, 1, 2])
    np.testing.assert_equal(expected, multi_stage_clusterer.match_labels(
        current, previous))

  def test_repeated_pairs_with_unused_column(self):
    # Both current speakers overlap with both previous speakers. The pair
    # counts, not just the presence of each pair, determine the assignment.
    current = np.array([5, 8, 5, 8, 5, 8, 5, 8, 5])
    previous = np.array([0, 0, 2, 2, 2, 0, 2, 0])
    expected = np.array([2, 0, 2, 0, 2, 0, 2, 0, 2])
    np.testing.assert_array_equal(
        multi_stage_clusterer.match_labels(current, previous), expected)

  def test_negative_previous_labels_do_not_vote(self):
    current = np.array([4, 4, 4, 4, 4, 9, 9, 9, 9, 9, 4])
    previous = np.array([-1, -1, -1, -1, 0, 1, 1, 1, 0, 0])
    expected = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0])
    np.testing.assert_array_equal(
        multi_stage_clusterer.match_labels(current, previous), expected)

  def test_long(self):
    current = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
    previous = np.array([0, 0, 3, 3, 1, 1, 4, 4, 5, 5, 2])
    expected = np.array([0, 0, 3, 3, 1, 1, 4, 4, 5, 5, 2, 2])
    np.testing.assert_equal(expected, multi_stage_clusterer.match_labels(
        current, previous))


class TestMultiStageClusterer(unittest.TestCase):
  """Tests for the MultiStageClusterer class."""

  def setUp(self):
    super().setUp()
    np.random.seed(0)
    refinement_options = refinement.RefinementOptions(
        gaussian_blur_sigma=0,
        p_percentile=0.95,
        refinement_sequence=configs.ICASSP2018_REFINEMENT_SEQUENCE)
    main_clusterer = spectral_clusterer.SpectralClusterer(
        refinement_options=refinement_options)
    self.multi_stage = multi_stage_clusterer.MultiStageClusterer(
      main_clusterer=main_clusterer,
      fallback_threshold=0.5,
      L=3,
      U1=5,
      U2=7
    )

  def test_single_input(self):
    embedding = np.array([[1, 2]])
    labels = self.multi_stage.streaming_predict(embedding)
    expected = np.array([0])
    np.testing.assert_equal(expected, labels)

  def test_fallback(self):
    embeddings = [[1, 2], [3, -1]]
    for embedding in embeddings:
      labels = self.multi_stage.streaming_predict(np.array(embedding))
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 1])
    np.testing.assert_equal(expected, labels)

  def test_main(self):
    embeddings = [
      [1, 2],
      [3, -1],
      [1, 1],
      [-2, -1],
      ]
    for embedding in embeddings:
      labels = self.multi_stage.streaming_predict(np.array(embedding))
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 0, 0, 1])
    np.testing.assert_equal(expected, labels)

  def test_pre(self):
    embeddings = [
      [1, 2],
      [3, -1],
      [1, 1],
      [-2, -1],
      [0, 1],
      [-2, 0],
      ]
    for embedding in embeddings:
      labels = self.multi_stage.streaming_predict(np.array(embedding))
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 1, 0, 2, 3, 2])
    np.testing.assert_equal(expected, labels)

  def test_compression(self):
    embeddings = [
      [1, 2],
      [3, -1],
      [1, 1],
      [-2, -1],
      [0, 1],
      [-2, 0],
      [1, 2],
      [3, -1],
      ]
    for embedding in embeddings:
      labels = self.multi_stage.streaming_predict(np.array(embedding))
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 1, 0, 2, 3, 2, 0, 1])
    np.testing.assert_equal(expected, labels)

  def test_compression_order_based_deflicker(self):
    embeddings = [
      [1, 2],
      [3, -1],
      [1, 1],
      [-2, -1],
      [0, 1],
      [-2, 0],
      [1, 2],
      [3, -1],
      ]
    self.multi_stage.deflicker = multi_stage_clusterer.Deflicker.OrderBased
    for embedding in embeddings:
      labels = self.multi_stage.streaming_predict(np.array(embedding))
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 1, 0, 2, 3, 2, 0, 1])
    np.testing.assert_equal(expected, labels)

  def test_compression_hungarian_deflicker(self):
    embeddings = [
      [1, 2],
      [3, -1],
      [1, 1],
      [-2, -1],
      [0, 1],
      [-2, 0],
      [1, 2],
      [3, -1],
      ]
    self.multi_stage.deflicker = multi_stage_clusterer.Deflicker.Hungarian
    for embedding in embeddings:
      labels = self.multi_stage.streaming_predict(np.array(embedding))
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 1, 0, 2, 3, 2, 0, 1])
    np.testing.assert_equal(expected, labels)

  def test_double_compression(self):
    embeddings = [
      [1, 2],
      [3, -1],
      [1, 1],
      [-2, -1],
      [0, 1],
      [-2, 0],
      [1, 2],
      [3, -1],
      [1, 1],
      [-2, -1],
      ]
    for embedding in embeddings:
      labels = self.multi_stage.streaming_predict(np.array(embedding))
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 1, 0, 2, 3, 2, 0, 1, 0, 2])
    np.testing.assert_equal(expected, labels)

  def test_many_compression(self):
    embeddings = [
      [1, 2],
      [3, -1],
      [1, 1],
      [-2, -1],
      [0, 1],
      [-2, 0],
      [1, 2],
      [3, -1],
      [1, 1],
      [-2, -1],
      [0, 1],
      [-2, 0],
      [1, 2],
      [3, -1],
      [1, 1],
      [-2, -1],
      ]
    for embedding in embeddings:
      labels = self.multi_stage.streaming_predict(np.array(embedding))
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0, 1, 0, 2, 3, 2, 0, 1, 0, 2, 3, 2, 0, 1, 0, 2])
    np.testing.assert_equal(expected, labels)

  def test_1000by6_matrix(self):
    matrix = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 100 +
                      [[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]] * 200 +
                      [[0.0, 0.0, 2.0, 0.0, 0.0, 0.0]] * 300 +
                      [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]] * 400)
    noisy = np.random.rand(1000, 6) * 2 - 1
    matrix = matrix + noisy * 0.02
    refinement_options = refinement.RefinementOptions(
        gaussian_blur_sigma=0,
        p_percentile=0.2,
        refinement_sequence=configs.ICASSP2018_REFINEMENT_SEQUENCE)
    main_clusterer = spectral_clusterer.SpectralClusterer(
        refinement_options=refinement_options, stop_eigenvalue=0.01)
    multi_stage = multi_stage_clusterer.MultiStageClusterer(
      main_clusterer=main_clusterer,
      fallback_threshold=0.5,
      L=50,
      U1=200,
      U2=400
    )
    for embedding in matrix:
      labels = multi_stage.streaming_predict(embedding)
    labels = utils.enforce_ordered_labels(labels)
    expected = np.array([0] * 100 + [1] * 200 + [2] * 300 + [3] * 400)
    np.testing.assert_equal(expected, labels)

  def test_reset_and_validation_errors(self):
    self.multi_stage.streaming_predict(np.array([1.0, 2.0]))
    self.assertEqual((1, 2), self.multi_stage.cache.shape)
    self.multi_stage.reset()
    self.assertIsNone(self.multi_stage.cache)
    self.assertEqual(0, self.multi_stage.num_embeddings)

    with self.assertRaises(ValueError):
      multi_stage_clusterer.match_labels(
          np.array([0, 1, 0]), np.array([0]))

    bad_main = spectral_clusterer.SpectralClusterer(max_spectral_size=50)
    with self.assertRaises(ValueError):
      multi_stage_clusterer.MultiStageClusterer(main_clusterer=bad_main)

    main = spectral_clusterer.SpectralClusterer()
    with self.assertRaises(ValueError):
      multi_stage_clusterer.MultiStageClusterer(main_clusterer=main, L=-1)
    with self.assertRaises(ValueError):
      multi_stage_clusterer.MultiStageClusterer(
          main_clusterer=main, L=10, U1=5, U2=20)
    with self.assertRaises(ValueError):
      multi_stage_clusterer.MultiStageClusterer(
          main_clusterer=main, L=5, U1=10, U2=10)

  def test_constrained_streaming_and_weighted_compression(self):
    # Test Stage 0 single-speaker shortcut, streaming turn constraints,
    # weighted dynamic compression, and streaming_predict_sequence.
    from spectralcluster import constraint
    from spectralcluster import laplacian
    ref_opts = refinement.RefinementOptions(
        p_percentile=0.6,
        thresholding_type=refinement.ThresholdType.Percentile,
        thresholding_with_binarization=True,
        thresholding_preserve_diagonal=True,
        symmetrize_type=refinement.SymmetrizeType.Average,
        refinement_sequence=configs.TURNTODIARIZE_REFINEMENT_SEQUENCE)
    c_opts = constraint.ConstraintOptions(
        constraint_name=constraint.ConstraintName.ConstraintPropagation,
        apply_before_refinement=True,
        constraint_propagation_alpha=0.4)
    main = spectral_clusterer.SpectralClusterer(
        min_clusters=2,
        max_clusters=2,
        refinement_options=ref_opts,
        constraint_options=c_opts,
        laplacian_type=laplacian.LaplacianType.GraphCut,
        row_wise_renorm=True)

    # Stage 0 shortcut: no turn score > threshold -> single speaker.
    ms_stage0 = multi_stage_clusterer.MultiStageClusterer(
        main_clusterer=main,
        L=2,
        U1=6,
        U2=10,
        constraint_threshold=1.0,
        turn_only_single_speaker=True)
    x_short = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
    ])
    labels_s0 = ms_stage0.streaming_predict_sequence(
        x_short, speaker_turn_scores=[0.0, 0.0, 0.5])
    np.testing.assert_equal(np.zeros(3, dtype=int), labels_s0)

    # Constrained streaming across fallback -> main -> pre -> compression.
    ms = multi_stage_clusterer.MultiStageClusterer(
        main_clusterer=main,
        L=2,
        U1=5,
        U2=8,
        deflicker=multi_stage_clusterer.Deflicker.Hungarian,
        weighted_compression=True,
        constraint_threshold=1.0)
    rng = np.random.default_rng(0)
    base = np.array([[1.0, 0.0]] * 6 + [[0.0, 1.0]] * 6)
    embs = base + 0.05 * rng.normal(size=base.shape)
    scores = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    labels = utils.enforce_ordered_labels(
        ms.streaming_predict_sequence(embs, speaker_turn_scores=scores))
    expected = np.array([0] * 6 + [1] * 6)
    np.testing.assert_equal(expected, labels)

    # Negative turn score and length mismatch raise ValueError.
    with self.assertRaises(ValueError):
      ms.streaming_predict(np.array([1.0, 0.0]), speaker_turn_score=-1.0)
    with self.assertRaises(ValueError):
      ms.streaming_predict_sequence(embs, speaker_turn_scores=[0.0])

  def test_weighted_ward_compress_parity_and_streaming_balance(self):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(40, 8))
    w = rng.integers(1, 15, size=40).astype(np.float64)

    # Naive reference Lance-Williams Ward with full argmin scan.
    unit = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), utils.EPS)
    sq_d = np.maximum(2.0 * (1.0 - np.clip(unit @ unit.T, -1.0, 1.0)), 0.0)
    ww = w.copy()
    cost = (ww[:, None] * ww[None, :]) / (ww[:, None] + ww[None, :]) * sq_d
    np.fill_diagonal(cost, np.inf)
    active = np.ones(40, dtype=bool)
    members = [[i] for i in range(40)]
    for _ in range(20):
      a, b = divmod(int(np.argmin(cost)), 40)
      if a > b:
        a, b = b, a
      wa, wb = ww[a], ww[b]
      wab = wa + wb
      d_ab = sq_d[a, b]
      nsd = np.maximum(
          ((wa + ww) * sq_d[a] + (wb + ww) * sq_d[b] - ww * d_ab) / (wab + ww),
          0.0)
      sq_d[a] = sq_d[:, a] = nsd
      sq_d[a, a] = 0.0
      ww[a] = wab
      members[a].extend(members[b])
      members[b] = []
      active[b] = False
      nc = (wab * ww) / (wab + ww) * nsd
      nc[~active] = np.inf
      nc[a] = np.inf
      cost[a] = cost[:, a] = nc
      cost[b, :] = cost[:, b] = np.inf
    ref_labels = np.empty(40, dtype=int)
    cid = 0
    for i in range(40):
      if active[i]:
        for idx in members[i]:
          ref_labels[idx] = cid
        cid += 1

    fast_labels = multi_stage_clusterer.weighted_ward_compress(x, w, 20)
    np.testing.assert_equal(
        utils.enforce_ordered_labels(ref_labels),
        utils.enforce_ordered_labels(fast_labels))

    # Edge cases: n <= n_clusters, weights=None, invalid args.
    np.testing.assert_equal(
        np.arange(10),
        multi_stage_clusterer.weighted_ward_compress(x[:10], None, 20))
    with self.assertRaises(ValueError):
      multi_stage_clusterer.weighted_ward_compress(x, w, 0)
    with self.assertRaises(ValueError):
      multi_stage_clusterer.weighted_ward_compress(x, w[:5], 10)
    with self.assertRaises(TypeError):
      multi_stage_clusterer.MultiStageClusterer(
          main_clusterer=configs.SpectralClusterer.from_preset("diarization"),
          pre_clusterer_type="ward")  # pytype: disable=wrong-arg-types

    # Repeated dynamic compression with outliers preserves balanced weights
    # and recovers exact 4 speakers.
    centers = np.eye(4, 12)
    clean = np.vstack([c + 0.06 * rng.normal(size=(30, 12)) for c in centers])
    outliers = rng.normal(size=(12, 12))
    stream = np.vstack([clean, outliers])
    ms = multi_stage_clusterer.MultiStageClusterer.from_preset(
        "diarization", L=16, U1=40, U2=60)
    labels = ms.streaming_predict_sequence(stream)
    clean_labels = utils.enforce_ordered_labels(labels[:120])
    expected = np.repeat(np.arange(4), 30)
    np.testing.assert_equal(expected, clean_labels)
    # No single centroid should swallow an entire speaker under WeightedWard.
    assert ms._cache_weights is not None
    max_w = float(np.max(ms._cache_weights[:ms._cache_len]))
    self.assertLess(max_w, 20.0)

    # weights=None branch on n > n_clusters.
    unweighted_labels = multi_stage_clusterer.weighted_ward_compress(
        x[:25], None, 10)
    self.assertEqual(10, len(np.unique(unweighted_labels)))

    # Cache setter, empty sequence, invalid sequence shape, and buffer growth.
    ms.cache = None
    self.assertIsNone(ms.cache)
    ms.cache = np.ones((4, 12))
    self.assertIsNotNone(ms.cache)
    assert ms.cache is not None
    self.assertEqual((4, 12), ms.cache.shape)
    self.assertEqual(
        (0,), ms.streaming_predict_sequence(np.zeros((0, 12))).shape)
    with self.assertRaises(ValueError):
      ms.streaming_predict_sequence(np.zeros((12,)))
    ms.reset()
    for _ in range(ms.U2 + 2):
      ms._append_cache(np.ones(4))
    self.assertEqual(ms.U2 + 2, ms._cache_len)

  def test_recluster_every_stride_and_flush_parity(self):
    rng = np.random.default_rng(19)
    centers = np.eye(3, 12)
    stream = np.vstack([
        centers[0] + 0.06 * rng.normal(size=(35, 12)),
        centers[1] + 0.06 * rng.normal(size=(35, 12)),
        centers[2] + 0.06 * rng.normal(size=(35, 12)),
        centers[0] + 0.06 * rng.normal(size=(20, 12)),
    ])
    stream /= np.linalg.norm(stream, axis=1, keepdims=True)

    ms_s1 = multi_stage_clusterer.MultiStageClusterer.from_preset(
        "diarization", L=16, U1=40, U2=60, recluster_every=1)
    ms_s5 = multi_stage_clusterer.MultiStageClusterer.from_preset(
        "diarization", L=16, U1=40, U2=60, recluster_every=5)

    y_s1 = utils.enforce_ordered_labels(
        ms_s1.streaming_predict_sequence(stream))
    y_s5 = utils.enforce_ordered_labels(
        ms_s5.streaming_predict_sequence(stream))
    # Final flushed sequence matches stride=1 exactly and recovers all 3 spks.
    np.testing.assert_equal(y_s1, y_s5)
    expected = np.array([0] * 35 + [1] * 35 + [2] * 35 + [0] * 20)
    np.testing.assert_equal(expected, y_s5)

    # Manual step-by-step + explicit flush() + empty flush().
    ms_s5.reset()
    self.assertEqual((0,), ms_s5.flush().shape)
    for i in range(stream.shape[0]):
      cur = ms_s5.streaming_predict(stream[i])
      self.assertEqual((i + 1,), cur.shape)
    flushed = utils.enforce_ordered_labels(ms_s5.flush())
    np.testing.assert_equal(expected, flushed)
    # Second flush is an idempotent no-op.
    np.testing.assert_equal(
        ms_s5.previous_output, ms_s5.flush())

    with self.assertRaises(ValueError):
      multi_stage_clusterer.MultiStageClusterer.from_preset(
          "diarization", recluster_every=0)


if __name__ == "__main__":
  unittest.main()
