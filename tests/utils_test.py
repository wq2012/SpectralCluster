import unittest

import numpy as np
from scipy import sparse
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

  def test_regularized_ratio_eigengap(self):
    # Near-zero disconnected eigenvalue followed by true gap at K=4.
    # Plain Ratio blows up at K=2 (0.005 / 1e-7), whereas RegularizedRatio
    # cleanly picks K=4.
    eigs = np.array([0.0, 1e-7, 0.005, 0.015, 0.25, 0.40, 0.55])
    k_plain, _ = utils.compute_number_of_clusters(
        eigs, eigengap_type=utils.EigenGapType.Ratio, descend=False)
    k_reg, _ = utils.compute_number_of_clusters(
        eigs, eigengap_type=utils.EigenGapType.RegularizedRatio,
        descend=False, eigengap_reg=0.02, min_clusters=1)
    self.assertEqual(2, k_plain)
    self.assertEqual(4, k_reg)

    # Large Fiedler eigenvalue (single tight cluster) picks K=1 when
    # min_clusters=1.
    eigs_single = np.array([0.0, 0.48, 0.52, 0.58, 0.65])
    k_single, _ = utils.compute_number_of_clusters(
        eigs_single, eigengap_type=utils.EigenGapType.RegularizedRatio,
        descend=False, eigengap_reg=0.02, min_clusters=1)
    self.assertEqual(1, k_single)

    # Descending RegularizedRatio on affinity eigenvalues.
    eigs_desc = np.array([1.0, 0.95, 0.90, 0.20, 0.15, 0.10])
    k_desc, _ = utils.compute_number_of_clusters(
        eigs_desc, eigengap_type=utils.EigenGapType.RegularizedRatio,
        descend=True, eigengap_reg=0.02)
    self.assertEqual(3, k_desc)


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

  def test_get_weighted_centroids(self):
    embeddings = np.array([[0.0, 0.0], [10.0, 20.0], [3.0, 6.0]])
    labels = np.array([0, 0, 1])
    weights = np.array([3.0, 1.0, 2.0])
    centroids = utils.get_cluster_centroids(embeddings, labels, weights=weights)
    expected = np.array([[2.5, 5.0], [3.0, 6.0]])
    np.testing.assert_allclose(expected, centroids)


class TestTruncatedEigensolver(unittest.TestCase):
  """Tests for truncated symmetric eigensolver parity."""

  def test_truncated_parity_evr_and_eigsh(self):
    rng = np.random.default_rng(42)
    for n in (150, 450):
      centers = rng.normal(size=(4, 16))
      y = rng.integers(0, 4, size=n)
      x = centers[y] + 0.25 * rng.normal(size=(n, 16))
      aff = utils.compute_affinity_matrix(x)
      # Descending parity (Affinity).
      w_full, _ = utils.compute_sorted_eigenvectors(aff, descend=True)
      w_trunc, v_trunc = utils.compute_sorted_eigenvectors(
          aff, descend=True, max_eigenvectors=6)
      self.assertEqual((6,), w_trunc.shape)
      self.assertEqual((n, 6), v_trunc.shape)
      np.testing.assert_allclose(w_full[:6], w_trunc, atol=1e-10)

      # Ascending parity (Normalized Laplacian) + compute_max_eigenvalue.
      deg = np.sum(aff, axis=1)
      inv_sd = 1.0 / (np.sqrt(deg) + utils.EPS)
      lap = inv_sd[:, None] * (np.diag(deg) - aff) * inv_sd[None, :]
      lap = 0.5 * (lap + lap.T)
      w_lfull, _ = utils.compute_sorted_eigenvectors(lap, descend=False)
      w_ltrunc, v_ltrunc = utils.compute_sorted_eigenvectors(
          lap, descend=False, max_eigenvectors=6)
      self.assertEqual((6,), w_ltrunc.shape)
      self.assertEqual((n, 6), v_ltrunc.shape)
      np.testing.assert_allclose(w_lfull[:6], w_ltrunc, atol=1e-10)
      max_ev = utils.compute_max_eigenvalue(lap)
      self.assertAlmostEqual(float(w_lfull[-1]), max_ev, places=8)

      # NormalizedDiff parity with max_eigenvalue.
      k_full, g_full = utils.compute_number_of_clusters(
          w_lfull,
          max_clusters=5,
          eigengap_type=utils.EigenGapType.NormalizedDiff,
          descend=False)
      k_trunc, g_trunc = utils.compute_number_of_clusters(
          w_ltrunc,
          max_clusters=5,
          eigengap_type=utils.EigenGapType.NormalizedDiff,
          descend=False,
          max_eigenvalue=max_ev)
      self.assertEqual(k_full, k_trunc)
      self.assertAlmostEqual(g_full, g_trunc, places=8)

  def test_min_max_eigenvalues_sparse_dense_and_disconnected(self):
    self.assertEqual(0.0, utils.compute_max_eigenvalue(np.zeros((0, 0))))
    self.assertEqual(0.0, utils.compute_min_eigenvalue(np.zeros((0, 0))))

    # Small sparse (n < 8, falls back to dense eigh) and larger sparse (n >= 8).
    for n in (5, 24):
      rng = np.random.default_rng(n)
      a = rng.normal(size=(n, n))
      sym = 0.5 * (a + a.T)
      sp_sym = sparse.csr_matrix(sym)
      eigs = np.linalg.eigvalsh(sym)
      self.assertAlmostEqual(
          float(eigs[-1]), utils.compute_max_eigenvalue(sp_sym), places=6)
      self.assertAlmostEqual(
          float(eigs[0]), utils.compute_min_eigenvalue(sp_sym), places=6)
      self.assertAlmostEqual(
          float(eigs[0]), utils.compute_min_eigenvalue(sym), places=6)

    # Asymmetric dense matrices.
    asym = np.array([[1.0, 2.0], [0.5, 3.0]])
    asym_eigs = np.linalg.eigvals(asym).real
    self.assertAlmostEqual(
        float(np.max(asym_eigs)), utils.compute_max_eigenvalue(asym), places=6)
    self.assertAlmostEqual(
        float(np.min(asym_eigs)), utils.compute_min_eigenvalue(asym), places=6)

    # Large sparse symmetric (n >= 256) connected eigsh path (both descend and
    # shifted ascend) + disconnected sparse with a singleton component (n=1).
    n_big = 260
    diag = np.full(n_big, 0.5)
    off = np.full(n_big - 1, 0.25)
    lap_sp = sparse.diags([off, diag, off], offsets=[-1, 0, 1], format="csr")
    w_desc, v_desc = utils.compute_sorted_eigenvectors(
        lap_sp, descend=True, max_eigenvectors=4)
    w_asc, v_asc = utils.compute_sorted_eigenvectors(
        lap_sp, descend=False, max_eigenvectors=4)
    full_eigs = np.linalg.eigvalsh(lap_sp.toarray())
    np.testing.assert_allclose(full_eigs[-4:][::-1], w_desc, atol=1e-5)
    np.testing.assert_allclose(full_eigs[:4], w_asc, atol=1e-5)
    self.assertEqual((n_big, 4), v_desc.shape)
    self.assertEqual((n_big, 4), v_asc.shape)

    # Disconnected sparse graph with singleton node 0 + 3-node clique.
    block = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.5, 0.2, 0.2],
        [0.0, 0.2, 0.5, 0.2],
        [0.0, 0.2, 0.2, 0.5],
    ])
    w_dis, _ = utils.compute_sorted_eigenvectors(
        sparse.csr_matrix(block), descend=False, max_eigenvectors=3)
    np.testing.assert_allclose(
        np.linalg.eigvalsh(block)[:3], w_dis, atol=1e-8)

    # Large dense symmetric compute_min_eigenvalue (n >= 400).
    n_l = 410
    d_l = np.eye(n_l) * 0.8 + 0.05 * np.eye(n_l, k=1) + 0.05 * np.eye(n_l, k=-1)
    self.assertAlmostEqual(
        float(np.linalg.eigvalsh(d_l)[0]),
        utils.compute_min_eigenvalue(d_l),
        places=5)


class TestRepeatedEigenvalues(unittest.TestCase):
  """Tests that no copies of (almost) repeated eigenvalues are missed."""

  def _normalized_similarity(self, n, n_clusters, coupling, seed):
    rng = np.random.default_rng(seed)
    labels = np.sort(
        np.r_[np.arange(n_clusters), rng.integers(n_clusters,
                                                  size=n - n_clusters)])
    noise = rng.random((n, n))
    noise = noise + noise.T
    affinity = np.where(
        labels[:, None] == labels[None, :], 1 - 0.15 * noise, coupling * noise)
    np.fill_diagonal(affinity, 1.0)
    scale = 1.0 / np.sqrt(affinity.sum(axis=1))
    return scale[:, None] * affinity * scale[None, :]

  def test_separated_clusters(self):
    for n, n_clusters in ((380, 12), (450, 8), (450, 12), (600, 16)):
      for coupling in (0.0, 1e-12, 1e-4):
        for seed in range(3):
          similarity = self._normalized_similarity(
              n, n_clusters, coupling, seed)
          expected = np.linalg.eigvalsh(similarity)[::-1][:n_clusters + 2]
          for matrix in (similarity, sparse.csr_matrix(similarity)):
            with self.subTest(
                n=n, n_clusters=n_clusters, coupling=coupling, seed=seed,
                is_sparse=sparse.issparse(matrix)):
              w, v = utils.compute_sorted_eigenvectors(
                  matrix, max_eigenvectors=n_clusters + 2)
              np.testing.assert_allclose(w, expected, atol=1e-6)
              np.testing.assert_allclose(
                  v.T @ v, np.eye(n_clusters + 2), atol=1e-6)
              np.testing.assert_allclose(similarity @ v, v * w, atol=1e-5)

              # The same eigenvalues, from the other end of the Laplacian.
              laplacian = (
                  sparse.eye(n, format="csr") - matrix
                  if sparse.issparse(matrix) else np.eye(n) - matrix)
              w, _ = utils.compute_sorted_eigenvectors(
                  laplacian, descend=False, max_eigenvectors=n_clusters + 2)
              np.testing.assert_allclose(w, 1.0 - expected, atol=1e-6)

  def test_identical_ring_blocks_and_edge_cases(self):
    """Verify fresh orthogonal probes catch multiplicities on identical blocks.
    """
    n_clusters, per_c = 12, 40
    ring = np.zeros((per_c, per_c), dtype=np.float64)
    for i in range(per_c):
      ring[i, i] = 1.0
      for d in (1, 2):
        ring[i, (i + d) % per_c] = 1.0
        ring[i, (i - d) % per_c] = 1.0
    aff = sparse.block_diag(
        [sparse.csr_matrix(ring) for _ in range(n_clusters)],
        format="csr").toarray()
    aff = np.where(aff > 0.0, aff, 1e-12)
    scale = 1.0 / np.sqrt(aff.sum(axis=1))
    sim = scale[:, None] * aff * scale[None, :]
    expected = np.linalg.eigvalsh(sim)[::-1][:16]

    for matrix in (sim, sparse.csr_matrix(sim)):
      w, v = utils.compute_sorted_eigenvectors(matrix, max_eigenvectors=16)
      np.testing.assert_allclose(w, expected, atol=1e-6)
      np.testing.assert_allclose(v.T @ v, np.eye(16), atol=1e-6)
      np.testing.assert_allclose(sim @ v, v * w, atol=1e-5)

    # Edge cases: multiplicity > k, k=1, identity, negative-definite, zero mat.
    many_blocks = self._normalized_similarity(500, 25, 1e-12, seed=0)
    w_many, v_many = utils.compute_sorted_eigenvectors(
        many_blocks, max_eigenvectors=16)
    np.testing.assert_allclose(w_many, np.ones(16), atol=1e-6)
    np.testing.assert_allclose(v_many.T @ v_many, np.eye(16), atol=1e-6)

    w_one, v_one = utils.compute_sorted_eigenvectors(
        many_blocks, max_eigenvectors=1)
    np.testing.assert_allclose(w_one, np.array([1.0]), atol=1e-6)
    self.assertEqual(v_one.shape, (500, 1))

    for special in (np.eye(400), -np.eye(400), np.zeros((400, 400))):
      w_sp, v_sp = utils.compute_sorted_eigenvectors(
          special, max_eigenvectors=6)
      exp_sp = np.linalg.eigvalsh(special)[::-1][:6]
      np.testing.assert_allclose(w_sp, exp_sp, atol=1e-6)
      np.testing.assert_allclose(v_sp.T @ v_sp, np.eye(6), atol=1e-6)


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
