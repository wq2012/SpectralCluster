"""Tests for affinity matrix construction functions."""

import unittest

import numpy as np
from scipy import sparse
from spectralcluster import affinity


class TestAffinityFunctions(unittest.TestCase):
  """Tests for built-in affinity kernels."""

  def setUp(self):
    super().setUp()
    rng = np.random.default_rng(42)
    c0 = np.array([1.0, 0.0, 0.0]) + 0.05 * rng.normal(size=(15, 3))
    c1 = np.array([0.0, 1.0, 0.0]) + 0.05 * rng.normal(size=(15, 3))
    self.x = np.vstack([c0, c1])

  def test_cosine_and_raw_cosine(self):
    a_cos = affinity.compute_cosine_affinity(self.x)
    a_raw = affinity.compute_raw_cosine_affinity(self.x)
    a_clip = affinity.compute_raw_cosine_affinity(self.x, clip_negative=True)
    self.assertEqual((30, 30), a_cos.shape)
    np.testing.assert_allclose(a_cos, (a_raw + 1.0) / 2.0, atol=1e-6)
    self.assertTrue(np.all(a_clip >= 0.0))

  def test_rbf_affinity(self):
    a_auto = affinity.compute_rbf_affinity(self.x)
    a_fixed = affinity.compute_rbf_affinity(self.x, gamma=1.0)
    self.assertEqual((30, 30), a_auto.shape)
    self.assertEqual((30, 30), a_fixed.shape)
    np.testing.assert_allclose(np.diag(a_auto), np.ones(30))
    np.testing.assert_allclose(a_auto, a_auto.T)
    with self.assertRaises(ValueError):
      affinity.compute_rbf_affinity(self.x, gamma=0.0)

  def test_self_tuning_dense_sparse_and_duplicates(self):
    a_dense = affinity.compute_self_tuning_affinity(
        self.x, n_neighbors=8, local_scale_k=4, sparse_output=False)
    a_sparse = affinity.compute_self_tuning_affinity(
        self.x, n_neighbors=8, local_scale_k=4, sparse_output=True)
    self.assertTrue(sparse.issparse(a_sparse))
    np.testing.assert_allclose(a_dense, a_sparse.toarray(), atol=1e-12)
    np.testing.assert_allclose(a_dense, a_dense.T)

    # Mutual self-tuning should be <= symmetric average.
    a_mut = affinity.compute_self_tuning_affinity(
        self.x, n_neighbors=8, local_scale_k=4, mutual=True)
    self.assertTrue(np.all(a_mut <= a_dense + 1e-12))

    # Duplicate points must not produce NaN/Inf.
    dups = np.vstack([np.ones((6, 3)), np.zeros((6, 3))])
    a_dup = affinity.compute_self_tuning_affinity(dups, n_neighbors=4)
    self.assertTrue(np.all(np.isfinite(a_dup)))

    # Edge sizes N=0 and N=1.
    self.assertEqual(
        (0, 0),
        affinity.compute_self_tuning_affinity(np.zeros((0, 3))).shape)
    self.assertEqual(
        (1, 1),
        affinity.compute_self_tuning_affinity(np.ones((1, 3))).shape)

    with self.assertRaises(ValueError):
      affinity.compute_self_tuning_affinity(self.x, n_neighbors=0)
    with self.assertRaises(ValueError):
      affinity.compute_self_tuning_affinity(self.x, local_scale_k=0)

  def test_knn_and_factory(self):
    a_knn = affinity.compute_knn_affinity(
        self.x, n_neighbors=6, mutual=False, metric="cosine")
    a_mknn = affinity.compute_knn_affinity(
        self.x, n_neighbors=6, mutual=True, metric="euclidean",
        sparse_output=True)
    self.assertEqual((30, 30), a_knn.shape)
    self.assertTrue(sparse.issparse(a_mknn))
    np.testing.assert_allclose(a_knn, a_knn.T)

    for atype in affinity.AffinityType:
      fn = affinity.make_affinity_function(atype)
      mat = fn(self.x)
      self.assertEqual((30, 30), mat.shape)

    with self.assertRaises(TypeError):
      affinity.make_affinity_function(
          "cosine")  # pytype: disable=wrong-arg-types

  def test_vmf_affinity_dense_sparse_chunked_and_errors(self):
    a_sparse = affinity.compute_vmf_affinity(
        self.x, temperature=0.09, n_neighbors=8, adaptive_neighbors=False,
        sparse_output=True)
    a_dense = affinity.compute_vmf_affinity(
        self.x, temperature=0.09, n_neighbors=8, adaptive_neighbors=False,
        sparse_output=False)
    self.assertTrue(sparse.issparse(a_sparse))
    np.testing.assert_allclose(a_dense, a_sparse.toarray(), atol=1e-12)
    np.testing.assert_allclose(a_dense, a_dense.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(a_dense), np.zeros(30))

    # Mutual edges are bounded above by symmetric average edges.
    a_mut = affinity.compute_vmf_affinity(
        self.x, temperature=0.09, n_neighbors=8, adaptive_neighbors=False,
        mutual=True, sparse_output=False)
    self.assertTrue(np.all(a_mut <= a_dense + 1e-12))

    # Chunked float32 path (N > 512) matches symmetry & finiteness.
    rng = np.random.default_rng(7)
    x_big = rng.normal(size=(600, 16))
    a_big = affinity.compute_vmf_affinity(x_big, sparse_output=True)
    self.assertEqual((600, 600), a_big.shape)
    self.assertTrue(np.all(np.isfinite(a_big.data)))
    diff_sym = a_big - a_big.T
    self.assertTrue(
        diff_sym.nnz == 0 or float(np.max(np.abs(diff_sym.data))) <= 1e-12)

    # Edge cases N=0, N=1, N=2 and invalid arguments.
    self.assertEqual(
        (0, 0),
        affinity.compute_vmf_affinity(np.zeros((0, 3))).shape)
    self.assertEqual(
        (1, 1),
        affinity.compute_vmf_affinity(np.ones((1, 3))).shape)
    a_two = affinity.compute_vmf_affinity(
        self.x[:2], sparse_output=False)
    self.assertEqual((2, 2), a_two.shape)
    self.assertGreater(a_two[0, 1], 0.0)

    with self.assertRaises(ValueError):
      affinity.compute_vmf_affinity(self.x, temperature=0.0)
    with self.assertRaises(ValueError):
      affinity.compute_vmf_affinity(self.x, n_neighbors=0)
    with self.assertRaises(ValueError):
      affinity.compute_vmf_affinity(self.x, min_neighbors=0)

  def test_pluggable_neighbors_fn_hook(self):
    from sklearn import neighbors as sk_neighbors

    def _sklearn_cos_with_self(emb, k):
      nn = sk_neighbors.NearestNeighbors(n_neighbors=k, metric="cosine")
      nn.fit(emb)
      return nn.kneighbors(emb)

    def _sklearn_cos_no_self(emb, k):
      nn = sk_neighbors.NearestNeighbors(
          n_neighbors=min(k + 1, emb.shape[0]), metric="cosine")
      nn.fit(emb)
      d, idx = nn.kneighbors(emb)
      return d[:, 1:], idx[:, 1:]

    # Exact parity on compute_self_tuning_affinity & compute_knn_affinity.
    st_ref = affinity.compute_self_tuning_affinity(
        self.x, n_neighbors=8, local_scale_k=4, metric="cosine",
        sparse_output=False)
    st_hook = affinity.compute_self_tuning_affinity(
        self.x, n_neighbors=8, local_scale_k=4, metric="cosine",
        sparse_output=False, neighbors_fn=_sklearn_cos_with_self)
    st_noself = affinity.compute_self_tuning_affinity(
        self.x, n_neighbors=8, local_scale_k=4, metric="cosine",
        sparse_output=False, neighbors_fn=_sklearn_cos_no_self)
    np.testing.assert_allclose(st_ref, st_hook, atol=1e-12)
    np.testing.assert_allclose(st_ref, st_noself, atol=1e-12)

    knn_ref = affinity.compute_knn_affinity(
        self.x, n_neighbors=6, metric="cosine", sparse_output=False)
    knn_hook = affinity.compute_knn_affinity(
        self.x, n_neighbors=6, metric="cosine", sparse_output=False,
        neighbors_fn=_sklearn_cos_with_self)
    np.testing.assert_allclose(knn_ref, knn_hook, atol=1e-12)

    vmf_ref = affinity.compute_vmf_affinity(
        self.x, temperature=0.09, n_neighbors=8, adaptive_neighbors=False,
        sparse_output=False)
    vmf_hook = affinity.compute_vmf_affinity(
        self.x, temperature=0.09, n_neighbors=8, adaptive_neighbors=False,
        sparse_output=False, neighbors_fn=_sklearn_cos_with_self)
    np.testing.assert_allclose(vmf_ref, vmf_hook, atol=1e-12)

    # Self-loop at non-zero column is also stripped cleanly.
    def _unsorted_with_self(emb, k):
      d, idx = _sklearn_cos_with_self(emb, k)
      return d[:, ::-1], idx[:, ::-1]

    vmf_unsorted = affinity.compute_vmf_affinity(
        self.x, temperature=0.09, n_neighbors=8, adaptive_neighbors=False,
        sparse_output=False, neighbors_fn=_unsorted_with_self)
    np.testing.assert_allclose(vmf_ref, vmf_unsorted, atol=1e-12)

    # Invalid neighbors_fn return shapes raise ValueError.
    with self.assertRaises(ValueError):
      affinity.compute_vmf_affinity(
          self.x, neighbors_fn=lambda emb, k: (np.zeros(emb.shape[0]),
                                               np.zeros(emb.shape[0])))
    with self.assertRaises(ValueError):
      affinity.compute_vmf_affinity(
          self.x, neighbors_fn=lambda emb, k: (np.zeros((2, 2)),
                                               np.zeros((2, 2), dtype=int)))


if __name__ == "__main__":
  unittest.main()
