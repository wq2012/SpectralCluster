import unittest
import numpy as np
from spectralcluster import constraint

IntegrationType = constraint.IntegrationType


class TestAffinityIntegration(unittest.TestCase):
  """Tests for the AffinityIntegration class."""

  def test_3by3_matrix(self):
    affinity = np.array([[1, 0.25, 0], [0.31, 1, 0], [0, 0, 1]])
    constraint_matrix = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 0]])
    adjusted_affinity = constraint.AffinityIntegration(
        integration_type=IntegrationType.Max).adjust_affinity(
            affinity, constraint_matrix)
    expected = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]])
    np.testing.assert_allclose(
        np.array(adjusted_affinity), np.array(expected), atol=0.01)

  def test_3by3_matrix_average_and_options(self):
    affinity = np.array([[1.0, 0.2, 0.0], [0.4, 1.0, 0.0], [0.0, 0.0, 1.0]])
    constraint_matrix = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 0]])
    adjusted_affinity = constraint.AffinityIntegration(
        integration_type=IntegrationType.Average).adjust_affinity(
            affinity, constraint_matrix)
    expected = np.array([[1.0, 0.6, 0.0], [0.7, 1.0, 0.0], [0.0, 0.0, 0.5]])
    np.testing.assert_allclose(adjusted_affinity, expected, atol=0.01)

    options = constraint.ConstraintOptions(
        constraint_name=constraint.ConstraintName.AffinityIntegration,
        apply_before_refinement=False)
    np.testing.assert_allclose(
        options.constraint_operator.adjust_affinity(
            affinity, constraint_matrix),
        np.maximum(affinity, constraint_matrix))

    with self.assertRaises(ValueError):
      constraint.ConstraintOptions(  # pytype: disable=wrong-arg-types
          constraint_name="invalid", apply_before_refinement=False)

    with self.assertRaises(ValueError):
      constraint.AffinityIntegration(  # pytype: disable=wrong-arg-types
          integration_type="invalid").adjust_affinity(
              affinity, constraint_matrix)

  def test_3by3_matrix_cannot_link_and_mixed(self):
    affinity = np.array([
        [1.0, 0.8, 0.4],
        [0.8, 1.0, 0.2],
        [0.4, 0.2, 1.0],
    ])
    # Must-Link (1, 2), Cannot-Link (0, 1), soft Cannot-Link (0, 2) = -0.5
    constraint_matrix = np.array([
        [0.0, -1.0, -0.5],
        [-1.0, 0.0, 1.0],
        [-0.5, 1.0, 0.0],
    ])
    adjusted_max = constraint.AffinityIntegration(
        integration_type=IntegrationType.Max).adjust_affinity(
            affinity, constraint_matrix)
    expected_max = np.array([
        [1.0, 0.0, 0.2],
        [0.0, 1.0, 1.0],
        [0.2, 1.0, 1.0],
    ])
    np.testing.assert_allclose(adjusted_max, expected_max, atol=1e-6)

  def test_3by3_matrix_smooth(self):
    affinity = np.array([
        [1.0, 0.8, 0.4],
        [0.8, 1.0, 0.2],
        [0.4, 0.2, 1.0],
    ])
    # Soft Must-Link (1, 2) = 0.5, hard Cannot-Link (0, 1) = -1.0,
    # soft Cannot-Link (0, 2) = -0.5
    constraint_matrix = np.array([
        [0.0, -1.0, -0.5],
        [-1.0, 0.0, 0.5],
        [-0.5, 0.5, 0.0],
    ])
    adjusted_smooth = constraint.AffinityIntegration(
        integration_type=IntegrationType.Smooth).adjust_affinity(
            affinity, constraint_matrix)
    expected_smooth = np.array([
        [1.0, 0.0, 0.2],
        [0.0, 1.0, 0.6],
        [0.2, 0.6, 1.0],
    ])
    np.testing.assert_allclose(adjusted_smooth, expected_smooth, atol=1e-6)

  def test_check_input_errors(self):
    op = constraint.AffinityIntegration()
    with self.assertRaises(ValueError):
      op.adjust_affinity(np.zeros((2,)), np.zeros((2, 2)))
    with self.assertRaises(ValueError):
      op.adjust_affinity(np.zeros((2, 3)), np.zeros((2, 2)))
    with self.assertRaises(ValueError):
      op.adjust_affinity(np.zeros((2, 2)), np.zeros((2,)))
    with self.assertRaises(ValueError):
      op.adjust_affinity(np.zeros((2, 2)), np.zeros((2, 3)))
    with self.assertRaises(ValueError):
      op.adjust_affinity(np.zeros((2, 2)), np.zeros((3, 3)))


class TestConstraintPropagation(unittest.TestCase):
  """Tests for the ConstraintPropagation class."""

  def test_3by3_matrix(self):
    affinity = np.array([[1, 0.25, 0], [0.31, 1, 0], [0, 0, 1]])
    constraint_matrix = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 0]])
    adjusted_affinity = constraint.ConstraintPropagation(
        alpha=0.6).adjust_affinity(affinity, constraint_matrix)
    expected = np.array([[1, 0.97, 0], [1.03, 1, 0], [0, 0, 1]])
    np.testing.assert_allclose(
        np.array(adjusted_affinity), np.array(expected), atol=0.01)

  def test_invalid_alpha(self):
    with self.assertRaises(ValueError):
      constraint.ConstraintPropagation(alpha=0.0)
    with self.assertRaises(ValueError):
      constraint.ConstraintPropagation(alpha=-0.2)
    with self.assertRaises(ValueError):
      constraint.ConstraintPropagation(alpha=1.0)
    with self.assertRaises(ValueError):
      constraint.ConstraintPropagation(alpha=1.5)

  def test_normalized_constraint_propagation_must_link_and_cannot_link(self):
    # 4 samples: (0, 1) are similar, (2, 3) are similar
    affinity = np.array([
        [1.0, 0.9, 0.2, 0.2],
        [0.9, 1.0, 0.2, 0.2],
        [0.2, 0.2, 1.0, 0.9],
        [0.2, 0.2, 0.9, 1.0],
    ])
    # Must-Link on (1, 2) should set adj[1, 2] = 1.0 and propagate boost to
    # indirect pairs (0, 2), (1, 3), and (0, 3)
    ml_matrix = np.zeros((4, 4))
    ml_matrix[1, 2] = 1.0
    ml_matrix[2, 1] = 1.0
    options_ml = constraint.ConstraintOptions(
        constraint_name=constraint.ConstraintName.
        NormalizedConstraintPropagation,
        apply_before_refinement=True,
        constraint_propagation_alpha=0.6)
    adj_ml = options_ml.constraint_operator.adjust_affinity(
        affinity, ml_matrix)
    self.assertAlmostEqual(adj_ml[1, 2], 1.0)
    self.assertGreater(adj_ml[0, 2], affinity[0, 2])
    self.assertGreater(adj_ml[1, 3], affinity[1, 3])
    self.assertGreater(adj_ml[0, 3], affinity[0, 3])
    np.testing.assert_allclose(np.diag(adj_ml), np.ones(4))
    self.assertTrue(np.all((adj_ml >= 0.0) & (adj_ml <= 1.0)))

    # Cannot-Link on (0, 2) should set adj[0, 2] = 0.0 and propagate
    # suppression to indirect pairs (1, 2), (0, 3), and (1, 3), while
    # preserving diagonal self-affinities at 1.0
    cl_matrix = np.zeros((4, 4))
    cl_matrix[0, 2] = -1.0
    cl_matrix[2, 0] = -1.0
    adj_cl = options_ml.constraint_operator.adjust_affinity(
        affinity, cl_matrix)
    self.assertAlmostEqual(adj_cl[0, 2], 0.0)
    self.assertLess(adj_cl[1, 2], affinity[1, 2])
    self.assertLess(adj_cl[0, 3], affinity[0, 3])
    self.assertLess(adj_cl[1, 3], affinity[1, 3])
    np.testing.assert_allclose(np.diag(adj_cl), np.ones(4))
    self.assertTrue(np.all((adj_cl >= 0.0) & (adj_cl <= 1.0)))

    # Zero constraint matrix leaves affinity unchanged
    adj_zero = options_ml.constraint_operator.adjust_affinity(
        affinity, np.zeros((4, 4)))
    np.testing.assert_allclose(adj_zero, affinity)

  def test_cholesky_parity_with_matrix_inverse(self):
    rng = np.random.default_rng(123)
    x = rng.normal(size=(40, 8))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    affinity = 0.5 * (x @ x.T + 1.0)
    z = np.zeros((40, 40))
    for i in range(39):
      z[i, i + 1] = 1.0 if i % 3 == 0 else -1.0
      z[i + 1, i] = z[i, i + 1]
    alpha = 0.4
    # Reference closed form with np.linalg.inv.
    deg = np.sum(affinity, axis=1)
    dn = 1.0 / (np.sqrt(deg) + constraint.EPS)
    a_norm = dn[:, None] * affinity * dn[None, :]
    inv_m = np.linalg.inv(np.eye(40) - alpha * a_norm)
    q_ref = ((1.0 - alpha) ** 2) * inv_m.dot(z).dot(inv_m)
    expected = np.where(
        q_ref > 0,
        1.0 - (1.0 - q_ref) * (1.0 - affinity),
        (1.0 + q_ref) * affinity)
    actual = constraint.ConstraintPropagation(
        alpha=alpha, normalize=False).adjust_affinity(affinity, z)
    np.testing.assert_allclose(expected, actual, atol=1e-11)


class TestConstraintMatrix(unittest.TestCase):
  """Tests for the ConstraintMatrix class."""

  def test_3by3_constraint_matrix(self):
    speaker_turn_scores = [0, 0, 14.308253288269043]
    constraint_matrix = constraint.ConstraintMatrix(
        speaker_turn_scores, threshold=1).compute_diagonals()
    expected = np.array([[0, 1, 0], [1, 0, -1], [0, -1, 0]])
    np.testing.assert_equal(constraint_matrix, expected)

  def test_3by3_constraint_matrix_threshold(self):
    speaker_turn_scores = [0, 0, 0.12095779925584793]
    constraint_matrix = constraint.ConstraintMatrix(
        speaker_turn_scores, threshold=1).compute_diagonals()
    expected = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]])
    np.testing.assert_equal(constraint_matrix, expected)

  def test_negative_speaker_turn_score(self):
    with self.assertRaises(ValueError):
      constraint.ConstraintMatrix([0, -0.5, 1.0])


class TestHardConstraintsAndSparseIntegration(unittest.TestCase):
  """Tests for hard constraint extraction, contraction, and CL solver."""

  def test_sparse_affinity_integration(self):
    from scipy import sparse
    w = sparse.csr_matrix(np.array([
        [0.0, 0.2, 0.0],
        [0.2, 0.0, 0.2],
        [0.0, 0.2, 0.0],
    ]))
    c = np.array([
        [0.0, -1.0, 1.0],
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ])
    for itype in (IntegrationType.Smooth, IntegrationType.Max,
                  IntegrationType.Average):
      adj = constraint.AffinityIntegration(itype).adjust_affinity(w, c)
      self.assertTrue(sparse.issparse(adj))
      self.assertAlmostEqual(0.0, float(adj[0, 1]), places=6)
      self.assertGreater(float(adj[0, 2]), 0.0)

  def test_extract_hard_constraints_transitivity_and_contradiction(self):
    # Transitive ML chain: 0-1-2, plus CL(0, 3) and CL(3, 4).
    c = np.zeros((5, 5))
    c[0, 1] = c[1, 0] = 1.0
    c[1, 2] = c[2, 1] = 1.0
    c[0, 3] = c[3, 0] = -1.0
    c[3, 4] = c[4, 3] = -1.0
    n_comp, comp, cl_adj = constraint.extract_hard_constraints(c)
    self.assertEqual(3, n_comp)
    self.assertEqual(comp[0], comp[1])
    self.assertEqual(comp[1], comp[2])
    self.assertIn(int(comp[3]), cl_adj[int(comp[0])])
    self.assertIn(int(comp[4]), cl_adj[int(comp[3])])

    # Contradictory transitive ML(0,1)+ML(1,2) with CL(0,2) raises ValueError.
    c_bad = c.copy()
    c_bad[0, 2] = c_bad[2, 0] = -1.0
    with self.assertRaises(ValueError):
      constraint.extract_hard_constraints(c_bad)

    with self.assertRaises(ValueError):
      constraint.ConstraintOptions(
          constraint_name=constraint.ConstraintName.HardConstrained,
          apply_before_refinement=True,
          hard_constraint_threshold=0.0)

  def test_assign_with_cannot_link_odd_cycle_and_infeasible(self):
    # 5-cycle CL graph is 3-colorable (requires K=3, infeasible for K=2).
    rng = np.random.default_rng(11)
    u = rng.normal(size=(8, 3))
    cl_adj = [set() for _ in range(8)]
    for i in range(5):
      j = (i + 1) % 5
      cl_adj[i].add(j)
      cl_adj[j].add(i)
    # Infeasible for K=2 (odd cycle chromatic number is 3).
    self.assertIsNone(
        constraint.assign_with_cannot_link(u[:, :2], cl_adj, n_clusters=2))
    # Feasible for K=3.
    labels = constraint.assign_with_cannot_link(u, cl_adj, n_clusters=3)
    self.assertIsNotNone(labels)
    assert labels is not None
    for a, nbs in enumerate(cl_adj):
      for b in nbs:
        self.assertNotEqual(labels[a], labels[b])

    # Empty input and K=1 with CL edge.
    empty_labels = constraint.assign_with_cannot_link(
        np.zeros((0, 2)), [], n_clusters=2)
    self.assertIsNotNone(empty_labels)
    assert empty_labels is not None
    self.assertEqual((0,), empty_labels.shape)
    self.assertIsNone(
        constraint.assign_with_cannot_link(u[:, :1], cl_adj, n_clusters=1))

    # Stage 2 DSATUR + Stage 3 backtracking coverage:
    # 5-cycle + 2 unconstrained nodes starting with all-0 init labels forces
    # Stage 1 to stall or hand off cleanly, and a 3-colorable 6-node graph
    # exercises DSATUR + unconstrained assignment.
    init_all_zero = np.zeros(8, dtype=int)
    labels_s2 = constraint.assign_with_cannot_link(
        u, cl_adj, n_clusters=3, init_labels=init_all_zero,
        node_weights=np.arange(1, 9, dtype=np.float64))
    self.assertIsNotNone(labels_s2)
    assert labels_s2 is not None
    for a, nbs in enumerate(cl_adj):
      for b in nbs:
        self.assertNotEqual(labels_s2[a], labels_s2[b])

    # Direct backtracking test on 3-colorable 6-node prism graph.
    prism_adj = [
        {1, 2, 3}, {0, 2, 4}, {0, 1, 5},
        {0, 4, 5}, {1, 3, 5}, {2, 3, 4},
    ]
    bt = constraint._backtrack_cl_color(
        list(range(6)), prism_adj, np.zeros((6, 3)), n_clusters=3)
    self.assertIsNotNone(bt)
    assert bt is not None
    for a, nbs in enumerate(prism_adj):
      for b in nbs:
        self.assertNotEqual(bt[a], bt[b])

    # contract_constraint_matrix preserves off-diagonal sign & zeros diagonal.
    c_raw = np.array([
        [0.0, 1.0, -1.0],
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
    ])
    c_sup = constraint.contract_constraint_matrix(
        c_raw, np.array([0, 0, 1]), 2, [{1}, {0}])
    np.testing.assert_equal(np.array([[0.0, -1.0], [-1.0, 0.0]]), c_sup)
    c_id = constraint.contract_constraint_matrix(
        c_raw, np.array([0, 1, 2]), 3, [set(), set(), set()])
    np.testing.assert_equal(c_raw, c_id)


if __name__ == "__main__":
  unittest.main()
