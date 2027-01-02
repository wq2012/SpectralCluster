"""Constraint information and hard/soft constrained spectral clustering."""
import abc
from dataclasses import dataclass
import enum
import heapq
import numpy as np
from scipy import linalg
from scipy import sparse
from scipy.sparse import csgraph
import typing

EPS = 1e-10


class ConstraintName(enum.Enum):
  """The names of constrained operations."""
  # The Affinity Integration method
  AffinityIntegration = enum.auto()

  # The Constraint Propagation method
  ConstraintPropagation = enum.auto()

  # Normalized Constraint Propagation (E2CP with zero-diagonal propagation
  # graph, normalized/clipped propagated constraints, and preserved diagonal)
  NormalizedConstraintPropagation = enum.auto()

  # Hard-enforced constrained spectral clustering: transitive Must-Link
  # super-node contraction + soft affinity/E2CP adjustment + hard Cannot-Link
  # edge suppression + weighted min-cost constrained spectral assignment.
  HardConstrained = enum.auto()


class IntegrationType(enum.Enum):
  """The integration types for the Affinity Integration method."""
  # For non-negative constraints (Must-Link or unconstrained), take
  # np.maximum(affinity, constraint_matrix). For negative constraints
  # (Cannot-Link), scale affinity by (1 + constraint_matrix) * affinity.
  Max = enum.auto()

  # Take 0.5 * (affinity + constraint_matrix).
  Average = enum.auto()

  # Smooth adjustment from E2CP (Eq. 13 in Lu et al. 2013):
  # 1 - (1 - C) * (1 - A) for C >= 0, and (1 + C) * A for C < 0.
  Smooth = enum.auto()


@dataclass
class ConstraintOptions:
  """Constraint options for constrained clustering methods."""

  # Name of the constrained clustering method.
  constraint_name: ConstraintName

  # If True, this operation is applied before the affinity refinement.
  # It is suggested to set as True for the ConstraintPropagation method
  # and False for the AffinityIntegration method.
  apply_before_refinement: bool

  # Integration type for the Affinity Integration method.
  integration_type: typing.Optional[IntegrationType] = IntegrationType.Smooth

  # alpha value of the constraint propagation method.
  constraint_propagation_alpha: float = 0.6

  # If True, strictly enforce Must-Link constraints (via transitive closure
  # and super-node contraction) and Cannot-Link constraints (via affinity edge
  # zeroing + weighted minimum-cost constrained spectral assignment).
  # Automatically enabled when constraint_name is HardConstrained.
  enforce_hard_constraints: bool = False

  # Magnitude threshold at or above which entries in constraint_matrix are
  # treated as hard Must-Link (>= threshold) or Cannot-Link (<= -threshold)
  # when enforce_hard_constraints is True. Intermediate values stay soft.
  hard_constraint_threshold: float = 1.0

  def __post_init__(self):
    if self.hard_constraint_threshold <= 0:
      raise ValueError("hard_constraint_threshold must be positive")
    if self.constraint_name == ConstraintName.AffinityIntegration:
      integration_type = self.integration_type or IntegrationType.Smooth
      self.constraint_operator = AffinityIntegration(integration_type)
    elif self.constraint_name == ConstraintName.ConstraintPropagation:
      self.constraint_operator = ConstraintPropagation(
          self.constraint_propagation_alpha)
    elif (self.constraint_name ==
          ConstraintName.NormalizedConstraintPropagation):
      self.constraint_operator = ConstraintPropagation(
          self.constraint_propagation_alpha, normalize=True)
    elif self.constraint_name == ConstraintName.HardConstrained:
      self.enforce_hard_constraints = True
      integration_type = self.integration_type or IntegrationType.Smooth
      self.constraint_operator = AffinityIntegration(integration_type)
    else:
      raise ValueError("Unsupported constraint name: {}".format(
          self.constraint_name))


class ConstraintOperation(metaclass=abc.ABCMeta):
  """Constraint operation class."""

  def check_input(
      self,
      affinity: typing.Union[np.ndarray, sparse.spmatrix],
      constraint_matrix: np.ndarray):
    """Check the input to the adjust_affinity method.

    Args:
      affinity: the input affinity matrix.
      constraint_matrix: numpy array of shape (n_samples, n_samples). The
        constraint matrix with prior information

    Raises:
      ValueError: if affinity or constraint matrix has wrong shape, etc.
    """
    if len(affinity.shape) != 2:
      raise ValueError("affinity must be 2-dimensional")
    if affinity.shape[0] != affinity.shape[1]:
      raise ValueError("affinity must be a square matrix")
    if len(constraint_matrix.shape) != 2:
      raise ValueError("constraint matrix must be 2-dimensional")
    if constraint_matrix.shape[0] != constraint_matrix.shape[1]:
      raise ValueError("constraint matrix must be a square matrix")
    if affinity.shape != constraint_matrix.shape:
      raise ValueError(
          "affinity and constraint matrix must have the same shape")

  @abc.abstractmethod
  def adjust_affinity(
      self,
      affinity: typing.Union[np.ndarray, sparse.spmatrix],
      constraint_matrix: np.ndarray):
    """An abstract method to perform the constraint operation.

    Args:
      affinity: the affinity matrix, of size (n_samples, n_samples)
      constraint_matrix: numpy array of shape (n_samples, n_samples). The
        constraint matrix with prior information

    Returns:
      a matrix of the same size as affinity
    """
    pass


class AffinityIntegration(ConstraintOperation):
  """The Affinity Integration method.

  Basic operations to integrate the affinity matrix with given pairwise
  constraints in the constraint matrix. Current integration types include
  `Max`, `Average`, and `Smooth`.
  """

  def __init__(
      self, integration_type: IntegrationType = IntegrationType.Smooth):
    self.integration_type = integration_type

  def adjust_affinity(
      self,
      affinity: typing.Union[np.ndarray, sparse.spmatrix],
      constraint_matrix: np.ndarray) -> typing.Union[
          np.ndarray, sparse.csr_matrix]:
    """Adjust the affinity matrix (dense or sparse) with constraints."""
    self.check_input(affinity, constraint_matrix)
    if sparse.issparse(affinity):
      return self._adjust_sparse_affinity(affinity.tocsr(), constraint_matrix)
    if self.integration_type == IntegrationType.Max:
      # For non-negative entries (Must-Link or unconstrained), take the
      # element-wise maximum. For negative entries (Cannot-Link), scale
      # affinity down by (1 + constraint_matrix) * affinity.
      return np.where(
          constraint_matrix >= 0,
          np.maximum(affinity, constraint_matrix),
          np.clip((1.0 + constraint_matrix) * affinity, 0.0, 1.0))
    elif self.integration_type == IntegrationType.Average:
      return 0.5 * (affinity + constraint_matrix)
    elif self.integration_type == IntegrationType.Smooth:
      return np.clip(
          np.where(
              constraint_matrix >= 0,
              1.0 - (1.0 - constraint_matrix) * (1.0 - affinity),
              (1.0 + constraint_matrix) * affinity),
          0.0, 1.0)
    else:
      raise ValueError("Unsupported integration type: {}".format(
          self.integration_type))

  def _adjust_sparse_affinity(
      self,
      affinity: sparse.csr_matrix,
      constraint_matrix: np.ndarray) -> sparse.csr_matrix:
    """Apply AffinityIntegration directly on a sparse affinity graph."""
    if self.integration_type not in (
        IntegrationType.Max, IntegrationType.Average, IntegrationType.Smooth):
      raise ValueError("Unsupported integration type: {}".format(
          self.integration_type))
    if not np.any(constraint_matrix):
      return affinity.copy()
    # Scale positive Must-Link edge additions relative to the graph's median
    # positive edge weight so sparse k-NN graphs (e.g. vMF) are not swamped
    # by unit-weight temporal links.
    med_w = float(np.median(affinity.data)) if affinity.nnz > 0 else 1.0
    ml_cap = min(1.0, max(0.3 * med_w, 1e-4)) if med_w < 0.5 else 1.0
    out = affinity.tolil(copy=True)
    pos_r, pos_c = np.where(constraint_matrix > 0)
    for i, j in zip(pos_r, pos_c):
      if i == j:
        continue
      c_val = float(np.clip(constraint_matrix[i, j], 0.0, 1.0))
      a_val = float(out[i, j])
      target = c_val * ml_cap
      if self.integration_type == IntegrationType.Max:
        out[i, j] = max(a_val, target)
      elif self.integration_type == IntegrationType.Average:
        out[i, j] = 0.5 * (a_val + target)
      else:
        out[i, j] = max(a_val, a_val + target * max(0.0, 1.0 - a_val))
    neg_r, neg_c = np.where(constraint_matrix < 0)
    for i, j in zip(neg_r, neg_c):
      if i == j:
        continue
      c_val = float(np.clip(constraint_matrix[i, j], -1.0, 0.0))
      a_val = float(out[i, j])
      if a_val != 0.0:
        if self.integration_type == IntegrationType.Average:
          out[i, j] = max(0.0, 0.5 * (a_val + c_val))
        else:
          out[i, j] = max(0.0, (1.0 + c_val) * a_val)
    res = out.tocsr()
    res.eliminate_zeros()
    return res


class ConstraintPropagation(ConstraintOperation):
  """The Constraint Propagation method.

  The pairwise constraints are firstly propagated throughout the whole graph by
  two independent horizontal and vertical propagations. The final propagated
  constraint matrix is applied to adjust the affinity matrix.

  Reference:
  [1] Lu, Zhiwu, and IP, Horace HS. "Constrained spectral clustering via
  exhaustive and efficient constraint propagation." ECCV 2010
  [2] Lu, Zhiwu, and Peng, Yuxin. "Exhaustive and efficient constraint
  propagation: A graph-based learning approach and its applications." IJCV 2013
  """

  def __init__(self, alpha: float = 0.6, normalize: bool = False):
    if alpha <= 0 or alpha >= 1:
      raise ValueError("alpha must be in (0, 1)")
    self.alpha = alpha
    self.normalize = normalize

  def adjust_affinity(self,
                      affinity: np.ndarray,
                      constraint_matrix: np.ndarray) -> np.ndarray:
    """Adjust the affinity matrix with constraints."""
    self.check_input(affinity, constraint_matrix)
    if not np.any(constraint_matrix):
      return np.copy(affinity).astype(float)
    propagation_affinity = np.copy(affinity).astype(float)
    if self.normalize:
      np.fill_diagonal(propagation_affinity, 0.0)
    degree = np.sum(propagation_affinity, axis=1)
    degree_norm = 1.0 / (np.sqrt(degree) + EPS)
    # Compute affinity_norm as D^(-1/2)AD^(-1/2)
    affinity_norm = (
        degree_norm[:, None] * propagation_affinity * degree_norm[None, :])
    # The closed form of the final converged constraint matrix is:
    # (1-alpha)^2 * (I-alpha*affinity_norm)^(-1) * constraint_matrix *
    # (I-alpha*affinity_norm)^(-1). Use Cholesky when SPD for speed and
    # numerical stability, falling back to LU solve otherwise.
    n = affinity.shape[0]
    mat = -self.alpha * affinity_norm
    mat[np.diag_indices(n)] += 1.0
    rhs = np.asarray(constraint_matrix, dtype=float)
    scale = (1.0 - self.alpha) ** 2
    solved = False
    if np.allclose(affinity_norm, affinity_norm.T):
      try:
        cho = linalg.cho_factor(mat, check_finite=False)
        tmp = linalg.cho_solve(cho, rhs, check_finite=False)
        final_constraint_matrix = scale * linalg.cho_solve(
            cho, tmp.T, check_finite=False).T
        solved = True
      except linalg.LinAlgError:
        solved = False
    if not solved:
      lu = linalg.lu_factor(mat, check_finite=False)
      tmp = linalg.lu_solve(lu, rhs, check_finite=False)
      # For normalize=True: M^{-1} Z M^{-T} -> solve M X = tmp^T (trans=0).
      # For normalize=False: M^{-1} Z M^{-1} -> solve M^T X = tmp^T (trans=1).
      trans = 0 if self.normalize else 1
      final_constraint_matrix = scale * linalg.lu_solve(
          lu, tmp.T, trans=trans, check_finite=False).T
    if self.normalize:
      max_abs = np.max(np.abs(final_constraint_matrix))
      if max_abs > EPS:
        final_constraint_matrix = final_constraint_matrix / max_abs
      has_init = constraint_matrix != 0
      final_constraint_matrix = np.where(
          has_init & (
              np.abs(constraint_matrix) > np.abs(final_constraint_matrix)),
          constraint_matrix,
          final_constraint_matrix)
      final_constraint_matrix = np.clip(final_constraint_matrix, -1.0, 1.0)
    # Adjust the affinity matrix using equation (4) in reference paper [1].
    adjusted_affinity = np.where(
        final_constraint_matrix > 0,
        1.0 - (1.0 - final_constraint_matrix) * (1.0 - affinity),
        (1.0 + final_constraint_matrix) * affinity)
    if self.normalize:
      adjusted_affinity = np.clip(adjusted_affinity, 0.0, 1.0)
      np.fill_diagonal(adjusted_affinity, np.diag(affinity))
    return adjusted_affinity


class ConstraintMatrix:
  """Constraint Matrix class."""

  def __init__(self,
               speaker_turn_scores: typing.Sequence[float],
               threshold: float = 1):
    """Initialization of the constraint matrix arguments.

    Args:
      speaker_turn_scores: A list of speaker turn confidence scores. All score
        values are larger or equal to 0. If score is 0, there is no speaker
        turn. speaker_turn_scores[i+1] means the speaker turn confidence score
        between turn i+1 and turn i. The first score speaker_turn_scores[0] is
        not used.
      threshold: A threshold value for the speaker turn confidence score.
    """
    if any(score < 0 for score in speaker_turn_scores):
      raise ValueError("Speaker turn score must be larger or equal to 0.")
    self.speaker_turn_scores = speaker_turn_scores
    self.threshold = threshold

  def compute_diagonals(self) -> np.ndarray:
    """Compute diagonal constraint matrix."""
    num_turns = len(self.speaker_turn_scores)
    constraint_matrix = np.zeros((num_turns, num_turns))
    for i in range(num_turns - 1):
      speaker_turn_score = self.speaker_turn_scores[i + 1]
      if speaker_turn_score != 0:
        if speaker_turn_score > self.threshold:
          constraint_matrix[i, i + 1] = -1
          constraint_matrix[i + 1, i] = -1
      else:
        constraint_matrix[i, i + 1] = 1
        constraint_matrix[i + 1, i] = 1
    return constraint_matrix


def extract_hard_constraints(
    constraint_matrix: np.ndarray,
    threshold: float = 1.0) -> typing.Tuple[
        int, np.ndarray, typing.List[typing.Set[int]]]:
  """Extract transitive Must-Link components and super-node Cannot-Link graph.

  Entries with ``C[i, j] >= threshold`` (symmetrized) are treated as hard
  Must-Link constraints; entries with ``C[i, j] <= -threshold`` (off-diagonal)
  are treated as hard Cannot-Link constraints.

  Args:
    constraint_matrix: 2D square constraint matrix of shape (n, n)
    threshold: positive magnitude threshold for hard constraints

  Returns:
    n_comp: number of Must-Link super-nodes (<= n)
    comp_labels: integer array of shape (n,) mapping sample -> super-node ID
    cl_adj: list of length ``n_comp`` with Cannot-Link neighbor sets

  Raises:
    ValueError: if matrix shape is invalid or Must-Link and Cannot-Link
      constraints directly or transitively contradict each other
  """
  c_arr = np.asarray(constraint_matrix, dtype=np.float64)
  if len(c_arr.shape) != 2 or c_arr.shape[0] != c_arr.shape[1]:
    raise ValueError("constraint_matrix must be a 2D square matrix")
  if threshold <= 0:
    raise ValueError("threshold must be positive")
  n = c_arr.shape[0]
  if n == 0:
    return 0, np.array([], dtype=int), []

  ml_mask = (c_arr >= threshold) | (c_arr.T >= threshold)
  cl_mask = (c_arr <= -threshold) | (c_arr.T <= -threshold)
  np.fill_diagonal(ml_mask, False)
  np.fill_diagonal(cl_mask, False)

  if np.any(ml_mask):
    n_comp, comp_labels = csgraph.connected_components(
        sparse.csr_matrix(ml_mask.astype(np.int8)), directed=False)
    comp_labels = comp_labels.astype(int)
  else:
    n_comp = n
    comp_labels = np.arange(n, dtype=int)

  cl_adj: typing.List[typing.Set[int]] = [set() for _ in range(n_comp)]
  cl_rows, cl_cols = np.where(np.triu(cl_mask, k=1))
  for i, j in zip(cl_rows, cl_cols):
    ci = int(comp_labels[i])
    cj = int(comp_labels[j])
    if ci == cj:
      raise ValueError(
          "Contradictory constraints between samples {} and {}: linked by "
          "both Must-Link (possibly via transitivity) and Cannot-Link.".format(
              int(i), int(j)))
    cl_adj[ci].add(cj)
    cl_adj[cj].add(ci)
  return int(n_comp), comp_labels, cl_adj


def contract_constraint_matrix(
    constraint_matrix: np.ndarray,
    comp_labels: np.ndarray,
    n_comp: int,
    cl_adj: typing.Sequence[typing.Set[int]],
    hard_threshold: float = 1.0) -> np.ndarray:
  """Project pairwise constraints onto Must-Link super-nodes."""
  c_arr = np.asarray(constraint_matrix, dtype=np.float64)
  n = c_arr.shape[0]
  if n_comp == n:
    return c_arr.copy()
  p_mat = sparse.csr_matrix(
      (np.ones(n, dtype=np.float64), (np.arange(n), comp_labels)),
      shape=(n, n_comp))
  sizes = np.bincount(comp_labels, minlength=n_comp).astype(np.float64)
  c_sup = (p_mat.T @ c_arr @ p_mat) / np.maximum(
      sizes[:, None] * sizes[None, :], 1.0)
  np.fill_diagonal(c_sup, 0.0)
  c_sup = np.clip(c_sup, -1.0, 1.0)
  for a, nbs in enumerate(cl_adj):
    for b in nbs:
      c_sup[a, b] = -hard_threshold
  return c_sup


def _backtrack_cl_color(
    nodes: typing.List[int],
    cl_adj: typing.Sequence[typing.Set[int]],
    cost: np.ndarray,
    n_clusters: int,
    max_backtracks: int = 256) -> typing.Optional[typing.Dict[int, int]]:
  """Bounded MRV/DSATUR backtracking solver for hard CL assignment."""
  del n_clusters
  node_set = set(nodes)
  local_adj = {v: [nb for nb in cl_adj[v] if nb in node_set] for v in nodes}
  # Pre-sort clusters per node by ascending cost for best-first branching.
  pref = {v: [int(c) for c in np.argsort(cost[v])] for v in nodes}

  def _solve(
      assigned: typing.Dict[int, int],
      backtracks: typing.List[int]) -> bool:
    if len(assigned) == len(nodes):
      return True
    if backtracks[0] >= max_backtracks:
      return False
    # Pick unassigned node with fewest available colors (MRV), tie-break degree.
    best_v = -1
    best_avail: typing.List[int] = []
    best_key: typing.Optional[typing.Tuple[int, int, float]] = None
    for v in nodes:
      if v in assigned:
        continue
      used = {assigned[nb] for nb in local_adj[v] if nb in assigned}
      avail = [c for c in pref[v] if c not in used]
      if not avail:
        return False
      key = (len(avail), -len(local_adj[v]), float(cost[v, avail[0]]))
      if best_key is None or key < best_key:
        best_key = key
        best_v = v
        best_avail = avail
    for c in best_avail:
      assigned[best_v] = c
      if _solve(assigned, backtracks):
        return True
      del assigned[best_v]
      backtracks[0] += 1
      if backtracks[0] >= max_backtracks:
        return False
    return False

  solution: typing.Dict[int, int] = {}
  return solution if _solve(solution, [0]) else None


def assign_with_cannot_link(
    spectral_embeddings: np.ndarray,
    cl_adj: typing.Sequence[typing.Set[int]],
    n_clusters: int,
    init_labels: typing.Optional[np.ndarray] = None,
    node_weights: typing.Optional[np.ndarray] = None,
    max_backtracks: int = 256) -> typing.Optional[np.ndarray]:
  """Assign spectral embeddings to ``n_clusters`` respecting all Cannot-Links.

  Uses a 3-stage algorithm that preserves globally optimal spectral clustering
  structure while guaranteeing 0 Cannot-Link violations whenever feasible:
    1. Weighted minimum-cost local repair of only the violated Cannot-Link
       edges in ``init_labels`` (prevents domino cascades on long chains).
    2. Margin-ordered heap DSATUR coloring (confident nodes lock in first).
    3. Bounded MRV backtracking repair over the constrained subgraph.

  Args:
    spectral_embeddings: 2D array of shape (m, d)
    cl_adj: Cannot-Link adjacency sets of length m
    n_clusters: number of clusters K
    init_labels: optional initial unconstrained cluster labels of shape (m,)
    node_weights: optional positive node weights of shape (m,)
    max_backtracks: backtrack budget for Stage 3

  Returns:
    labels: integer array of shape (m,) satisfying every CL edge, or None if
      no valid K-coloring was found
  """
  m = spectral_embeddings.shape[0]
  if m == 0:
    return np.array([], dtype=int)
  if n_clusters < 2 and any(len(a) > 0 for a in cl_adj):
    return None

  norms = np.linalg.norm(spectral_embeddings, axis=1, keepdims=True)
  unit = spectral_embeddings / np.maximum(norms, EPS)
  nw = (
      np.ones(m, dtype=np.float64)
      if node_weights is None
      else np.maximum(np.asarray(node_weights, dtype=np.float64).reshape(-1),
                      EPS))

  if init_labels is None:
    from spectralcluster import discretize
    y = discretize.run_cluster_qr(unit, n_clusters).copy()
  else:
    y = np.asarray(init_labels, dtype=int).copy()

  # Compute weighted unit centroids in spectral space.
  cents = np.zeros((n_clusters, unit.shape[1]), dtype=np.float64)
  for c in range(n_clusters):
    mask = y == c
    if np.any(mask):
      w_m = nw[mask]
      cents[c] = (unit[mask] * w_m[:, None]).sum(axis=0) / max(
          float(w_m.sum()), EPS)
    else:
      cents[c] = unit[c % m]
  c_norms = np.linalg.norm(cents, axis=1, keepdims=True)
  cents = cents / np.maximum(c_norms, EPS)

  # Weighted cosine assignment cost: (m, n_clusters).
  cost = (1.0 - np.matmul(unit, cents.T)) * nw[:, None]

  # Stage 1: Weighted minimum-cost local repair of violated CL edges.
  for _ in range(m * 2):
    viol = [
        (u, v) for u in range(m) for v in cl_adj[u]
        if u < v and y[u] == y[v]
    ]
    if not viol:
      return y
    best_move = None
    for u, v in viol:
      for node in (u, v):
        forb = {int(y[nb]) for nb in cl_adj[node]}
        cur_c = int(y[node])
        cur_cost = float(cost[node, cur_c])
        for c in range(n_clusters):
          if c != cur_c and c not in forb:
            dc = float(cost[node, c]) - cur_cost
            if best_move is None or dc < best_move[0]:
              best_move = (dc, node, c)
    if best_move is not None:
      y[best_move[1]] = best_move[2]
    else:
      break

  # Stage 2: Margin-ordered heap DSATUR over constrained nodes.
  if n_clusters >= 2:
    part = np.partition(cost, 1, axis=1)
    margin = part[:, 1] - part[:, 0]
  else:
    margin = np.zeros(m, dtype=np.float64)
  labels = np.full(m, -1, dtype=int)
  forb_sets: typing.List[typing.Set[int]] = [set() for _ in range(m)]
  cl_deg = [len(a) for a in cl_adj]
  constrained = [v for v in range(m) if cl_deg[v] > 0]
  unconstrained = [v for v in range(m) if cl_deg[v] == 0]
  heap = [
      (0, -float(margin[v]), -cl_deg[v], v)
      for v in constrained
  ]
  heapq.heapify(heap)
  dsatur_ok = True
  while heap:
    neg_sat, _, _, v = heapq.heappop(heap)
    if labels[v] != -1 or -neg_sat != len(forb_sets[v]):
      continue
    fv = forb_sets[v]
    best_c = -1
    best_val = np.inf
    for c in range(n_clusters):
      if c not in fv and cost[v, c] < best_val:
        best_val = float(cost[v, c])
        best_c = c
    if best_c == -1:
      dsatur_ok = False
      break
    labels[v] = best_c
    for nb in cl_adj[v]:
      if labels[nb] == -1 and best_c not in forb_sets[nb]:
        forb_sets[nb].add(best_c)
        heapq.heappush(
            heap, (-len(forb_sets[nb]), -float(margin[nb]), -cl_deg[nb], nb))

  if dsatur_ok:
    if unconstrained:
      labels[unconstrained] = np.argmin(cost[unconstrained], axis=1)
    return labels

  # Stage 3: Bounded MRV backtracking on the constrained subgraph.
  bt_res = _backtrack_cl_color(
      constrained, cl_adj, cost, n_clusters, max_backtracks=max_backtracks)
  if bt_res is None:
    return None
  labels = np.empty(m, dtype=int)
  for v, c in bt_res.items():
    labels[v] = c
  if unconstrained:
    labels[unconstrained] = np.argmin(cost[unconstrained], axis=1)
  return labels
