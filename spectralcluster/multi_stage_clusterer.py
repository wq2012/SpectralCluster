"""Implementation of multi-stage clustering.

Multi-stage clustering class is introduced in this paper:

* Quan Wang, Yiling Huang, Han Lu, Guanlong Zhao, Ignacio Lopez Moreno,
  "Highly efficient real-time streaming and fully on-device speaker
  diarization with multi-stage clustering." arXiv preprint
  arXiv:2210.13690 (2022).
"""

import copy
import enum
import numpy as np
from scipy import optimize
from sklearn.cluster import AgglomerativeClustering
from spectralcluster import fallback_clusterer
from spectralcluster import spectral_clusterer
from spectralcluster import utils
import typing


class Deflicker(enum.Enum):
  """Method to deflicker the streaming output labels."""
  # No deflicker.
  NoDeflicker = enum.auto()

  # Deflicker by enforcing order-based outputs.
  OrderBased = enum.auto()

  # Deflicker by matching previous output using Hungarian algorithm.
  Hungarian = enum.auto()


class PreClustererType(enum.Enum):
  """Pre-clustering algorithm used to compress cached embeddings to U1."""
  # Legacy unweighted complete-linkage AHC (arXiv:2210.13690).
  CompleteLinkage = enum.auto()

  # Exact Lance-Williams weighted spherical Ward compression. Penalizes
  # merging already-heavy centroids by (w_a * w_b)/(w_a + w_b) * ||c_a-c_b||^2
  # so major speakers keep proportional centroid density across repeated
  # dynamic compressions instead of collapsing into single mega-centroids.
  WeightedWard = enum.auto()


def weighted_ward_compress(
    embeddings: np.ndarray,
    weights: typing.Optional[np.ndarray],
    n_clusters: int) -> np.ndarray:
  """Compress weighted embeddings to ``n_clusters`` via weighted spherical Ward.

  Uses the exact Lance-Williams Ward recurrence on L2-normalized embeddings
  with merge cost ``(w_a * w_b) / (w_a + w_b) * ||c_a - c_b||^2`` and
  cached per-row minima for fast incremental compression.

  Args:
    embeddings: 2D array of shape (n_samples, n_features)
    weights: optional positive weights of shape (n_samples,); defaults to ones
    n_clusters: target number of compressed centroids (1 <= n_clusters)

  Returns:
    labels: integer array of shape (n_samples,) in ``0..min(n, n_clusters)-1``
  """
  n = embeddings.shape[0]
  if n_clusters < 1:
    raise ValueError("n_clusters must be >= 1")
  if n <= n_clusters:
    return np.arange(n, dtype=int)

  norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
  unit = embeddings / np.maximum(norms, utils.EPS)
  if weights is None:
    w = np.ones(n, dtype=np.float64)
  else:
    w = np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1), utils.EPS)
    if w.shape[0] != n:
      raise ValueError("weights must have length equal to n_samples")

  unit32 = unit.astype(np.float32, copy=False)
  sim = np.clip(np.matmul(unit32, unit32.T).astype(np.float64), -1.0, 1.0)
  sq_d = np.maximum(2.0 * (1.0 - sim), 0.0)
  cost = (w[:, None] * w[None, :]) / (w[:, None] + w[None, :]) * sq_d
  np.fill_diagonal(cost, np.inf)

  row_min_idx = np.argmin(cost, axis=1)
  row_min_val = cost[np.arange(n), row_min_idx]

  active = np.ones(n, dtype=bool)
  parent = np.arange(n, dtype=np.intp)
  for _ in range(n - n_clusters):
    a = int(np.argmin(row_min_val))
    b = int(row_min_idx[a])
    if a > b:
      a, b = b, a
    wa = w[a]
    wb = w[b]
    wab = wa + wb
    d_ab = sq_d[a, b]
    new_sq_d = np.maximum(
        ((wa + w) * sq_d[a] + (wb + w) * sq_d[b] - w * d_ab) / (wab + w),
        0.0)
    sq_d[a] = new_sq_d
    sq_d[:, a] = new_sq_d
    sq_d[a, a] = 0.0
    w[a] = wab
    parent[b] = a
    active[b] = False

    new_cost = (wab * w) / (wab + w) * new_sq_d
    new_cost[~active] = np.inf
    new_cost[a] = np.inf
    cost[a] = new_cost
    cost[:, a] = new_cost
    cost[b, :] = np.inf
    cost[:, b] = np.inf
    row_min_val[b] = np.inf

    idx_a = int(np.argmin(new_cost))
    row_min_idx[a] = idx_a
    row_min_val[a] = new_cost[idx_a]

    stale = active & ((row_min_idx == a) | (row_min_idx == b))
    stale[a] = False
    better = active & (~stale) & (new_cost < row_min_val)
    better[a] = False
    if np.any(better):
      row_min_val[better] = new_cost[better]
      row_min_idx[better] = a
    stale_idx = np.flatnonzero(stale)
    if stale_idx.size > 0:
      ni = np.argmin(cost[stale_idx], axis=1)
      row_min_idx[stale_idx] = ni
      row_min_val[stale_idx] = cost[stale_idx, ni]

  # Resolve union-find roots and compact cluster IDs in deterministic order.
  roots = parent.copy()
  while True:
    nxt = roots[roots]
    if np.array_equal(nxt, roots):
      break
    roots = nxt
  _, labels = np.unique(roots, return_inverse=True)
  return labels.astype(int)


def match_labels(
    current: np.ndarray,
    previous: np.ndarray) -> np.ndarray:
  """Match current labels with previous labels using Hungarian algorithm."""
  # We can assign each label in current to one or many label(s) in previous.
  current = utils.enforce_ordered_labels(current).astype(np.int32)
  previous = previous.astype(np.int32)
  current_crop = current[:-1]
  if current_crop.shape != previous.shape:
    raise ValueError("current must have one more element than previous .")
  num_current = current_crop.max() + 1
  num_previous = max(previous.max() + 1, num_current)

  # Count each observed pair once per embedding, rather than scanning
  # the full history for every pair of possible labels. Negative previous
  # labels do not correspond to any column in the cost matrix.
  cost = np.zeros((num_current, num_previous), dtype=np.int32)
  valid = previous >= 0
  np.add.at(cost, (current_crop[valid], previous[valid]), 1)

  row_ind, col_ind = optimize.linear_sum_assignment(cost, maximize=True)

  # A label first seen in the last position has no history to match.
  label_map = np.arange(current.max() + 1, dtype=current.dtype)
  label_map[row_ind] = col_ind
  return label_map[current]


class MultiStageClusterer:
  """Multi-stage clustering class."""

  @classmethod
  def from_preset(cls, preset: str = "diarization", **overrides):
    """Create a configured ``MultiStageClusterer`` from a named preset.

    Supported presets: ``"diarization"``, ``"diarization_constrained"``,
    ``"multistage2022"``.
    """
    from spectralcluster import configs
    return configs.make_multistage_clusterer(preset, **overrides)

  def __init__(
      self,
      main_clusterer: spectral_clusterer.SpectralClusterer,
      fallback_threshold: float = 0.5,
      L: int = 50,
      U1: int = 100,
      U2: int = 600,
      deflicker: Deflicker = Deflicker.NoDeflicker,
      weighted_compression: bool = False,
      constraint_threshold: float = 1.0,
      turn_only_single_speaker: bool = False,
      pre_clusterer_type: PreClustererType = PreClustererType.CompleteLinkage,
      recluster_every: int = 1,
  ):
    if L < 0:
      raise ValueError("L must be >= 0")
    if U1 < max(1, L):
      raise ValueError("U1 must be >= max(1, L)")
    if U2 <= U1:
      raise ValueError("U2 must be > U1")
    if not isinstance(pre_clusterer_type, PreClustererType):
      raise TypeError("pre_clusterer_type must be a PreClustererType")
    if recluster_every < 1:
      raise ValueError("recluster_every must be >= 1")
    self.deflicker = deflicker
    self.weighted_compression = weighted_compression
    self.constraint_threshold = constraint_threshold
    self.turn_only_single_speaker = turn_only_single_speaker
    self.pre_clusterer_type = pre_clusterer_type
    self.recluster_every = int(recluster_every)

    # Main clusterer.
    self.main = copy.copy(main_clusterer)
    self.main.fallback_options = copy.copy(main_clusterer.fallback_options)

    if self.main.max_spectral_size:
      raise ValueError(
          "Do not set max_spectral_size for SpectralClusterer when "
          "using MultiStageClusterer.")

    # Lower bound of main clusterer.
    self.main.fallback_options.spectral_min_embeddings = L

    # Upper bound of main clusterer.
    self.U1 = U1

    # Upper bound of pre-clusterer.
    self.U2 = U2

    # Threshold for fallback AHC clusterer.
    self.main.fallback_options.agglomerative_threshold = fallback_threshold

    # Other configs for fallback.
    self.main.fallback_options.single_cluster_condition = (
        fallback_clusterer.SingleClusterCondition.FallbackClusterer)
    self.main.fallback_options.fallback_clusterer_type = (
        fallback_clusterer.FallbackClustererType.Agglomerative)

    # Pre-clusterer.
    self.pre = AgglomerativeClustering(
        n_clusters=U1,
        metric="cosine",
        linkage="complete")

    self.reset()

  @property
  def cache(self) -> typing.Optional[np.ndarray]:
    """Current cached embeddings/centroids view of shape (n_cached, dim)."""
    if self._cache_buf is None or self._cache_len == 0:
      return None
    return self._cache_buf[:self._cache_len]

  @cache.setter
  def cache(self, value: typing.Optional[np.ndarray]):
    if value is None:
      self._cache_buf = None
      self._cache_len = 0
      return
    arr = np.atleast_2d(value)
    cap = max(self.U2, arr.shape[0])
    self._cache_buf = np.empty((cap, arr.shape[1]), dtype=arr.dtype)
    self._cache_buf[:arr.shape[0]] = arr
    self._cache_len = arr.shape[0]

  def reset(self):
    """Reset cached streaming state."""
    # Pre-allocated buffer for cached centroids.
    self._cache_buf: typing.Optional[np.ndarray] = None
    self._cache_len: int = 0
    self._cache_weights: typing.Optional[np.ndarray] = None

    # Number of clustered embeddings.
    self.num_embeddings = 0

    # Array of shape (n_samples,), mapping from original embedding to compressed
    # centroid.
    self.compression_labels = None

    self.previous_output = None

    # Optional streaming speaker-turn constraint state.
    self._has_turn_scores = False
    self._any_speaker_turn = False
    self._last_cache_idx = -1
    self._cache_constraints: typing.Optional[np.ndarray] = None

    # Strided re-clustering fast-assignment cache.
    self._cluster_centroids: typing.Optional[np.ndarray] = None
    self._cluster_ids: typing.Optional[np.ndarray] = None
    self._steps_since_recluster: int = 0
    self._needs_flush: bool = False

  def _append_cache(self, embedding: np.ndarray):
    """Append a single embedding to the pre-allocated cache buffer."""
    vec = np.asarray(embedding).reshape(-1)
    if self._cache_buf is None:
      dtype = np.result_type(vec.dtype, np.float64)
      self._cache_buf = np.empty((self.U2, vec.shape[0]), dtype=dtype)
      self._cache_weights = np.ones(self.U2, dtype=np.float64)
      self._cache_len = 0
    elif self._cache_len >= self._cache_buf.shape[0]:
      new_cap = max(self.U2, self._cache_buf.shape[0] * 2)
      new_buf = np.empty(
          (new_cap, self._cache_buf.shape[1]), dtype=self._cache_buf.dtype)
      new_buf[:self._cache_len] = self._cache_buf[:self._cache_len]
      self._cache_buf = new_buf
      if self._cache_weights is not None:
        new_w = np.ones(new_cap, dtype=np.float64)
        new_w[:self._cache_len] = self._cache_weights[:self._cache_len]
        self._cache_weights = new_w
    self._cache_buf[self._cache_len] = vec
    if self._cache_weights is not None:
      self._cache_weights[self._cache_len] = 1.0
    self._cache_len += 1

  def _update_constraints_on_append(
      self,
      speaker_turn_score: typing.Optional[float]):
    """Record pairwise Must-Link / Cannot-Link constraint with previous turn."""
    if speaker_turn_score is None:
      return
    if speaker_turn_score < 0:
      raise ValueError("Speaker turn score must be larger or equal to 0.")
    self._has_turn_scores = True
    if self._cache_constraints is None:
      self._cache_constraints = np.zeros((self.U2, self.U2), dtype=np.float64)
    cur_idx = self._cache_len - 1
    if cur_idx >= self._cache_constraints.shape[0]:
      new_cap = max(self.U2, cur_idx + 1)
      new_mat = np.zeros((new_cap, new_cap), dtype=np.float64)
      old_n = self._cache_constraints.shape[0]
      new_mat[:old_n, :old_n] = self._cache_constraints
      self._cache_constraints = new_mat
    if self.num_embeddings == 1:
      self._last_cache_idx = cur_idx
      return
    if speaker_turn_score > self.constraint_threshold:
      self._any_speaker_turn = True
      val = -1.0
    elif speaker_turn_score == 0:
      val = 1.0
    else:
      val = 0.0
    if (val != 0.0 and self._last_cache_idx >= 0 and
        self._last_cache_idx != cur_idx):
      self._cache_constraints[self._last_cache_idx, cur_idx] = val
      self._cache_constraints[cur_idx, self._last_cache_idx] = val
    self._last_cache_idx = cur_idx

  def _compress_constraints(
      self,
      pre_labels: np.ndarray,
      n_centroids: int) -> typing.Optional[np.ndarray]:
    """Project cache-level pairwise constraints onto U1 pre-cluster centroids.
    """
    if self._cache_constraints is None or not self._has_turn_scores:
      return None
    sub = self._cache_constraints[:self._cache_len, :self._cache_len]
    if not np.any(sub):
      return np.zeros((n_centroids, n_centroids), dtype=np.float64)
    # Build (n_centroids, n_cache) membership indicator and aggregate scores.
    membership = np.zeros((n_centroids, self._cache_len), dtype=np.float64)
    membership[pre_labels, np.arange(self._cache_len)] = 1.0
    agg = membership @ sub @ membership.T
    np.fill_diagonal(agg, 0.0)
    return np.clip(agg, -1.0, 1.0)

  def _update_cluster_centroids(
      self,
      embeddings: np.ndarray,
      labels: np.ndarray,
      weights: typing.Optional[np.ndarray] = None):
    """Cache L2-normalized cluster centroids for O(K) fast-assign steps."""
    if embeddings.shape[0] == 0:
      self._cluster_centroids = None
      self._cluster_ids = None
      return
    uniq, inv = np.unique(labels, return_inverse=True)
    cents = utils.get_cluster_centroids(embeddings, inv, weights=weights)
    norms = np.linalg.norm(cents, axis=1, keepdims=True)
    self._cluster_centroids = (
        cents / np.maximum(norms, utils.EPS)).astype(np.float64, copy=False)
    self._cluster_ids = uniq.astype(int, copy=False)

  def _run_full_clustering(
      self,
      allow_compress: bool,
      same_len_deflicker: bool) -> np.ndarray:
    """Execute full main/pre clustering + optional U2 compression + deflicker.
    """
    cache_view = self.cache
    assert cache_view is not None
    use_constraints = (
        self._has_turn_scores and self.main.constraint_options is not None)

    centroid_embs: np.ndarray
    centroid_raw_labels: np.ndarray
    centroid_weights: typing.Optional[np.ndarray]

    if self.num_embeddings <= self.U1:
      c_mat = (
          self._cache_constraints[:self._cache_len, :self._cache_len]
          if (use_constraints and self._cache_constraints is not None)
          else None)
      raw_final = self.main.predict(cache_view, constraint_matrix=c_mat)
      centroid_embs = cache_view
      centroid_raw_labels = raw_final
      centroid_weights = None
    else:
      active_weights = (
          self._cache_weights[:self._cache_len]
          if (self.weighted_compression and self._cache_weights is not None)
          else None)
      if self.pre_clusterer_type == PreClustererType.WeightedWard:
        pre_labels = weighted_ward_compress(
            cache_view, active_weights, self.U1)
      else:
        pre_labels = self.pre.fit_predict(cache_view)
      pre_centroids = utils.get_cluster_centroids(
          cache_view, pre_labels, weights=active_weights)
      c_mat = (
          self._compress_constraints(pre_labels, pre_centroids.shape[0])
          if use_constraints else None)
      main_labels = self.main.predict(pre_centroids, constraint_matrix=c_mat)

      raw_final = utils.chain_labels(
          self.compression_labels,
          utils.chain_labels(pre_labels, main_labels))

      centroid_embs = pre_centroids
      centroid_raw_labels = main_labels
      centroid_weights = (
          np.bincount(
              pre_labels,
              weights=active_weights,
              minlength=pre_centroids.shape[0])
          if active_weights is not None else None)

      # Dynamic compression.
      if allow_compress and self._cache_len == self.U2:
        n_c = pre_centroids.shape[0]
        self._cache_buf[:n_c] = pre_centroids
        if self._cache_weights is not None:
          if self.weighted_compression:
            new_w = np.bincount(
                pre_labels,
                weights=self._cache_weights[:self._cache_len],
                minlength=n_c)
            self._cache_weights[:n_c] = new_w
          else:
            self._cache_weights[:n_c] = 1.0
        if self._cache_constraints is not None and self._has_turn_scores:
          comp_c = self._compress_constraints(pre_labels, n_c)
          self._cache_constraints.fill(0.0)
          if comp_c is not None:
            self._cache_constraints[:n_c, :n_c] = comp_c
          if self._last_cache_idx >= 0:
            self._last_cache_idx = int(pre_labels[self._last_cache_idx])
        self._cache_len = n_c
        self.compression_labels = utils.chain_labels(
            self.compression_labels, pre_labels)

    # Deflicker.
    final_labels = raw_final
    if self.num_embeddings > 1:
      if self.deflicker == Deflicker.OrderBased:
        final_labels = utils.enforce_ordered_labels(final_labels)
      elif (self.deflicker == Deflicker.Hungarian and
            self.previous_output is not None):
        prev_ref = (
            self.previous_output[:-1]
            if same_len_deflicker else self.previous_output)
        if prev_ref.shape[0] + 1 == final_labels.shape[0]:
          final_labels = match_labels(final_labels, prev_ref)

    if self.recluster_every > 1:
      uniq_raw, first_pos = np.unique(raw_final, return_index=True)
      rmap = {
          int(r): int(final_labels[p])
          for r, p in zip(uniq_raw, first_pos)
      }
      mapped_c_labels = np.array(
          [rmap.get(int(v), int(v)) for v in centroid_raw_labels], dtype=int)
      self._update_cluster_centroids(
          centroid_embs, mapped_c_labels, weights=centroid_weights)

    self._steps_since_recluster = 0
    self._needs_flush = False
    self.previous_output = final_labels
    return final_labels

  def flush(self) -> np.ndarray:
    """Run a final full clustering pass if recent steps used strided assign.

    When ``recluster_every > 1``, call ``flush()`` at the end of a stream to
    obtain exact full-precision labels identical to ``recluster_every=1``.
    When no steps are pending, returns ``previous_output`` immediately.
    """
    if self.previous_output is None or self.num_embeddings == 0:
      return np.array([], dtype=int)
    if not self._needs_flush:
      return self.previous_output
    return self._run_full_clustering(
        allow_compress=False, same_len_deflicker=True)

  def streaming_predict(
      self,
      embedding: np.ndarray,
      speaker_turn_score: typing.Optional[float] = None,
  ) -> np.ndarray:
    """A streaming prediction function.

    Note that this is not a simple online prediction class. It not only
    predicts the label of the next input, but also makes corrections to
    previously predicted labels.

    Args:
      embedding: 1D array of shape (n_features,) or 2D array of shape
        (1, n_features)
      speaker_turn_score: optional non-negative speaker turn confidence score
        between the previous embedding and this embedding (see
        ``ConstraintMatrix``). When provided and ``main_clusterer`` has
        ``constraint_options``, pairwise turn constraints are propagated into
        streaming clustering.

    Returns:
      final_labels: cluster label sequence of shape (num_embeddings,)
    """
    self.num_embeddings += 1
    self._append_cache(embedding)
    self._update_constraints_on_append(speaker_turn_score)

    # First input.
    if self.num_embeddings == 1:
      final_labels = np.array([0])
      self.previous_output = final_labels
      if self.recluster_every > 1 and self.cache is not None:
        self._update_cluster_centroids(self.cache, final_labels)
      self._steps_since_recluster = 0
      self._needs_flush = False
      return final_labels

    # Optional Stage 0 shortcut from arXiv:2210.13690 Section 3.1:
    # if turn scores are supplied and no turn has been detected yet, output
    # a single speaker immediately.
    if (self.turn_only_single_speaker and self._has_turn_scores and
        not self._any_speaker_turn):
      final_labels = np.zeros(self.num_embeddings, dtype=int)
      self.previous_output = final_labels
      return final_labels

    if self.num_embeddings > self.U1 and self.compression_labels is not None:
      self.compression_labels = np.append(
          self.compression_labels, int(self.compression_labels.max()) + 1)

    use_constraints = (
        self._has_turn_scores and self.main.constraint_options is not None)
    is_turn_event = (
        speaker_turn_score is not None and
        speaker_turn_score > self.constraint_threshold)
    can_skip = (
        self.recluster_every > 1 and
        self.num_embeddings > (
            self.main.fallback_options.spectral_min_embeddings) and
        self._cache_len < self.U2 and
        self._steps_since_recluster + 1 < self.recluster_every and
        self._cluster_centroids is not None and
        self._cluster_ids is not None and
        self.previous_output is not None and
        not (use_constraints and is_turn_event))
    if can_skip:
      assert self._cluster_centroids is not None
      assert self._cluster_ids is not None
      assert self.previous_output is not None
      vec = np.asarray(embedding, dtype=np.float64).reshape(-1)
      vec = vec / max(float(np.linalg.norm(vec)), utils.EPS)
      sims = np.matmul(self._cluster_centroids, vec)
      best_id = int(self._cluster_ids[int(np.argmax(sims))])
      final_labels = np.append(self.previous_output, best_id)
      self.previous_output = final_labels
      self._steps_since_recluster += 1
      self._needs_flush = True
      return final_labels

    return self._run_full_clustering(
        allow_compress=True, same_len_deflicker=False)

  def streaming_predict_sequence(
      self,
      embeddings: np.ndarray,
      speaker_turn_scores: typing.Optional[typing.Sequence[float]] = None,
      reset: bool = True,
  ) -> np.ndarray:
    """Stream an entire sequence of embeddings and return final labels.

    Args:
      embeddings: 2D array of shape (n_samples, n_features)
      speaker_turn_scores: optional sequence of length n_samples
      reset: whether to reset streaming state before processing

    Returns:
      final_labels: cluster labels of shape (n_samples,)
    """
    if not isinstance(embeddings, np.ndarray) or len(embeddings.shape) != 2:
      raise ValueError("embeddings must be a 2D numpy array")
    if (speaker_turn_scores is not None and
        len(speaker_turn_scores) != embeddings.shape[0]):
      raise ValueError(
          "speaker_turn_scores must have the same length as embeddings")
    if reset:
      self.reset()
    if embeddings.shape[0] == 0:
      return np.array([], dtype=int)
    labels = np.array([], dtype=int)
    for i in range(embeddings.shape[0]):
      score = (
          None
          if speaker_turn_scores is None
          else float(speaker_turn_scores[i]))
      labels = self.streaming_predict(embeddings[i], speaker_turn_score=score)
    if self._needs_flush:
      labels = self.flush()
    return labels
