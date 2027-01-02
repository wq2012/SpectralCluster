"""A spectral clusterer class to perform clustering."""

import collections.abc
import inspect
import warnings
import numpy as np
from scipy import optimize
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering
from spectralcluster import autotune
from spectralcluster import constraint
from spectralcluster import custom_distance_kmeans
from spectralcluster import discretize
from spectralcluster import fallback_clusterer
from spectralcluster import laplacian
from spectralcluster import nystrom
from spectralcluster import refinement
from spectralcluster import utils
from spectralcluster import vbx
import typing


AutoTune = autotune.AutoTune
AutoTuneProxy = autotune.AutoTuneProxy
ConstraintName = constraint.ConstraintName
ConstraintOptions = constraint.ConstraintOptions
FallbackOptions = fallback_clusterer.FallbackOptions
LaplacianType = laplacian.LaplacianType
RefinementName = refinement.RefinementName
RefinementOptions = refinement.RefinementOptions
EigenGapType = utils.EigenGapType


class SpectralClusterer:
  """Spectral clustering class."""

  def __init__(
      self,
      min_clusters: typing.Optional[int] = None,
      max_clusters: typing.Optional[int] = None,
      refinement_options: typing.Optional[RefinementOptions] = None,
      autotune: typing.Optional[AutoTune] = None,
      fallback_options: typing.Optional[FallbackOptions] = None,
      laplacian_type: typing.Optional[LaplacianType] = None,
      stop_eigenvalue: float = 1e-2,
      row_wise_renorm: bool = False,
      custom_dist: typing.Union[str, typing.Callable] = "cosine",
      max_iter: int = 300,
      constraint_options: typing.Optional[ConstraintOptions] = None,
      eigengap_type: EigenGapType = EigenGapType.Ratio,
      max_spectral_size: typing.Optional[int] = None,
      affinity_function: typing.Callable = utils.compute_affinity_matrix,
      post_eigen_cluster_function: typing.Callable = (
          custom_distance_kmeans.run_kmeans),
      random_state: int = 0,
      alignment_cost_tol: float = 0.05,
      eigengap_reg: float = 0.02,
      vbx_options: typing.Optional[vbx.VbxOptions] = None,
      nystrom_options: typing.Optional[nystrom.NystromOptions] = None):
    """Constructor of the clusterer.

    Args:
      min_clusters: minimal number of clusters allowed (only effective if not
        None)
      max_clusters: maximal number of clusters allowed (only effective if not
        None), can be used together with min_clusters to fix the number of
        clusters
      refinement_options: a RefinementOptions object that contains refinement
        arguments for the affinity matrix. If None, we will not refine
      autotune: an AutoTune object to automatically search p_percentile
      fallback_options: a FallbackOptions object to indicate when to run
        fallback clusterer instead of spectral clusterer
      laplacian_type: a LaplacianType. If None, we do not use a laplacian matrix
      stop_eigenvalue: when computing the number of clusters using Eigen Gap, we
        do not look at eigen values smaller than this value
      row_wise_renorm: if True, perform row-wise re-normalization on the
        spectral embeddings
      custom_dist: str or callable. custom distance measure for k-means. If a
        string, "cosine", "euclidean", "mahalanobis", or any other distance
        functions defined in scipy.spatial.distance can be used
      max_iter: the maximum number of iterations for the custom k-means
      constraint_options: a ConstraintOptions object that contains constraint
        arguments
      eigengap_type: the type of the eigengap computation
      max_spectral_size: the maximal size of input to the spectral clustering
        algorithm. If this is set, and the actual input size is larger than
        this value, then we are going to first use hierarchical clustering
        to reduce the input size to this number. This can significantly reduce
        the computational cost for steps like Laplacian matrix and eigen
        decomposition. However, please note that this may degrade the quality
        of the final clustering results. This corresponds to the U1 value in
        the multi-stage clustering paper (https://arxiv.org/abs/2210.13690)
      affinity_function: a function to compute the affinity matrix from the
        embeddings. This defaults to (cos(x,y)+1)/2
      post_eigen_cluster_function: a function to cluster the spectral embeddings
        after the eigenvalue computations. This function must have the same
        signature as custom_distance_kmeans.run_kmeans
      random_state: random seed for k-means initialization
      alignment_cost_tol: relative tolerance above minimum alignment cost when
        ``eigengap_type == EigenGapType.AlignmentCost`` (Zelnik-Manor & Perona,
        2004)
      eigengap_reg: additive regularization floor when
        ``eigengap_type == EigenGapType.RegularizedRatio``
      vbx_options: optional ``VbxOptions`` enabling pure-NumPy Variational
        Bayes HMM speaker refinement (temporal smoothing and automatic speaker
        pruning, particularly effective for reverberant far-field audio)
      nystrom_options: optional ``NystromOptions`` enabling O(N * m) Sparse
        Landmark Spectral Clustering (LSC) when ``n_samples >= min_samples``
    """
    if min_clusters is not None and min_clusters < 1:
      raise ValueError("min_clusters must be >= 1")
    if max_clusters is not None and max_clusters < 1:
      raise ValueError("max_clusters must be >= 1")
    if (min_clusters is not None and max_clusters is not None and
        min_clusters > max_clusters):
      raise ValueError("min_clusters must be <= max_clusters")
    self.min_clusters = min_clusters
    self.max_clusters = max_clusters
    if not refinement_options:
      self.refinement_options = refinement.RefinementOptions()
    else:
      self.refinement_options = refinement_options
    self.autotune = autotune
    if not fallback_options:
      self.fallback_options = fallback_clusterer.FallbackOptions(
          random_state=random_state)
    else:
      self.fallback_options = fallback_options
    self.laplacian_type = laplacian_type
    self.row_wise_renorm = row_wise_renorm
    self.stop_eigenvalue = stop_eigenvalue
    self.custom_dist = custom_dist
    self.max_iter = max_iter
    self.constraint_options = constraint_options
    self.eigengap_type = eigengap_type
    self.max_spectral_size = max_spectral_size
    self.affinity_function = affinity_function
    self.post_eigen_cluster_function = post_eigen_cluster_function
    self.random_state = random_state
    self.alignment_cost_tol = alignment_cost_tol
    self.eigengap_reg = eigengap_reg
    self.vbx_options = vbx_options
    self.nystrom_options = nystrom_options
    self.proba_: typing.Optional[np.ndarray] = None
    self.speaker_names_: typing.Optional[typing.Dict[int, str]] = None

  @classmethod
  def from_preset(cls, preset: str = "diarization", **overrides):
    """Create a configured ``SpectralClusterer`` from a named preset.

    Supported presets:
      - ``"diarization"``: Sparse von Mises-Fisher (exponential cosine) k-NN +
        GraphCut Laplacian + RegularizedRatio Auto-K + ClusterQR discretization
        for offline speaker diarization (default).
      - ``"diarization_farfield"``: Local-scaling sparse cosine SelfTuning +
        pure-NumPy Variational Bayes HMM (VBx) refinement for reverberant
        far-field audio (e.g., AMI SDM).
      - ``"diarization_large"``: O(N * m) Sparse Landmark Spectral Clustering
        (LSC / Nystrom) for multi-hour audio or large-scale corpora
        (N >= 2,500), falling back to exact sparse vMF on smaller inputs.
      - ``"diarization_constrained"``: Soft-constrained diarization via sparse
        smooth affinity integration (robust to noisy neural turn detectors).
      - ``"diarization_hard_constrained"``: Hard-constrained diarization with
        100% transitive Must-Link super-node contraction and 3-stage feasible
        Cannot-Link enforcement.
      - ``"general"``: General-purpose Auto-K clustering using Zelnik-Manor &
        Perona (2004) self-tuning sparse affinity, alignment-cost K selection,
        and pivoted-QR discretization.
      - ``"icassp2018"``: Exact Wang et al. (ICASSP 2018) paper configuration.
      - ``"turntodiarize"``: Exact Xia et al. (ICASSP 2022) configuration.
      - ``"nme2019"``: Exact Park et al. (IEEE SPL 2019) NME-SC configuration.

    Args:
      preset: name of the preset
      **overrides: keyword overrides passed to ``SpectralClusterer``

    Returns:
      a freshly constructed ``SpectralClusterer`` instance
    """
    from spectralcluster import configs
    return configs.make_clusterer(preset, **overrides)

  def get_params(self, deep: bool = True) -> typing.Dict[str, typing.Any]:
    """Get parameters for this estimator (scikit-learn compatible)."""
    del deep
    sig = inspect.signature(self.__init__)
    return {
        name: getattr(self, name)
        for name in sig.parameters
        if name != "self"
    }

  def set_params(self, **params):
    """Set parameters of this estimator (scikit-learn compatible)."""
    valid = set(self.get_params(deep=False).keys())
    for key, value in params.items():
      if key not in valid:
        raise ValueError(
            "Invalid parameter '{}' for SpectralClusterer.".format(key))
      setattr(self, key, value)
    if self.min_clusters is not None and self.min_clusters < 1:
      raise ValueError("min_clusters must be >= 1")
    if self.max_clusters is not None and self.max_clusters < 1:
      raise ValueError("max_clusters must be >= 1")
    if (self.min_clusters is not None and self.max_clusters is not None and
        self.min_clusters > self.max_clusters):
      raise ValueError("min_clusters must be <= max_clusters")
    return self

  def _resolve_constraint_options(
      self,
      constraint_matrix: typing.Optional[np.ndarray]) -> typing.Optional[
          ConstraintOptions]:
    """Return active ConstraintOptions, auto-enabling with warning if omitted.
    """
    if constraint_matrix is None:
      return self.constraint_options
    if self.constraint_options is not None:
      return self.constraint_options
    warnings.warn(
        "constraint_matrix was provided to SpectralClusterer without "
        "constraint_options; automatically enabling HardConstrained "
        "(Must-Link contraction + Cannot-Link enforcement). Pass "
        "constraint_options explicitly to customize or silence this warning.",
        UserWarning,
        stacklevel=3)
    return constraint.ConstraintOptions(
        constraint_name=ConstraintName.HardConstrained,
        apply_before_refinement=True,
        enforce_hard_constraints=True)

  def _zero_hard_cannot_links(
      self,
      affinity: typing.Union[np.ndarray, sparse.spmatrix],
      cl_adj: typing.Sequence[typing.Set[int]],
      comp_labels: typing.Optional[np.ndarray] = None) -> typing.Union[
          np.ndarray, sparse.csr_matrix]:
    """Zero out all hard Cannot-Link edges (including transitive ML-CL)."""
    if not any(len(nbs) > 0 for nbs in cl_adj):
      return affinity
    if sparse.issparse(affinity):
      coo = affinity.tocoo()
      if comp_labels is None:
        keep = np.array(
            [int(c) not in cl_adj[int(r)] for r, c in zip(coo.row, coo.col)],
            dtype=bool)
      else:
        keep = np.array([
            int(comp_labels[c]) not in cl_adj[int(comp_labels[r])]
            for r, c in zip(coo.row, coo.col)
        ], dtype=bool)
      out = sparse.csr_matrix(
          (coo.data[keep], (coo.row[keep], coo.col[keep])),
          shape=affinity.shape)
      out.eliminate_zeros()
      return out
    out_dense = np.array(affinity, dtype=float, copy=True)
    if comp_labels is None:
      for a, nbs in enumerate(cl_adj):
        for b in nbs:
          out_dense[a, b] = 0.0
      return out_dense
    members = [np.flatnonzero(comp_labels == c) for c in range(len(cl_adj))]
    for a, nbs in enumerate(cl_adj):
      if nbs and members[a].size > 0:
        for b in nbs:
          if members[b].size > 0:
            out_dense[np.ix_(members[a], members[b])] = 0.0
    return out_dense

  def _compute_eigenvectors_ncluster(
      self,
      affinity: typing.Union[np.ndarray, sparse.spmatrix],
      constraint_matrix: typing.Optional[np.ndarray] = None,
      p_percentile_override: typing.Optional[float] = None,
      refinement_sequence_override: typing.Optional[
          typing.Sequence[RefinementName]] = None,
      precomputed_sorted_rows: typing.Optional[np.ndarray] = None,
      constraint_options_override: typing.Optional[ConstraintOptions] = None,
      hard_cl_adj: typing.Optional[typing.Sequence[typing.Set[int]]] = None,
      hard_comp_labels: typing.Optional[np.ndarray] = None,
      min_clusters_override: typing.Optional[int] = None) -> (
          typing.Tuple[np.ndarray, int, float]):
    """Perform eigen decomposition and estimate the number of clusters.

    Perform affinity refinement, eigen decomposition and sort eigenvectors by
    the real part of eigenvalues. Estimate the number of clusters using EigenGap
    principle or eigenvector alignment cost.

    Args:
      affinity: the affinity matrix of input data (dense ndarray or sparse)
      constraint_matrix: numpy array of shape (n_samples, n_samples). The
        constraint matrix with prior information
      p_percentile_override: optional p_percentile override used during
        AutoTune search without mutating refinement_options mid-search
      refinement_sequence_override: optional sub-sequence of refinement steps
        (used when AutoTune caches pre-threshold refinement steps)
      precomputed_sorted_rows: optional pre-sorted row matrix for fast
        Percentile thresholding during AutoTune

    Returns:
      eigenvectors: sorted eigenvectors. numpy array of shape
      (n_samples, K) where K <= n_samples
      n_clusters: number of clusters as an integer
      max_delta_norm: normalized maximum eigen gap (or inverse alignment cost)
    """
    c_opts = (
        constraint_options_override
        if constraint_options_override is not None
        else self.constraint_options)
    eff_min_clusters = (
        min_clusters_override
        if min_clusters_override is not None
        else self.min_clusters)
    # Perform refinement operations on the affinity matrix.
    seq = list(
        refinement_sequence_override
        if refinement_sequence_override is not None
        else (self.refinement_options.refinement_sequence or []))
    has_post_constraint = bool(
        c_opts and
        not c_opts.apply_before_refinement and
        constraint_matrix is not None)
    use_affinity_eig = (
        not self.laplacian_type or
        self.laplacian_type == LaplacianType.Affinity)
    # When the final step before eigen-decomposition is RowWiseNormalize on a
    # real symmetric matrix Y with positive row maxima r, R^{-1} Y is similar
    # to the symmetric matrix R^{-1/2} Y R^{-1/2}. Keep the pre-normalized
    # matrix so we can use symmetric eigh/eigsh instead of dense np.linalg.eig.
    defer_row_norm = (
        bool(seq) and
        seq[-1] == RefinementName.RowWiseNormalize and
        use_affinity_eig and
        not has_post_constraint and
        not (hard_cl_adj and any(len(nbs) > 0 for nbs in hard_cl_adj)))
    run_seq = seq[:-1] if defer_row_norm else seq

    if run_seq:
      if sparse.issparse(affinity):
        affinity = affinity.toarray()
      used_sorted = False
      for refinement_name in run_seq:
        if (p_percentile_override is not None and
            refinement_name == RefinementName.RowWiseThreshold):
          thresh_op = refinement.RowWiseThreshold(
              p_percentile_override,
              self.refinement_options.thresholding_soft_multiplier,
              self.refinement_options.thresholding_type,
              self.refinement_options.thresholding_with_binarization,
              self.refinement_options.thresholding_preserve_diagonal)
          if (precomputed_sorted_rows is not None and not used_sorted and
              self.refinement_options.thresholding_type ==
              refinement.ThresholdType.Percentile):
            affinity = thresh_op.refine_with_sorted_rows(
                affinity, precomputed_sorted_rows)
            used_sorted = True
          else:
            affinity = thresh_op.refine(affinity)
        else:
          refinement_operator = self.refinement_options.get_refinement_operator(
              refinement_name)
          affinity = refinement_operator.refine(affinity)

    if has_post_constraint and c_opts is not None:
      if (sparse.issparse(affinity) and
          c_opts.constraint_name not in (
              ConstraintName.AffinityIntegration,
              ConstraintName.HardConstrained)):
        affinity = affinity.toarray()
      # Perform the constraint operation after refinement
      affinity = c_opts.constraint_operator.adjust_affinity(
          affinity, constraint_matrix)

    if hard_cl_adj:
      affinity = self._zero_hard_cannot_links(
          affinity, hard_cl_adj, comp_labels=hard_comp_labels)

    max_eigenvectors = None
    is_sp = sparse.issparse(affinity)
    if (self.max_clusters is not None and
        (is_sp or affinity.shape[0] >= utils._TRUNCATED_MIN_N)):
      max_eigenvectors = max(
          self.max_clusters + 1,
          (eff_min_clusters or 1))

    if use_affinity_eig:
      used_sym_rownorm = False
      if defer_row_norm:
        if sparse.issparse(affinity):
          affinity = affinity.toarray()
        if (np.isrealobj(affinity) and
            np.all(np.isfinite(affinity)) and
            np.allclose(affinity, affinity.T)):
          row_max = np.max(affinity, axis=1)
          if np.all(row_max > 1e-6):
            inv_sqrt_r = 1.0 / np.sqrt(row_max)
            sym_mat = inv_sqrt_r[:, None] * affinity * inv_sqrt_r[None, :]
            (eigenvalues, eigenvectors) = utils.compute_sorted_eigenvectors(
                sym_mat, descend=True, max_eigenvectors=max_eigenvectors)
            eigenvectors = inv_sqrt_r[:, None] * eigenvectors
            col_norms = np.linalg.norm(eigenvectors, axis=0, keepdims=True)
            eigenvectors = eigenvectors / np.maximum(col_norms, utils.EPS)
            used_sym_rownorm = True
        if not used_sym_rownorm:
          affinity = refinement.RowWiseNormalize().refine(affinity)
      if not used_sym_rownorm:
        # Perform eigen decomposition.
        (eigenvalues, eigenvectors) = utils.compute_sorted_eigenvectors(
            affinity, descend=True, max_eigenvectors=max_eigenvectors)
      if self.eigengap_type == EigenGapType.AlignmentCost:
        n_clusters, max_delta_norm = discretize.select_n_clusters_by_alignment(
            eigenvectors,
            min_clusters=(eff_min_clusters or 2),
            max_clusters=self.max_clusters,
            tol=self.alignment_cost_tol)
      else:
        # Get number of clusters.
        n_clusters, max_delta_norm = utils.compute_number_of_clusters(
            eigenvalues,
            max_clusters=self.max_clusters,
            stop_eigenvalue=self.stop_eigenvalue,
            eigengap_type=self.eigengap_type,
            descend=True,
            eigengap_reg=self.eigengap_reg,
            min_clusters=(eff_min_clusters or 2))
    else:
      # Direct normalized similarity fast path for GraphCut and symmetric
      # RandomWalk: L_sym = I - S where S = D^{-1/2} W D^{-1/2}, so the
      # smallest eigenvalues of L_sym equal (1 - mu) for the largest
      # eigenvalues mu of S, avoiding shifted Lanczos iterations.
      use_direct_sym = False
      use_sym_rw = False
      inv_sqrt_deg = None
      sim_norm = None
      if self.laplacian_type in (
          LaplacianType.GraphCut, LaplacianType.RandomWalk):
        if is_sp:
          aff_csr = affinity.tocsr()
          diff_sp = aff_csr - aff_csr.T
          sp_sym = (
              diff_sp.nnz == 0 or
              float(np.max(np.abs(diff_sp.data))) <= 1e-8)
          if sp_sym:
            deg = np.asarray(aff_csr.sum(axis=1)).ravel()
            if np.all(deg > 1e-4):
              use_direct_sym = True
              use_sym_rw = (self.laplacian_type == LaplacianType.RandomWalk)
              inv_sqrt_deg = 1.0 / np.sqrt(deg)
              d_is = sparse.diags(inv_sqrt_deg, format="csr")
              sim_norm = (d_is @ aff_csr @ d_is).tocsr()
        elif (np.isrealobj(affinity) and
              np.all(np.isfinite(affinity)) and
              np.allclose(affinity, affinity.T)):
          deg = np.sum(affinity, axis=1)
          if np.all(deg > 1e-4):
            use_direct_sym = True
            use_sym_rw = (self.laplacian_type == LaplacianType.RandomWalk)
            inv_sqrt_deg = 1.0 / np.sqrt(deg)
            sim_norm = inv_sqrt_deg[:, None] * affinity * inv_sqrt_deg[None, :]

      if use_direct_sym and sim_norm is not None:
        (mu, eigenvectors) = utils.compute_sorted_eigenvectors(
            sim_norm, descend=True, max_eigenvectors=max_eigenvectors)
        eigenvalues = np.maximum(1.0 - mu, 0.0)
        if use_sym_rw and inv_sqrt_deg is not None:
          eigenvectors = inv_sqrt_deg[:, None] * eigenvectors
          col_norms = np.linalg.norm(eigenvectors, axis=0, keepdims=True)
          eigenvectors = eigenvectors / np.maximum(col_norms, utils.EPS)
        max_ev = None
        if (self.eigengap_type == EigenGapType.NormalizedDiff and
            eigenvalues.shape[0] < sim_norm.shape[0]):
          max_ev = max(1.0 - utils.compute_min_eigenvalue(sim_norm), utils.EPS)
      else:
        laplacian_norm = laplacian.compute_laplacian(
            affinity, laplacian_type=self.laplacian_type)
        # Perform eigen decomposition. Eigen values are sorted ascending.
        (eigenvalues, eigenvectors) = utils.compute_sorted_eigenvectors(
            laplacian_norm, descend=False, max_eigenvectors=max_eigenvectors)
        max_ev = None
        if (self.eigengap_type == EigenGapType.NormalizedDiff and
            eigenvalues.shape[0] < laplacian_norm.shape[0]):
          max_ev = utils.compute_max_eigenvalue(laplacian_norm)

      if self.eigengap_type == EigenGapType.AlignmentCost:
        n_clusters, max_delta_norm = discretize.select_n_clusters_by_alignment(
            eigenvectors,
            min_clusters=(eff_min_clusters or 2),
            max_clusters=self.max_clusters,
            tol=self.alignment_cost_tol)
      else:
        # Get number of clusters. Eigen values are sorted in an ascending order
        n_clusters, max_delta_norm = utils.compute_number_of_clusters(
            eigenvalues,
            max_clusters=self.max_clusters,
            eigengap_type=self.eigengap_type,
            descend=False,
            max_eigenvalue=max_ev,
            eigengap_reg=self.eigengap_reg,
            min_clusters=(eff_min_clusters or 2))
    return eigenvectors, n_clusters, max_delta_norm

  def _reduce_size_and_predict(
      self,
      embeddings: np.ndarray,
      sample_weight: typing.Optional[np.ndarray] = None) -> np.ndarray:
    """Reduce the input size, then run spectral clustering.

    Args:
      embeddings: numpy array of shape (n_samples, n_features)
      sample_weight: optional non-negative sample weights of shape (n_samples,)

    Returns:
      labels: numpy array of shape (n_samples,)
    """
    ahc = AgglomerativeClustering(
        n_clusters=self.max_spectral_size,
        metric="cosine",
        linkage="complete")
    ahc_labels = ahc.fit_predict(embeddings)

    # Compute the centroids of the AHC clusters.
    ahc_centroids = utils.get_cluster_centroids(
        embeddings, ahc_labels, weights=sample_weight)

    centroid_weights = None
    if sample_weight is not None:
      n_c = ahc_centroids.shape[0]
      centroid_weights = np.bincount(
          np.asarray(ahc_labels, dtype=np.intp),
          weights=np.asarray(sample_weight, dtype=np.float64),
          minlength=n_c)

    # Run spectral clustering on AHC centroids.
    spectral_labels = self.predict(
        ahc_centroids, sample_weight=centroid_weights)

    # Convert spectral labels to final labels.
    final_labels = utils.chain_labels(ahc_labels, spectral_labels)
    self.labels_ = final_labels
    self.n_clusters_ = int(np.unique(final_labels).size)
    return final_labels

  def _apply_sample_weight(
      self,
      affinity: typing.Union[np.ndarray, sparse.spmatrix],
      sample_weight: np.ndarray) -> typing.Union[np.ndarray, sparse.spmatrix]:
    """Scale affinity entries symmetrically by sqrt(w_i * w_j)."""
    w = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
    if w.shape[0] != affinity.shape[0]:
      raise ValueError("sample_weight must have length equal to n_samples")
    if np.any(w < 0) or not np.all(np.isfinite(w)):
      raise ValueError("sample_weight must contain finite non-negative values")
    mean_w = float(np.mean(w))
    if mean_w <= utils.EPS:
      return affinity
    sqrt_w = np.sqrt(w / mean_w)
    if sparse.issparse(affinity):
      scale = sparse.diags(sqrt_w, format="csr")
      return (scale @ affinity.tocsr() @ scale).tocsr()
    return sqrt_w[:, None] * affinity * sqrt_w[None, :]

  def _run_post_eigen(
      self,
      spectral_embeddings: np.ndarray,
      n_clusters: int) -> np.ndarray:
    """Run configured post-eigen clusterer on spectral embeddings."""
    if self.post_eigen_cluster_function in (
        custom_distance_kmeans.run_kmeans,
        discretize.run_cluster_qr,
        discretize.run_discretize):
      return self.post_eigen_cluster_function(
          spectral_embeddings=spectral_embeddings,
          n_clusters=n_clusters,
          custom_dist=self.custom_dist,
          max_iter=self.max_iter,
          random_state=self.random_state)
    return self.post_eigen_cluster_function(
        spectral_embeddings=spectral_embeddings,
        n_clusters=n_clusters,
        custom_dist=self.custom_dist,
        max_iter=self.max_iter)

  def _predict_affinity_core(
      self,
      affinity: typing.Union[np.ndarray, sparse.spmatrix],
      constraint_matrix: typing.Optional[np.ndarray],
      embeddings: typing.Optional[np.ndarray],
      sample_weight: typing.Optional[np.ndarray],
      c_opts: typing.Optional[ConstraintOptions]) -> np.ndarray:
    """Core spectral clustering routine on an affinity matrix."""
    is_sp = sparse.issparse(affinity)
    num_embeddings = affinity.shape[0]
    hard_mode = bool(
        c_opts is not None and
        c_opts.enforce_hard_constraints and
        constraint_matrix is not None)
    n_comp = num_embeddings
    comp_labels: typing.Optional[np.ndarray] = None
    hard_cl_adj: typing.Optional[typing.List[typing.Set[int]]] = None
    w_orig: typing.Optional[np.ndarray] = None
    comp_weights: typing.Optional[np.ndarray] = None

    if hard_mode and c_opts is not None and constraint_matrix is not None:
      if constraint_matrix.shape != (num_embeddings, num_embeddings):
        raise ValueError(
            "affinity and constraint matrix must have the same shape")
      n_comp, comp_labels, hard_cl_adj = constraint.extract_hard_constraints(
          constraint_matrix, threshold=c_opts.hard_constraint_threshold)
      if n_comp == 1:
        self.labels_ = np.zeros(num_embeddings, dtype=int)
        self.n_clusters_ = 1
        return self.labels_
      w_orig = (
          np.ones(num_embeddings, dtype=np.float64)
          if sample_weight is None
          else np.asarray(sample_weight, dtype=np.float64).reshape(-1))
      if w_orig.shape[0] != num_embeddings:
        raise ValueError("sample_weight must have length equal to n_samples")
      if np.any(w_orig < 0) or not np.all(np.isfinite(w_orig)):
        raise ValueError(
            "sample_weight must contain finite non-negative values")
      comp_weights = np.bincount(
          comp_labels, weights=w_orig, minlength=n_comp)

    has_hard_ml = bool(hard_mode and n_comp < num_embeddings)
    has_hard_cl = bool(
        hard_cl_adj and any(len(nbs) > 0 for nbs in hard_cl_adj))
    eff_min_clusters = self.min_clusters
    if has_hard_cl:
      if self.max_clusters is not None and self.max_clusters < 2:
        raise ValueError(
            "Cannot satisfy hard Cannot-Link constraints with "
            "max_clusters={}.".format(self.max_clusters))
      eff_min_clusters = max(eff_min_clusters or 1, 2)

    if sample_weight is not None:
      affinity = self._apply_sample_weight(affinity, sample_weight)
      is_sp = sparse.issparse(affinity)

    # Make single-vs-multi cluster(s) decision (skipped when hard CL exists).
    if eff_min_clusters == 1 and not has_hard_cl:
      can_check_single = True
      if (self.fallback_options.single_cluster_condition ==
          fallback_clusterer.SingleClusterCondition.AffinityGmmBic and
          num_embeddings <= (
              self.fallback_options.single_cluster_affinity_diagonal_offset +
              1)):
        can_check_single = False
      if can_check_single:
        if fallback_clusterer.check_single_cluster(
                self.fallback_options, embeddings, affinity):
          self.labels_ = np.zeros(num_embeddings, dtype=int)
          self.n_clusters_ = 1
          return self.labels_

    # Apply constraint before refinement.
    if (c_opts and
        c_opts.apply_before_refinement and
        constraint_matrix is not None):
      if (is_sp and c_opts.constraint_name not in (
          ConstraintName.AffinityIntegration,
          ConstraintName.HardConstrained)):
        affinity = affinity.toarray()
        is_sp = False
      affinity = c_opts.constraint_operator.adjust_affinity(
          affinity, constraint_matrix)
      is_sp = sparse.issparse(affinity)

    if self.autotune:
      # Use Auto-tuning method to find a good p_percentile.
      if (not self.refinement_options.refinement_sequence or
          RefinementName.RowWiseThreshold
          not in self.refinement_options.refinement_sequence):
        raise ValueError(
            "AutoTune is only effective when the refinement sequence "
            "contains RowWiseThreshold")
      if is_sp:
        affinity = affinity.toarray()
        is_sp = False

      # Pre-compute refinement steps before RowWiseThreshold once, and
      # pre-sort rows once when Percentile thresholding is used.
      full_seq = list(self.refinement_options.refinement_sequence)
      thresh_idx = full_seq.index(RefinementName.RowWiseThreshold)
      pre_affinity = affinity
      for refinement_name in full_seq[:thresh_idx]:
        refinement_operator = self.refinement_options.get_refinement_operator(
            refinement_name)
        pre_affinity = refinement_operator.refine(pre_affinity)
      post_seq = full_seq[thresh_idx:]
      precomputed_sorted = None
      if (self.refinement_options.thresholding_type ==
          refinement.ThresholdType.Percentile):
        work = np.copy(pre_affinity)
        if self.refinement_options.thresholding_preserve_diagonal:
          np.fill_diagonal(work, 0.0)
        precomputed_sorted = np.sort(work, axis=1)

      def p_percentile_to_ratio(p_percentile: float) -> (
          typing.Tuple[float, np.ndarray, int]):
        """Compute the `ratio` given a `p_percentile` value."""
        (eigenvectors, n_clusters,
         max_delta_norm) = self._compute_eigenvectors_ncluster(
             pre_affinity,
             constraint_matrix,
             p_percentile_override=p_percentile,
             refinement_sequence_override=post_seq,
             precomputed_sorted_rows=precomputed_sorted,
             constraint_options_override=c_opts,
             hard_cl_adj=hard_cl_adj,
             hard_comp_labels=comp_labels,
             min_clusters_override=eff_min_clusters)
        denom = max(float(max_delta_norm), utils.EPS)
        if self.autotune.proxy == AutoTuneProxy.PercentileSqrtOverNME:
          ratio = np.sqrt(1 - p_percentile) / denom
        elif self.autotune.proxy == AutoTuneProxy.PercentileOverNME:
          ratio = (1 - p_percentile) / denom
        else:
          raise ValueError("Unsupported value of AutoTuneProxy")
        return ratio, eigenvectors, n_clusters

      eigenvectors, n_clusters, best_p_percentile = self.autotune.tune(
          p_percentile_to_ratio, n_samples=num_embeddings)
      self.refinement_options.p_percentile = best_p_percentile
      self.best_p_percentile_ = float(best_p_percentile)
    else:
      # Do not use Auto-tune.
      (eigenvectors, n_clusters,
       max_delta_norm) = self._compute_eigenvectors_ncluster(
           affinity,
           constraint_matrix,
           constraint_options_override=c_opts,
           hard_cl_adj=hard_cl_adj,
           hard_comp_labels=comp_labels,
           min_clusters_override=eff_min_clusters)
      self.max_eigengap_ = float(max_delta_norm)

    if eff_min_clusters is not None:
      n_clusters = max(n_clusters, eff_min_clusters)
    if self.max_clusters is not None:
      n_clusters = min(n_clusters, self.max_clusters)
    upper_k = n_comp if hard_mode else num_embeddings
    n_clusters = max(1, min(n_clusters, upper_k))

    if n_clusters == 1 and not has_hard_cl:
      labels = np.zeros(num_embeddings, dtype=int)
      self.labels_ = labels
      self.n_clusters_ = 1
      return labels

    if hard_mode and (has_hard_ml or has_hard_cl):
      assert comp_labels is not None
      assert w_orig is not None
      assert comp_weights is not None
      max_k_try = (
          min(self.max_clusters, n_comp)
          if self.max_clusters is not None
          else n_comp)
      max_k_try = min(max_k_try, eigenvectors.shape[1])
      p_mat = (
          sparse.csr_matrix(
              (w_orig, (np.arange(num_embeddings), comp_labels)),
              shape=(num_embeddings, n_comp))
          if has_hard_ml else None)
      for k_try in range(n_clusters, max_k_try + 1):
        spec_emb = eigenvectors[:, :k_try]
        if self.row_wise_renorm:
          rows_norm = np.linalg.norm(spec_emb, axis=1, ord=2)
          spec_emb = spec_emb / np.reshape(
              np.maximum(rows_norm, utils.EPS), (num_embeddings, 1))
        init_full = self._run_post_eigen(spec_emb, k_try)
        if has_hard_ml and p_mat is not None:
          u_sup = (p_mat.T @ spec_emb) / np.maximum(
              comp_weights[:, None], utils.EPS)
          u_norms = np.linalg.norm(u_sup, axis=1, keepdims=True)
          u_sup = u_sup / np.maximum(u_norms, utils.EPS)
          votes = np.zeros((n_comp, k_try), dtype=np.float64)
          np.add.at(votes, (comp_labels, init_full), w_orig)
          init_sup = np.argmax(votes, axis=1)
        else:
          u_sup = spec_emb
          init_sup = init_full

        if has_hard_cl and hard_cl_adj is not None:
          y_sup = constraint.assign_with_cannot_link(
              u_sup,
              hard_cl_adj,
              k_try,
              init_labels=init_sup,
              node_weights=comp_weights)
          if y_sup is None:
            continue
        else:
          y_sup = init_sup

        labels = y_sup[comp_labels] if has_hard_ml else y_sup
        self.labels_ = labels
        self.n_clusters_ = int(np.unique(labels).size)
        return labels
      raise ValueError(
          "Cannot satisfy hard Cannot-Link constraints with "
          "max_clusters={}.".format(self.max_clusters))

    if (self.vbx_options is not None and
        embeddings is not None and
        num_embeddings >= 3):
      is_fixed_k = (
          self.min_clusters is not None and
          self.max_clusters is not None and
          self.min_clusters == self.max_clusters)
      if is_fixed_k or self.vbx_options.init_overcluster == 0:
        k_vbx_init = n_clusters
      else:
        k_cap = min(upper_k, eigenvectors.shape[1])
        k_target = min(
            self.vbx_options.init_overcluster,
            max(2, num_embeddings // 15))
        k_vbx_init = max(n_clusters, min(k_cap, k_target))
        k_vbx_init = max(1, min(k_vbx_init, k_cap))
      vbx_spec = eigenvectors[:, :k_vbx_init]
      if self.row_wise_renorm:
        rows_norm = np.linalg.norm(vbx_spec, axis=1, ord=2)
        vbx_spec = vbx_spec / np.reshape(
            np.maximum(rows_norm, utils.EPS), (num_embeddings, 1))
      init_labels = self._run_post_eigen(vbx_spec, k_vbx_init)
      min_k_vbx = (
          int(self.min_clusters)
          if (is_fixed_k and self.min_clusters is not None)
          else max(1, eff_min_clusters or 1))
      labels, proba = vbx.vbx_refine_with_proba(
          embeddings,
          init_labels,
          options=self.vbx_options,
          sample_weight=sample_weight,
          min_clusters=min_k_vbx)
      self.labels_ = labels
      self.n_clusters_ = int(np.unique(labels).size)
      self.proba_ = proba
      return labels

    # Get spectral embeddings.
    spectral_embeddings = eigenvectors[:, :n_clusters]

    if self.row_wise_renorm:
      # Perform row wise re-normalization.
      rows_norm = np.linalg.norm(spectral_embeddings, axis=1, ord=2)
      spectral_embeddings = spectral_embeddings / np.reshape(
          np.maximum(rows_norm, utils.EPS), (num_embeddings, 1))

    labels = self._run_post_eigen(spectral_embeddings, n_clusters)
    self.labels_ = labels
    self.n_clusters_ = int(n_clusters)
    self.proba_ = None
    return labels

  def predict_with_affinity(
      self,
      affinity: typing.Union[np.ndarray, sparse.spmatrix],
      constraint_matrix: typing.Optional[np.ndarray] = None,
      embeddings: typing.Optional[np.ndarray] = None,
      sample_weight: typing.Optional[np.ndarray] = None) -> np.ndarray:
    """Perform spectral clustering directly on a precomputed affinity matrix.

    Args:
      affinity: numpy array or scipy sparse matrix of shape
        (n_samples, n_samples)
      constraint_matrix: numpy array of shape (n_samples, n_samples). The
        constraint matrix with prior information
      embeddings: optional numpy array of shape (n_samples, n_features), only
        used if single_cluster_condition is FallbackClusterer
      sample_weight: optional non-negative sample weights of shape (n_samples,)

    Returns:
      labels: numpy array of shape (n_samples,)

    Raises:
      TypeError: if affinity has wrong type
      ValueError: if affinity has wrong shape or hard constraints are
        contradictory / infeasible
    """
    is_sp = sparse.issparse(affinity)
    if not isinstance(affinity, np.ndarray) and not is_sp:
      raise TypeError("affinity must be a numpy array or sparse matrix")
    if len(affinity.shape) != 2 or affinity.shape[0] != affinity.shape[1]:
      raise ValueError("affinity must be a 2D square matrix")

    num_embeddings = affinity.shape[0]
    self.best_p_percentile_ = None
    self.max_eigengap_ = None
    if num_embeddings == 0:
      self.labels_ = np.array([], dtype=int)
      self.n_clusters_ = 0
      return self.labels_
    if num_embeddings == 1:
      self.labels_ = np.array([0], dtype=int)
      self.n_clusters_ = 1
      return self.labels_

    c_opts = self._resolve_constraint_options(constraint_matrix)
    return self._predict_affinity_core(
        affinity, constraint_matrix, embeddings, sample_weight, c_opts)

  def predict(
      self,
      embeddings: np.ndarray,
      constraint_matrix: typing.Optional[np.ndarray] = None,
      sample_weight: typing.Optional[np.ndarray] = None) -> np.ndarray:
    """Perform spectral clustering on data embeddings.

    The spectral clustering is performed on an affinity matrix.

    Args:
      embeddings: numpy array of shape (n_samples, n_features)
      constraint_matrix: numpy array of shape (n_samples, n_samples). The
        constraint matrix with prior information
      sample_weight: optional non-negative sample weights of shape (n_samples,)

    Returns:
      labels: numpy array of shape (n_samples,)

    Raises:
      TypeError: if embeddings has wrong type
      ValueError: if embeddings has wrong shape or hard constraints are
        contradictory / infeasible
      RuntimeError: if max_spectral_size is set and constraint_matrix is given
    """
    if not isinstance(embeddings, np.ndarray):
      raise TypeError("embeddings must be a numpy array")
    if len(embeddings.shape) != 2:
      raise ValueError("embeddings must be 2-dimensional")

    num_embeddings = embeddings.shape[0]
    if num_embeddings == 0:
      self.labels_ = np.array([], dtype=int)
      self.n_clusters_ = 0
      return self.labels_
    if num_embeddings == 1:
      self.labels_ = np.array([0], dtype=int)
      self.n_clusters_ = 1
      return self.labels_

    c_opts = self._resolve_constraint_options(constraint_matrix)
    hard_mode = bool(
        c_opts is not None and
        c_opts.enforce_hard_constraints and
        constraint_matrix is not None)

    # Check whether we need to run fallback clusterer instead.
    if (not hard_mode and
        num_embeddings < self.fallback_options.spectral_min_embeddings):
      temp_clusterer = fallback_clusterer.FallbackClusterer(
          self.fallback_options)
      labels = temp_clusterer.predict(embeddings)
      self.labels_ = labels
      self.n_clusters_ = int(np.unique(labels).size)
      return labels

    # Check whether the input size is too big for running spectral clustering.
    if (self.max_spectral_size is not None
        and num_embeddings > self.max_spectral_size):
      if constraint_matrix is not None:
        raise RuntimeError(
            "Cannot handle constraint_matrix when max_spectral_size is set")
      if (self.max_spectral_size < 2 or
         (self.max_clusters and self.max_spectral_size <= self.max_clusters) or
         (self.min_clusters and self.max_spectral_size <= self.min_clusters)):
        raise ValueError(
            "max_spectral_size should be a relatively big number")
      return self._reduce_size_and_predict(
          embeddings, sample_weight=sample_weight)

    # Use O(N * m) Sparse Landmark Spectral Clustering on large inputs when
    # configured (and no pairwise constraints / AutoTune grid search apply).
    if (self.nystrom_options is not None and
        num_embeddings >= self.nystrom_options.min_samples and
        constraint_matrix is None and
        self.autotune is None):
      return self._predict_nystrom(embeddings, sample_weight=sample_weight)

    # Compute affinity matrix.
    affinity = self.affinity_function(embeddings)

    return self._predict_affinity_core(
        affinity, constraint_matrix, embeddings, sample_weight, c_opts)

  def _predict_nystrom(
      self,
      embeddings: np.ndarray,
      sample_weight: typing.Optional[np.ndarray] = None) -> np.ndarray:
    """Run O(N * m) Sparse Landmark Spectral Clustering (LSC)."""
    num_embeddings = embeddings.shape[0]
    self.best_p_percentile_ = None
    self.max_eigengap_ = None
    self.proba_ = None

    if (self.min_clusters == 1 and
        self.fallback_options.single_cluster_condition ==
        fallback_clusterer.SingleClusterCondition.FallbackClusterer):
      if fallback_clusterer.check_single_cluster(
              self.fallback_options, embeddings, None):
        self.labels_ = np.zeros(num_embeddings, dtype=int)
        self.n_clusters_ = 1
        return self.labels_

    n_comp = max(
        (self.max_clusters or 15) + 1,
        (self.min_clusters or 1),
        16)
    eigenvalues, eigenvectors = nystrom.landmark_spectral_embedding(
        embeddings,
        options=self.nystrom_options,
        n_components=n_comp,
        sample_weight=sample_weight)

    if self.eigengap_type == EigenGapType.AlignmentCost:
      n_clusters, max_delta_norm = discretize.select_n_clusters_by_alignment(
          eigenvectors,
          min_clusters=(self.min_clusters or 2),
          max_clusters=self.max_clusters,
          tol=self.alignment_cost_tol)
    else:
      n_clusters, max_delta_norm = utils.compute_number_of_clusters(
          eigenvalues,
          max_clusters=self.max_clusters,
          eigengap_type=self.eigengap_type,
          descend=False,
          max_eigenvalue=1.0,
          eigengap_reg=self.eigengap_reg,
          min_clusters=(self.min_clusters or 2))
    self.max_eigengap_ = float(max_delta_norm)

    if self.min_clusters is not None:
      n_clusters = max(n_clusters, self.min_clusters)
    if self.max_clusters is not None:
      n_clusters = min(n_clusters, self.max_clusters)
    n_clusters = max(1, min(n_clusters, eigenvectors.shape[1]))

    if n_clusters == 1:
      labels = np.zeros(num_embeddings, dtype=int)
      self.labels_ = labels
      self.n_clusters_ = 1
      return labels

    if self.vbx_options is not None and num_embeddings >= 3:
      is_fixed_k = (
          self.min_clusters is not None and
          self.max_clusters is not None and
          self.min_clusters == self.max_clusters)
      if is_fixed_k or self.vbx_options.init_overcluster == 0:
        k_vbx_init = n_clusters
      else:
        k_cap = eigenvectors.shape[1]
        k_target = min(
            self.vbx_options.init_overcluster,
            max(2, num_embeddings // 15))
        k_vbx_init = max(1, min(max(n_clusters, min(k_cap, k_target)), k_cap))
      vbx_spec = eigenvectors[:, :k_vbx_init]
      if self.row_wise_renorm:
        rows_norm = np.linalg.norm(vbx_spec, axis=1, ord=2)
        vbx_spec = vbx_spec / np.reshape(
            np.maximum(rows_norm, utils.EPS), (num_embeddings, 1))
      init_labels = self._run_post_eigen(vbx_spec, k_vbx_init)
      min_k_vbx = (
          int(self.min_clusters)
          if (is_fixed_k and self.min_clusters is not None)
          else max(1, self.min_clusters or 1))
      labels, proba = vbx.vbx_refine_with_proba(
          embeddings,
          init_labels,
          options=self.vbx_options,
          sample_weight=sample_weight,
          min_clusters=min_k_vbx)
      self.labels_ = labels
      self.n_clusters_ = int(np.unique(labels).size)
      self.proba_ = proba
      return labels

    spectral_embeddings = eigenvectors[:, :n_clusters]
    if self.row_wise_renorm:
      rows_norm = np.linalg.norm(spectral_embeddings, axis=1, ord=2)
      spectral_embeddings = spectral_embeddings / np.reshape(
          np.maximum(rows_norm, utils.EPS), (num_embeddings, 1))
    labels = self._run_post_eigen(spectral_embeddings, n_clusters)
    self.labels_ = labels
    self.n_clusters_ = int(n_clusters)
    return labels

  def fit(
      self,
      embeddings: np.ndarray,
      y: typing.Any = None,
      constraint_matrix: typing.Optional[np.ndarray] = None,
      sample_weight: typing.Optional[np.ndarray] = None):
    """Fit spectral clustering on data embeddings (scikit-learn compatible).

    Sets ``labels_`` and ``n_clusters_`` and returns ``self``.

    Args:
      embeddings: numpy array of shape (n_samples, n_features)
      y: ignored (kept for scikit-learn estimator compatibility)
      constraint_matrix: optional pairwise constraint matrix
      sample_weight: optional non-negative sample weights

    Returns:
      self
    """
    del y
    self.predict(
        embeddings,
        constraint_matrix=constraint_matrix,
        sample_weight=sample_weight)
    return self

  def fit_predict(
      self,
      embeddings: np.ndarray,
      constraint_matrix: typing.Optional[np.ndarray] = None,
      y: typing.Any = None,
      sample_weight: typing.Optional[np.ndarray] = None) -> np.ndarray:
    """Perform spectral clustering on data embeddings (sklearn-compatible).

    Args:
      embeddings: numpy array of shape (n_samples, n_features)
      constraint_matrix: numpy array of shape (n_samples, n_samples). The
        constraint matrix with prior information
      y: ignored (kept for scikit-learn compatibility)
      sample_weight: optional non-negative sample weights

    Returns:
      labels: numpy array of shape (n_samples,)
    """
    del y
    return self.predict(
        embeddings,
        constraint_matrix=constraint_matrix,
        sample_weight=sample_weight)

  def predict_proba(
      self,
      embeddings: np.ndarray,
      constraint_matrix: typing.Optional[np.ndarray] = None,
      sample_weight: typing.Optional[np.ndarray] = None,
      temperature: float = 0.12) -> np.ndarray:
    """Estimate calibrated per-sample cluster assignment probabilities.

    When ``vbx_options`` is configured, returns the exact Variational Bayes HMM
    posterior responsibilities ``gamma``. Otherwise, computes temperature-scaled
    cosine softmax posteriors against the weighted L2-normalized cluster
    centroids discovered by ``predict()``.

    Args:
      embeddings: numpy array of shape (n_samples, n_features)
      constraint_matrix: optional pairwise constraint matrix
      sample_weight: optional non-negative sample weights
      temperature: positive softmax temperature for non-VBx cosine posteriors

    Returns:
      proba: float64 array of shape (n_samples, n_clusters) with rows summing
        to 1.0 (or shape (0, 0) when n_samples == 0)
    """
    if temperature <= 0:
      raise ValueError("temperature must be > 0")
    labels = self.predict(
        embeddings,
        constraint_matrix=constraint_matrix,
        sample_weight=sample_weight)
    n_samples = embeddings.shape[0]
    if n_samples == 0:
      empty = np.zeros((0, 0), dtype=np.float64)
      self.proba_ = empty
      return empty
    if self.proba_ is not None and self.proba_.shape[0] == n_samples:
      return self.proba_.copy()

    uniq, inv = np.unique(labels, return_inverse=True)
    n_clusters = int(uniq.size)
    if n_clusters <= 1:
      ones = np.ones((n_samples, 1), dtype=np.float64)
      self.proba_ = ones
      return ones

    emb_f = np.asarray(embeddings, dtype=np.float64)
    norms = np.linalg.norm(emb_f, axis=1, keepdims=True)
    unit = emb_f / np.maximum(norms, utils.EPS)
    centroids = utils.get_cluster_centroids(
        unit, inv, weights=sample_weight)
    c_norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    centroids = centroids / np.maximum(c_norms, utils.EPS)

    logits = np.matmul(unit, centroids.T) / float(temperature)
    logits -= np.max(logits, axis=1, keepdims=True)
    probs = np.exp(np.maximum(logits, -700.0))
    probs /= np.maximum(np.sum(probs, axis=1, keepdims=True), 1e-300)
    self.proba_ = probs
    return probs.copy()

  def predict_top_k(
      self,
      embeddings: np.ndarray,
      top_k: int = 2,
      min_prob: float = 0.0,
      constraint_matrix: typing.Optional[np.ndarray] = None,
      sample_weight: typing.Optional[np.ndarray] = None,
      temperature: float = 0.12) -> typing.Tuple[np.ndarray, np.ndarray]:
    """Return top-k cluster assignments and probabilities per sample.

    Useful for overlap-aware speaker diarization: secondary speakers whose
    posterior probability exceeds ``min_prob`` indicate overlapping speech.

    Args:
      embeddings: numpy array of shape (n_samples, n_features)
      top_k: number of top clusters to return per sample (>= 1)
      min_prob: minimum probability threshold for ranks >= 1; secondary entries
        below ``min_prob`` receive label ``-1`` (rank 0 is always retained)
      constraint_matrix: optional pairwise constraint matrix
      sample_weight: optional non-negative sample weights
      temperature: softmax temperature passed to ``predict_proba``

    Returns:
      top_labels: int array of shape (n_samples, min(top_k, n_clusters))
      top_probs: float64 array of shape (n_samples, min(top_k, n_clusters))
    """
    if top_k < 1:
      raise ValueError("top_k must be >= 1")
    if min_prob < 0.0 or min_prob > 1.0:
      raise ValueError("min_prob must be in [0.0, 1.0]")
    proba = self.predict_proba(
        embeddings,
        constraint_matrix=constraint_matrix,
        sample_weight=sample_weight,
        temperature=temperature)
    n_samples, n_clusters = proba.shape
    if n_samples == 0 or n_clusters == 0:
      return (
          np.zeros((n_samples, 0), dtype=int),
          np.zeros((n_samples, 0), dtype=np.float64))
    k_ret = min(int(top_k), n_clusters)
    order = np.argsort(-proba, axis=1)[:, :k_ret]
    top_probs = np.take_along_axis(proba, order, axis=1)
    top_labels = order.astype(int)
    if min_prob > 0.0 and k_ret > 1:
      mask_low = top_probs[:, 1:] < min_prob
      top_labels[:, 1:][mask_low] = -1
    return top_labels, top_probs

  def predict_with_enrollment(
      self,
      embeddings: np.ndarray,
      enrollment_embeddings: typing.Union[
          np.ndarray, typing.Mapping[str, np.ndarray]],
      enrollment_threshold: float = 0.50,
      constraint_matrix: typing.Optional[np.ndarray] = None,
      sample_weight: typing.Optional[np.ndarray] = None,
      unknown_prefix: str = "unknown_") -> typing.Tuple[
          np.ndarray, typing.Dict[int, str]]:
    """Semi-supervised clustering with enrolled speaker voiceprints.

    Clusters ``embeddings`` with automatic speaker-count estimation, then solves
    optimal threshold-gated Hungarian matching between discovered cluster
    centroids and enrolled speaker prototypes:

    - Present enrolled speakers receive deterministic integer IDs ``0..M-1``
      matching their enrollment order (with their registered names).
    - Absent enrolled speakers receive zero audio assignments (preventing
      false alarms when an enrolled user does not speak).
    - Unenrolled / unknown speakers are discovered automatically and assigned
      IDs ``M, M+1, ...`` named ``f"{unknown_prefix}0"``, etc.

    Args:
      embeddings: 2D array of shape (n_samples, n_features)
      enrollment_embeddings: either a mapping ``{speaker_name: embedding}``
        where each value has shape ``(n_features,)`` or ``(n_utts, n_features)``
        (automatically averaged and L2-normalized), or a 1D/2D numpy array of
        shape ``(n_features,)`` or ``(n_enrolled, n_features)``
      enrollment_threshold: minimum cosine similarity in ``[-1, 1]`` between an
        enrolled prototype and a cluster centroid to accept the identity match
      constraint_matrix: optional pairwise constraint matrix on ``embeddings``
      sample_weight: optional non-negative sample weights on ``embeddings``
      unknown_prefix: name prefix for newly discovered unenrolled speakers

    Returns:
      labels: int array of shape (n_samples,)
      label_to_name: dictionary mapping each assigned label ID to speaker name
    """
    if not isinstance(embeddings, np.ndarray) or embeddings.ndim != 2:
      raise ValueError("embeddings must be a 2-dimensional numpy array")
    if not (-1.0 <= enrollment_threshold <= 1.0):
      raise ValueError("enrollment_threshold must be in [-1.0, 1.0]")

    n_samples, n_features = embeddings.shape
    enrolled_names: typing.List[str] = []
    proto_list: typing.List[np.ndarray] = []

    if isinstance(enrollment_embeddings, collections.abc.Mapping):
      if not enrollment_embeddings:
        raise ValueError("enrollment_embeddings must not be empty")
      for name, vec in enrollment_embeddings.items():
        arr = np.asarray(vec, dtype=np.float64)
        if arr.ndim == 1:
          proto = arr
        elif arr.ndim == 2 and arr.shape[0] >= 1:
          v_norms = np.linalg.norm(arr, axis=1, keepdims=True)
          proto = np.mean(arr / np.maximum(v_norms, utils.EPS), axis=0)
        else:
          raise ValueError(
              "Each enrollment entry must be a 1D or non-empty 2D array")
        if proto.shape[0] != n_features:
          raise ValueError(
              "Enrollment feature dim {} does not match embeddings dim {}"
              .format(proto.shape[0], n_features))
        proto = proto / max(float(np.linalg.norm(proto)), utils.EPS)
        enrolled_names.append(str(name))
        proto_list.append(proto)
    else:
      arr = np.asarray(enrollment_embeddings, dtype=np.float64)
      if arr.ndim == 1:
        arr = arr.reshape(1, -1)
      if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(
            "enrollment_embeddings must be a non-empty 1D or 2D array")
      if arr.shape[1] != n_features:
        raise ValueError(
            "Enrollment feature dim {} does not match embeddings dim {}"
            .format(arr.shape[1], n_features))
      v_norms = np.linalg.norm(arr, axis=1, keepdims=True)
      normed = arr / np.maximum(v_norms, utils.EPS)
      for idx in range(normed.shape[0]):
        enrolled_names.append("enrolled_{}".format(idx))
        proto_list.append(normed[idx])

    if n_samples == 0:
      empty_y = np.array([], dtype=int)
      self.labels_ = empty_y
      self.n_clusters_ = 0
      self.speaker_names_ = {}
      return empty_y, {}

    raw_labels = self.predict(
        embeddings,
        constraint_matrix=constraint_matrix,
        sample_weight=sample_weight)
    _, compact = np.unique(raw_labels, return_inverse=True)

    emb_f = np.asarray(embeddings, dtype=np.float64)
    norms = np.linalg.norm(emb_f, axis=1, keepdims=True)
    unit = emb_f / np.maximum(norms, utils.EPS)
    centroids = utils.get_cluster_centroids(
        unit, compact, weights=sample_weight)
    c_norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    centroids = centroids / np.maximum(c_norms, utils.EPS)

    proto_mat = np.vstack(proto_list)
    n_enrolled = proto_mat.shape[0]
    sim_ec = np.matmul(proto_mat, centroids.T)

    row_ind, col_ind = optimize.linear_sum_assignment(sim_ec, maximize=True)
    cid_to_new: typing.Dict[int, int] = {}
    label_to_name: typing.Dict[int, str] = {}
    for m_idx, c_idx in zip(row_ind, col_ind):
      if float(sim_ec[m_idx, c_idx]) >= enrollment_threshold:
        cid_to_new[int(c_idx)] = int(m_idx)
        label_to_name[int(m_idx)] = enrolled_names[int(m_idx)]

    next_id = n_enrolled
    unk_count = 0
    out_labels = np.empty(n_samples, dtype=int)
    for i, c_val in enumerate(compact):
      ci = int(c_val)
      if ci not in cid_to_new:
        cid_to_new[ci] = next_id
        label_to_name[next_id] = "{}{}".format(unknown_prefix, unk_count)
        next_id += 1
        unk_count += 1
      out_labels[i] = cid_to_new[ci]

    self.labels_ = out_labels
    self.n_clusters_ = int(np.unique(out_labels).size)
    self.speaker_names_ = label_to_name
    return out_labels, label_to_name
