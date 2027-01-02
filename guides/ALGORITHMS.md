# Algorithms & Mathematical Reference

`SpectralCluster` implements a modular spectral clustering pipeline spanning classic speaker diarization methods and modern general-purpose Auto-$K$ spectral clustering:

$$\text{Embeddings } X \;\longrightarrow\; \text{Affinity } W \;\longrightarrow\; \text{Constraints } C \;\longrightarrow\; \text{Refinement} \;\longrightarrow\; \text{Laplacian } L \;\longrightarrow\; \text{Auto-}K \;\longrightarrow\; \text{Discretization}$$

Every stage is independently configurable while remaining 100% backwards-compatible with bare `SpectralClusterer()`.

---

## 1. Affinity Kernels (`spectralcluster.affinity`)

| `AffinityType` | Function | Definition | Best For |
| :--- | :--- | :--- | :--- |
| `VonMisesFisher` | `compute_vmf_affinity` | Sparse cosine $k$-NN with $w_{ij} = \exp\!\left(-\frac{1 - \cos(x_i, x_j)}{\tau}\right)$ and adaptive $k = \min(\operatorname{clip}(\operatorname{round}(1.5\sqrt{N}), 6, k_{\max}), \max(3, \lfloor N/4 \rfloor))$ | Close-talk & broadcast speaker diarization, L2-normalized neural embeddings |
| `SelfTuning` | `compute_self_tuning_affinity` | Zelnik-Manor & Perona (NeurIPS 2004): $w_{ij} = \exp\!\left(-\frac{d(x_i, x_j)^2}{\sigma_i \sigma_j}\right)$, $\sigma_i = d(x_i, x_i^{(k_{\text{loc}})})$ | General multi-scale manifolds (Euclidean) & reverberant far-field diarization (`metric="cosine"`) |
| `Cosine` | `compute_cosine_affinity` | Dense shifted cosine $\frac{1}{2}(\cos(x_i, x_j) + 1) \in [0, 1]$ | ICASSP 2018 & Turn-to-Diarize reproduction |
| `RawCosine` | `compute_raw_cosine_affinity` | Raw $\cos(x_i, x_j)$ (optional clipping to $[0, 1]$) | Park et al. (2019) NME-SC |
| `Rbf` | `compute_rbf_affinity` | Gaussian RBF $\exp(-\gamma \|x_i - x_j\|^2)$ with median heuristic when $\gamma=\text{None}$ | Low-dimensional Euclidean blobs |
| `KNN` / `MutualKNN` | `compute_knn_affinity` | Symmetric average $\frac{1}{2}(W + W^\top)$ or geometric mutual $\sqrt{W \odot W^\top}$ $k$-NN graph | Custom sparse graphs |

`compute_vmf_affinity` uses chunked BLAS matrix multiplication + `np.argpartition` (`float32` for $N > 512$, weights in `float64`), keeping peak memory $O(\text{chunk} \cdot N)$ and running $5\text{--}6\times$ faster than `sklearn.neighbors.NearestNeighbors`.

**Pluggable ANN backends (`neighbors_fn`, `v1.1.0`)**: `compute_vmf_affinity`, `compute_self_tuning_affinity`, and `compute_knn_affinity` all accept an optional `neighbors_fn(embeddings, k) -> (distances, indices)` callable (matching `sklearn.neighbors.NearestNeighbors.kneighbors` / `faiss.Index.search`), allowing drop-in `faiss`, `hnswlib`, or `pynndescent` acceleration with zero hard dependencies.

---

## 2. Affinity Refinement & AutoTune (`spectralcluster.refinement`, `spectralcluster.autotune`)

Paper-exact refinement sequences are preserved:

- **ICASSP 2018** (`ICASSP2018_REFINEMENT_SEQUENCE`): `CropDiagonal -> GaussianBlur -> RowWiseThreshold(RowMax) -> Symmetrize(Max) -> Diffuse -> RowWiseNormalize`.
- **Turn-to-Diarize 2022** (`TURNTODIARIZE_REFINEMENT_SEQUENCE`) & **NME-SC 2019** (`NME2019_REFINEMENT_SEQUENCE`): `RowWiseThreshold(Percentile, binarize=True, preserve_diagonal=True) -> Symmetrize(Average)`.

**Symmetrization modes (`SymmetrizeType`)**: `Max`, `Average`, `Min` ($\min(A, A^\top)$), and `Product` ($\sqrt{\max(A \odot A^\top, 0)}$).

**AutoTune (`AutoTune`)**: Searches `p_percentile` to minimize $(1 - p)^{\alpha} / g(p)$ where $g(p)$ is the normalized maximum eigengap ($\alpha = 1$ for `PercentileOverNME`, Park et al. 2019; $\alpha = 1/2$ for `PercentileSqrtOverNME`, Xia et al. 2022). Supports adaptive size-aware bounds (`min_neighbors`, `max_neighbor_fraction`) and caches pre-threshold refinement + pre-sorted rows for $O(N)$ per-grid thresholding.

---

## 3. Graph Laplacians & Exact Eigensolver Acceleration (`spectralcluster.laplacian`, `spectralcluster.utils`)

| `LaplacianType` | Matrix | Fast Exact Solver Path (`v1.0.0`) |
| :--- | :--- | :--- |
| `Affinity` / `None` | $W$ | When ending with `RowWiseNormalize` on symmetric $Y$ (e.g. `ICASSP 2018` after `Diffuse`), solves symmetric similar matrix $R^{-1/2} Y R^{-1/2}$ via `eigh`/`eigsh` and recovers $u = R^{-1/2} v$ ($6\text{--}37\times$ faster than dense `np.linalg.eig`, residual $< 10^{-12}$). |
| `GraphCut` | $L_{\text{sym}} = I - D^{-1/2} W D^{-1/2}$ | Solves normalized similarity $S = D^{-1/2} W D^{-1/2}$ directly with `which="LA"` ($\lambda = 1 - \mu$), avoiding shifted Lanczos iterations. |
| `RandomWalk` | $L_{\text{rw}} = D^{-1}(D - W)$ | Symmetric reduction via $L_{\text{sym}} (D^{1/2} u) = \lambda (D^{1/2} u)$, rescaling $u = D^{-1/2} v$. |
| `Unnormalized` | $L = D - W$ | Truncated LAPACK `scipy.linalg.eigh(..., driver="evr")` (avoiding slow high-shift Lanczos). |

**Disconnected-graph guarantee**: Sparse symmetric matrices are first partitioned via `scipy.sparse.csgraph.connected_components` and solved per connected component with deterministic pseudo-random Lanczos initialization `v0`, ensuring degenerate component eigenvalues ($\mu = 1.0$ / $\lambda = 0.0$) are never dropped by single-vector ARPACK.

---

## 4. Automatic Cluster Count ($K$) Estimation (`EigenGapType`)

- **`RegularizedRatio`** *(default in `diarization` presets)*:
  $$\Delta_{\text{reg}}(i) = \frac{\lambda_{i+1} - \lambda_i}{\max(\lambda_i, 0) + \delta}, \quad \delta = 0.02$$
  Interpolates smoothly between `NormalizedDiff` near $\lambda_i \approx 0$ (eliminating blowup on disconnected/sparse graphs) and `Ratio` for larger eigenvalues (ignoring high-frequency continuous-spectrum noise). Supports $K=1$ via the Fiedler eigenvalue when $\lambda_1 \ge 0.20$.
- **`AlignmentCost`** *(default in `general` preset)*: Zelnik-Manor & Perona (NeurIPS 2004) eigenvector rotation alignment cost evaluated via pivoted QR with zero-support component protection; picks the largest $K$ within `alignment_cost_tol` of the empirical minimum cost.
- **`NormalizedDiff`**: $(\lambda_{i+1} - \lambda_i) / \lambda_{\max}$ (exact $\lambda_{\max}$ computed even under truncated solvers).
- **`Ratio`**: Classic $\lambda_{i+1} / (\lambda_i + \epsilon)$ (ICASSP 2018 / Turn-to-Diarize).

---

## 5. Spectral Discretization (`spectralcluster.discretize`, `spectralcluster.custom_distance_kmeans`)

- **`run_cluster_qr`** *(Damle, Minden & Ying, 2019 — default in `diarization` and `general` presets)*: Deterministic column-pivoted QR on row-normalized spectral embeddings $U^\top$; zero random restarts, no local minima, and $O(N K^2)$ runtime.
- **`run_discretize`** *(Yu & Shi, ICCV 2003)*: Alternating orthogonal Procrustes rotation + discrete projection.
- **`run_kmeans`** (`CustomKMeans`): Supports any `scipy.spatial.distance` metric (`"cosine"`, `"euclidean"`, `"mahalanobis"`, etc.) or custom callable.

---

## 6. Soft & Hard Constrained Spectral Clustering (`spectralcluster.constraint`)

- **Soft constraints** (`enforce_hard_constraints=False`, recommended for noisy detectors such as neural speaker-turn models):
  - `AffinityIntegration` (`Smooth`, `Max`, `Average`) with native sparse-graph support (scaling positive ML boosts to the sparse graph's median edge weight so temporal links do not overwhelm acoustic edges).
  - `ConstraintPropagation` & `NormalizedConstraintPropagation` (Lu & Ip ECCV 2010 / Lu & Peng IJCV 2013 E2CP), accelerated via Cholesky (`cho_factor`/`cho_solve`) with LU fallback.
- **Hard constraints** (`ConstraintName.HardConstrained` or `enforce_hard_constraints=True`, recommended for trusted human-in-the-loop, multi-channel overlap, or exact pairwise constraints):
  1. **Transitive Closure & Full-Graph Spectral Estimation**: Extracts Must-Link connected components and transitive Cannot-Link pairs (immediately raising `ValueError` on contradictions), applies sparse-native soft Must-Link reinforcement (`0.3 * median(W)`) and hard Cannot-Link edge zeroing on the full $N \times N$ graph—preserving intact $k$-NN geometry and Auto-$K$ eigengaps even when many samples merge into few super-nodes.
  2. **Spectral-Space Must-Link Pooling & 3-Stage Cannot-Link Assignment**: Disables single-cluster early exit when hard CLs exist, pools full-graph row-normalized spectral embeddings and weighted-majority initial labels onto Must-Link super-nodes (mathematically guaranteeing 100% ML and transitive-ML satisfaction), and runs (a) weighted minimum-cost local repair of violated CL edges (preventing domino cascades), (b) margin-ordered heap DSATUR coloring, and (c) bounded MRV backtracking. Automatically increases $K$ up to `max_clusters` if required by the CL chromatic number, or raises `ValueError` if mathematically infeasible.

---

## 7. Streaming Multi-Stage Clustering (`spectralcluster.multi_stage_clusterer`)

Implements Wang et al. (2022) bounded-memory streaming clustering with two pre-clustering compressors (`PreClustererType`):

- **`CompleteLinkage`** *(legacy default & `multistage2022` preset)*: Unweighted complete-linkage AHC.
- **`WeightedWard`** *(default in `MultiStageClusterer.from_preset("diarization")`)*: Exact Lance-Williams weighted spherical Ward compression minimizing
  $$\Delta_{\text{Ward}}(a, b) = \frac{w_a w_b}{w_a + w_b} \|c_a - c_b\|^2$$
  with `float32` BLAS similarity, union-find tracking, and vectorized stale-row minimum updates (`v1.1.0`). Penalizing heavy-centroid merges prevents major speakers from collapsing into single mega-centroids while weight-1 overlap outliers hoard cache slots, eliminating long-stream quality degradation.
- **Strided Re-Clustering (`recluster_every`, `flush()`, `v1.1.0`)**: When `recluster_every > 1`, intermediate steps between full spectral passes assign the incoming frame in $O(K)$ time via cached weighted L2-normalized cluster centroids while still updating the buffer and committing `U2` dynamic compression on the exact same schedule. Calling `flush()` (done automatically at the end of `streaming_predict_sequence`) runs a final full spectral pass, producing identical final labels to `recluster_every=1` with dramatically lower median latency and label flicker.

---

## 8. Pure-NumPy Variational Bayes HMM Refinement (`spectralcluster.vbx`, `v1.1.0`)

Inspired by Landini et al. (2022) VBx, `vbx_refine` / `vbx_refine_with_proba` implements an encoder-agnostic, PLDA-free isotropic Variational Bayes HMM directly on L2-normalized speaker embeddings:

1. **Intrinsic Dimensionality Calibration**: Estimates effective spherical dimensionality via the global covariance participation ratio $d_{\text{eff}} = \operatorname{clip}(\operatorname{tr}(C)^2 / \operatorname{tr}(C^2), 6, 48)$ (independent of initial cluster fragmentation) and prior between-to-within variance ratio $\phi = \text{snr}$.
2. **Exact $O(N K)$ Scaled Forward-Backward**: Uses a sticky-diagonal HMM transition kernel $P(s_t = j \mid s_{t-1} = i) = p_{\text{loop}} \mathbb{I}(i = j) + (1 - p_{\text{loop}}) \pi_j$ computed in exact scaled linear space (zero `logsumexp` overhead), smoothing isolated reverberant/far-field frame errors. Set `p_loop=0.0` for order-invariant Variational Bayes GMM refinement.
3. **Automatic Bayesian Speaker Pruning**: Starting from an over-clustered spectral partition (`init_overcluster=8` in `"diarization_farfield"`), inactive speakers whose posterior mass drops below `min_speaker_weight` are pruned automatically (respecting `min_clusters`), simultaneously closing the far-field Auto-$K$ gap and emitting calibrated posterior responsibilities `gamma`.

---

## 9. Soft Probabilities, Overlap Top-$k$, and Enrolled Anchor Clustering (`v1.1.0`)

- **`predict_proba(X, temperature=0.12)`**: Returns exact VBx HMM posterior responsibilities `gamma` when `vbx_options` is set; otherwise computes temperature-calibrated cosine softmax posteriors against the weighted L2-normalized cluster centroids.
- **`predict_top_k(X, top_k=2, min_prob=0.0)`**: Returns top-$k$ speaker indices and probabilities per frame, masking secondary assignments below `min_prob` with `-1` to flag multi-speaker overlap windows without training a dedicated overlap detector.
- **`predict_with_enrollment(X, enrollment_embeddings, enrollment_threshold=0.50)`**: Clusters `X` cleanly with Auto-$K$ (preventing absent enrolled speakers from distorting $k$-NN graph neighborhoods), then solves optimal threshold-gated Hungarian assignment between enrolled prototypes (supporting single 1D or averaged 2D multi-utterance voiceprints) and discovered cluster centroids. Present enrolled speakers receive deterministic IDs `0..M-1`, absent enrolled speakers receive zero audio assignments, and unenrolled speakers are automatically discovered as `unknown_0, unknown_1, ...`.

---

## 10. Large-Scale Sparse Landmark Spectral Clustering (`spectralcluster.nystrom`, `v1.1.0`)

For multi-hour recordings or large corpora ($N \ge 2{,}500$), `NystromOptions` / `landmark_spectral_embedding` implements Landmark-Based Sparse Representation Spectral Clustering (Cai & Chen, IEEE TCYB 2015):

1. **Landmark Selection & Pruning**: Draws a uniform subsample, runs `kmeans_iters=3` fast spherical (or Euclidean) refinement steps, and prunes low-count noise/overlap landmarks.
2. **Sparse Bipartite Representation**: Connects each of the $N$ samples to its $r$ nearest landmarks (`n_anchor_neighbors=12`) via chunked `float32` BLAS in $O(N m)$ time and $O(N r)$ memory, forming row-normalized sparse $Z \in \mathbb{R}^{N \times m}$ ($Z \mathbf{1}_m = \mathbf{1}_N$).
3. **Exact Implicit Normalized Laplacian**: Letting $D_L = \operatorname{diag}(Z^\top \mathbf{1}_N)$ and $\hat{Z} = Z D_L^{-1/2}$, the implicit $N \times N$ similarity $S = \hat{Z}\hat{Z}^\top$ is strictly PSD with unit row sums ($S\mathbf{1}_N = \mathbf{1}_N$). Eigendecomposing only the tiny $m \times m$ Gram matrix $G = \hat{Z}^\top \hat{Z}$ yields exact normalized Laplacian eigenvalues $\lambda_k = 1 - \sigma_k^2 \in [0, 1]$ and eigenvectors $U_k = \hat{Z} V_k \Sigma_k^{-1}$ without ever materializing an $N \times N$ matrix.
