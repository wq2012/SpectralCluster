# Changelog

All notable changes to `SpectralCluster` are documented in this file.

## [1.0.0] - 2027-01-02

Major, **100% backwards-compatible** milestone upgrading `SpectralCluster` into a fast, pure-NumPy/SciPy **Auto-K**, **Soft & Hard Constrained**, and **Mass-Preserving Streaming** spectral clustering library for speaker diarization and general clustering.

### Added
- **Named Presets (`from_preset`)**:
  - `SpectralClusterer.from_preset("diarization")`: Chunked BLAS sparse von Mises-Fisher ($k$-NN) affinity + `GraphCut` Laplacian + `RegularizedRatio` Auto-$K$ + deterministic `ClusterQR`.
  - `SpectralClusterer.from_preset("diarization_constrained")`: Sparse-native soft affinity integration for noisy neural speaker-turn detectors.
  - `SpectralClusterer.from_preset("diarization_hard_constrained")`: Full-graph spectral pooling + 3-stage Cannot-Link solver guaranteeing **100% transitive Must-Link** and **100% feasible Cannot-Link** satisfaction without collapsing short-session $k$-NN graphs.
  - `SpectralClusterer.from_preset("general")`: Zelnik-Manor & Perona (2004) sparse `SelfTuning` + `AlignmentCost` Auto-$K$ + `ClusterQR` for general non-audio clustering.
  - Exact paper presets: `"icassp2018"`, `"nme2019"` (Park et al., IEEE SPL 2019), `"turntodiarize"`, and `MultiStageClusterer.from_preset("multistage2022")`.
- **New Affinity Kernels (`spectralcluster.affinity`)**: `VonMisesFisher` (chunked `float32` BLAS `sgemm` + `np.argpartition`), `SelfTuning` (Euclidean & far-field `cosine`), `Rbf`, `KNN`, `MutualKNN`, `RawCosine`, and `make_affinity_function`.
- **Deterministic Spectral Discretization (`spectralcluster.discretize`)**: `run_cluster_qr` (Damle, Minden & Ying 2019), `run_discretize` (Yu & Shi ICCV 2003), and `EigenGapType.AlignmentCost`.
- **Regularized Auto-$K$**: `EigenGapType.RegularizedRatio` with Fiedler connectivity guard ($\lambda_1 \ge 0.20$) and $O(1)$ subsampled single-speaker checks (`single_cluster_max_samples`).
- **Hard Constraint Enforcement (`ConstraintName.HardConstrained`, `enforce_hard_constraints`)**: Transitive ML closure with contradiction detection, $O(\text{nnz})$ transitive CL edge zeroing, weighted min-cost local repair + margin-ordered heap DSATUR + bounded MRV backtracking. Passing `constraint_matrix` with `constraint_options=None` now emits a non-blocking `UserWarning` and auto-enables `HardConstrained`.
- **Mass-Preserving Streaming Compression (`PreClustererType.WeightedWard`)**: Exact Lance-Williams weighted spherical Ward compression (`weighted_ward_compress`) in `MultiStageClusterer`, resolving long-stream mega-centroid collapse (Issue #50; cuts AMI IHM streaming DER 5.1× from `13.49%` to `2.63%`), plus streaming speaker-turn constraint propagation and `streaming_predict_sequence`.
- **`scikit-learn` Estimator API & Sample Weights**: Added `fit`, `get_params`, `set_params`, `clone` compatibility, sparse CSR support across affinities/Laplacians/constraints, and `sample_weight` duration weighting.
- **Documentation & Citation**: Added `CITATION.cff`, `MANIFEST.in`, 5 dedicated guides under `guides/`, updated `pdoc` HTML reference in `docs/`, and expanded test suite to **143 tests (96% coverage)**.

### Performance & Fixes
- Exact symmetric similarity reduction for `ICASSP 2018` (`RowWiseNormalize` after `Diffuse`): **11.3× faster** at $N=2{,}000$ (residual $< 10^{-12}$).
- Connected-component sparse Lanczos (`eigsh`) with deterministic `v0` so degenerate component eigenvalues ($\mu=1.0$) are never dropped.
- Direct normalized similarity fast path (`which="LA"`), symmetric `RandomWalk` reduction, pre-sorted `AutoTune` row cache, and Cholesky E2CP solver.
- **Community PRs merged**: Fixed singleton cluster centroid update at index 0 (#52, @yqia03), 31× faster single-pass overlap counting for Hungarian deflickering (#54, @DushsK), and 3× lower peak memory in dense `compute_laplacian` (#57, @DushsK).
- Hardened edge cases (`N=0, 1, 2`, identical embeddings, `AutoTune` / `AffinityGmmBic` guards, parameter validation).

---

## [0.2.24] - 2026-10-28
- Changed default `IntegrationType` from `Max` to `Smooth`.
- Added Cannot-Link support in `IntegrationType.Max`, `IntegrationType.Smooth`, and `NormalizedConstraintPropagation`.

## [0.2.23] - 2026-10-28
- Modernized packaging with `pyproject.toml`, `py.typed`, `__all__`, and updated CI workflow.
- Added `fit_predict`, `predict_with_affinity`, and configurable `random_state` to `SpectralClusterer`.
- Switched symmetric matrices to `np.linalg.eigh`; vectorized diagonal scaling in `laplacian` and `constraint`.
- Improved `MultiStageClusterer` deflickering, cache shape, option isolation, and added `reset()`.
- Fixed bugs in `AutoTune` state mutation, `CustomKMeans`, and `FallbackClusterer`.

## [0.2.22] - 2024-09-25
- Added `INSTALL_REQUIRES` from `requirements.txt` in `setup.py`.

## [0.2.21] - 2023-08-24
- Fixed typo in `AutoTuneProxy` condition check (Issue #51).

## [0.2.20] - 2023-08-01
- Added `Deflicker` (`NoDeflicker`, `OrderBased`, `Hungarian`) to `MultiStageClusterer` (#48).
- Migrated API documentation generation to `pdoc`.

## [0.2.19] - 2023-07-08
- Added streaming `MultiStageClusterer` with dynamic compression (`L`, `U1`, `U2`) from [arXiv:2210.13690](https://arxiv.org/abs/2210.13690).

## [0.2.17 - 0.2.18] - 2023-05-18 to 2023-05-23
- Added Python type annotations, `pytype` CI checks, and `dataclass` configuration options.

## [0.2.13 - 0.2.16] - 2022-07-04 to 2022-10-11
- Added `max_spectral_size` hierarchical pre-clustering speedup (Issue #43).
- Added `AutoTuneProxy` supporting both Park et al. (2019) and Turn-to-Diarize (2022) proxies.
- Exported `ConstraintMatrix` at package top level; allowed setting `constraint_options` without passing constraints (Issue #46).

## [0.2.5 - 0.2.12] - 2022-05-31 to 2022-06-15
- Added `FallbackClusterer`, `NaiveClusterer`, configurable AHC threshold (Issue #40), and single-vs-multi cluster detection (`AffinityStd`, `AffinityGmmBic`, `FallbackClusterer`; Issues #38–#39).

## [0.2.3 - 0.2.4] - 2021-09-21 to 2021-09-26
- Added custom `affinity_function` (Issue #29) and `post_eigen_cluster_function` (Issue #30) hooks.

## [0.2.0 - 0.2.2] - 2021-07-22 to 2021-08-19
- Major API update introducing `LaplacianType`, `AutoTune`, `ConstraintOptions` (`AffinityIntegration`, `ConstraintPropagation`), `EigenGapType`, `ThresholdType`, `CustomKMeans` with custom distances, and Turn-to-Diarize ([arXiv:2109.11641](https://arxiv.org/abs/2109.11641)) configuration.

## [0.1.0] - 2020-06-29
- Initial PyPI release implementing refined-affinity spectral clustering from *Speaker Diarization with LSTM* (ICASSP 2018).
