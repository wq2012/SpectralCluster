# Migration Guide: v0.2.x to v1.0.0

`SpectralCluster v1.0.0` is **100% backwards-compatible** with `v0.2.x`. Every existing import, enum, constructor signature, and paper configuration works unchanged—including bare zero-argument `SpectralClusterer()` and `MultiStageClusterer(...)`.

---

## 1. What Stays Unchanged

- Bare `SpectralClusterer()` keeps the exact `v0.2.x` constructor defaults.
- `configs.icassp2018_clusterer` and `configs.turntodiarize_clusterer` preserve exact paper behavior (now significantly faster via mathematically equivalent symmetric eigensolver reductions and Cholesky E2CP).
- Bare `MultiStageClusterer(main_clusterer, ...)` keeps `CompleteLinkage` and `weighted_compression=False` by default.
- All public symbols in `spectralcluster` remain exported at the top level.

---

## 2. Recommended Upgrades for New Code

### Offline Speaker Diarization (Close-Talk & Broadcast)

```python
# Before (v0.2.x — slow dense AutoTune or fixed ICASSP 2018)
from spectralcluster import configs
labels = configs.icassp2018_clusterer.predict(embeddings)

# After (v1.0.0 — sparse vMF k-NN + RegularizedRatio + ClusterQR)
from spectralcluster import SpectralClusterer
clusterer = SpectralClusterer.from_preset("diarization")
labels = clusterer.predict(embeddings)
```

For reverberant **far-field** meetings (e.g., AMI SDM), switch to local-scaling cosine affinity:

```python
from spectralcluster import AffinityType, SpectralClusterer, affinity

clusterer = SpectralClusterer.from_preset(
    "diarization",
    eigengap_reg=0.05,
    affinity_function=affinity.make_affinity_function(
        AffinityType.SelfTuning,
        n_neighbors=20,
        local_scale_k=7,
        metric="cosine",
        sparse_output=True,
    ),
)
labels = clusterer.predict(embeddings)
```

### Constrained Clustering (Soft vs. Hard)

- **Noisy constraints** (e.g., neural speaker-turn detector scores):
  ```python
  clusterer = SpectralClusterer.from_preset("diarization_constrained")
  labels = clusterer.predict(embeddings, constraint_matrix=C)
  ```
- **Trusted / exact Must-Link & Cannot-Link constraints** (100% enforcement):
  ```python
  clusterer = SpectralClusterer.from_preset("diarization_hard_constrained")
  labels = clusterer.predict(embeddings, constraint_matrix=C)
  ```
- **Existing `ConstraintOptions` with hard enforcement**:
  Add `enforce_hard_constraints=True` to any `ConstraintOptions(...)` (works with `ConstraintPropagation`, `NormalizedConstraintPropagation`, `AffinityIntegration`, and `AutoTune`).
- **Behavioral improvement when `constraint_options=None`**: Previously, calling `predict(X, constraint_matrix=C)` without configuring `constraint_options` silently ignored `C`. In `v1.0.0`, this emits a non-blocking `UserWarning` and automatically enables `HardConstrained`.

### Streaming Speaker Diarization (`MultiStageClusterer`)

```python
# Before (v0.2.x — unweighted CompleteLinkage could degrade on long streams)
from spectralcluster import Deflicker, MultiStageClusterer, SpectralClusterer
ms = MultiStageClusterer(SpectralClusterer(), L=50, U1=200, U2=400, deflicker=Deflicker.Hungarian)

# After (v1.0.0 — WeightedWard compression + vMF diarization preset)
from spectralcluster import MultiStageClusterer
ms = MultiStageClusterer.from_preset("diarization")
labels = ms.streaming_predict_sequence(embeddings)
```

### General-Purpose Auto-$K$ Clustering & `scikit-learn` Estimator API

```python
from sklearn.base import clone
from spectralcluster import SpectralClusterer

clusterer = SpectralClusterer.from_preset("general")  # No n_clusters needed!
labels = clusterer.fit_predict(X)
print(clusterer.n_clusters_, clusterer.labels_)
cloned = clone(clusterer)
```

---

## 3. Preset Reference

| Preset | Purpose | Auto-$K$ | Speed |
| :--- | :--- | :--- | :--- |
| `"diarization"` | Offline close-talk/broadcast speaker diarization (`vMF` + `RegularizedRatio` + `ClusterQR`) | Yes ($1 \dots 15$) | Fast (sparse) |
| `"diarization_constrained"` | Soft-constrained diarization for noisy turn detectors | Yes ($1 \dots 15$) | Fast (sparse) |
| `"diarization_hard_constrained"` | Hard ML/CL-enforced diarization & constrained clustering | Yes ($1 \dots 15$) | Fast (sparse) |
| `"general"` | General-purpose tabular/manifold/embedding Auto-$K$ (`SelfTuning` + `AlignmentCost` + `ClusterQR`) | Yes ($2 \dots 15$) | Fast (sparse) |
| `"icassp2018"` | Exact Wang et al. (ICASSP 2018) paper reproduction | Yes ($2 \dots 7$) | Accelerated (dense) |
| `"turntodiarize"` | Exact Xia et al. (ICASSP 2022) paper reproduction | Yes ($2 \dots 7$) | Dense AutoTune |
| `"nme2019"` | Exact Park et al. (IEEE SPL 2019) NME-SC reproduction | Yes ($2 \dots 8$) | Dense AutoTune |
