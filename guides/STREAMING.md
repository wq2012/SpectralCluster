# Real-Time Streaming Multi-Stage Clustering Guide

`MultiStageClusterer` implements bounded-memory, low-latency streaming speaker diarization ([Wang et al., 2022](https://arxiv.org/abs/2210.13690)) with an important `v1.0.0` upgrade—**Weighted Spherical Ward Compression (`PreClustererType.WeightedWard`)**—that closes the long-stream quality gap against unbounded offline clustering.

---

## 1. Quick Start

```python
from spectralcluster import MultiStageClusterer

# Recommended v1.0.0 preset: WeightedWard + vMF diarization + Hungarian deflicker
clusterer = MultiStageClusterer.from_preset("diarization")

# Stream one embedding at a time (each call returns corrected labels for all past steps)
for emb in stream_of_embeddings:
  labels = clusterer.streaming_predict(emb)

# Or stream a full array cleanly
labels = clusterer.streaming_predict_sequence(embeddings)
```

### Streaming with Speaker-Turn Constraints

Pass per-turn change scores from a streaming speaker-turn detector (such as [FlaxSegment](https://github.com/wq2012/FlaxSegment) or [diarizers](https://github.com/diarizers-community/diarizers)):

```python
from spectralcluster import MultiStageClusterer

clusterer = MultiStageClusterer.from_preset("diarization_constrained")
for emb, turn_score in zip(turn_embeddings, speaker_turn_scores):
  labels = clusterer.streaming_predict(emb, speaker_turn_score=turn_score)
```

---

## 2. How Multi-Stage Compression Works (and Why `WeightedWard` Matters)

In `MultiStageClusterer(L, U1, U2)`:
1. **Fallback stage (`N < L`)**: Runs fast Agglomerative clustering (`fallback_threshold`) until enough context accumulates.
2. **Main stage (`L <= N <= U1`)**: Runs the spectral clusterer directly on all cached embeddings.
3. **Pre-clustering & dynamic compression (`N > U1`)**: When the cache exceeds `U1`, a pre-clusterer compresses cached centroids down to `U1` before feeding them to `main_clusterer`. Whenever the cache reaches `U2`, the compression is permanently committed so memory and per-step compute remain strictly bounded by $O(U_2^2)$ regardless of stream length.
4. **Deflickering (`Deflicker.Hungarian`)**: Solves the optimal label permutation against `previous_output` in $O(N + K^3)$ time so speaker IDs stay stable over time.

### Root Cause of Legacy Streaming Degradation (Issue #50)

When `CompleteLinkage` (unweighted complete-linkage AHC, the legacy `v0.2.x` default) runs repeated `U2 -> U1` dynamic compressions over a 30–60 minute meeting ($N \approx 2{,}500$ windows):
- All embeddings of a dominant speaker lie within a tight cosine radius, so unweighted `CompleteLinkage` merges them repeatedly into a single **mega-centroid** (e.g., on AMI meeting `ES2004c`, the top 4 centroids absorbed weights `[832, 339, 335, 301]`).
- Meanwhile, noisy overlap/boundary windows stay isolated as weight-1 outliers, hoarding over 70% of the `U1` cache slots (`257 / 350` slots had weight 1).
- Downstream spectral clustering then sees 1 node per real speaker surrounded by hundreds of outlier nodes, causing $K$ estimation and DER to collapse (`13.49%` DER on AMI IHM even with the `v1.0` main clusterer).

### Exact Lance-Williams `WeightedWard` Fix (`v1.0.0`)

`PreClustererType.WeightedWard` (`weighted_ward_compress`) tracks exact accumulated centroid masses $w_a$ across compressions and minimizes the weighted spherical Ward merge cost:

$$\Delta_{\text{Ward}}(a, b) = \frac{w_a w_b}{w_a + w_b} \|c_a - c_b\|^2$$

Because $\frac{w_a w_b}{w_a + w_b}$ grows linearly with mass, merging two already-heavy speaker centroids is heavily penalized relative to merging light centroids. Every speaker retains proportional centroid density across arbitrary stream durations:

| Corpus | Mode (`U1=200, U2=400`) | DER (%) ↓ | $K$-MAE ↓ | Exact $K$ ↑ | Step Med (ms) | Step P95 (ms) | Flicker (%) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **AMI IHM** *(16 full meetings, ~9.1 h)* | Unbounded Offline (`preset("diarization")`) | 2.11 | 0.12 | 93.8% | — | — | — |
| | Streaming: Legacy `CompleteLinkage` | 13.49 | 1.06 | 31.2% | 15.03 | 19.93 | 1.54% |
| | **Streaming: `v1.0 WeightedWard`** | **2.63** | **0.25** | **81.2%** | 20.54 | 50.45 | **1.03%** |
| **VoxConverse** *(60 sessions)* | Unbounded Offline (`preset("diarization")`) | 1.15 | 0.33 | 73.3% | — | — | — |
| | Streaming: Legacy `CompleteLinkage` | 1.80 | 0.75 | 63.3% | 6.37 | 19.29 | 0.12% |
| | **Streaming: `v1.0 WeightedWard`** | **1.40** | **0.62** | **66.7%** | 6.77 | 20.10 | 0.14% |

With `20.5 ms` median per-step latency on a single CPU thread (for a typical `0.75 s` embedding hop, $< 3\%$ real-time factor), `WeightedWard` cuts AMI IHM streaming DER by **5.1×** (`13.49% -> 2.63%`), staying within **`0.52%` absolute DER** of unbounded offline clustering!

---

## 3. Tuning `L`, `U1`, `U2`

| Use Case | Recommended Settings | Notes |
| :--- | :--- | :--- |
| Long meetings (30–90 min, 0.75s hop) | `L=50, U1=200, U2=400` *(preset default)* | `~20 ms/step`, `2.63% DER` on AMI IHM |
| Ultra-low-latency / mobile CPU | `L=30, U1=100, U2=250` | Sub-10 ms/step, compact memory footprint |
| Exact `arXiv:2210.13690` paper reproduction | `MultiStageClusterer.from_preset("multistage2022")` | Legacy `CompleteLinkage` + `Turn-to-Diarize`, `L=50, U1=300, U2=600` |
