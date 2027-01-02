"""Example configurations and named presets."""

import copy
import functools
from spectralcluster import affinity
from spectralcluster import autotune
from spectralcluster import constraint
from spectralcluster import discretize
from spectralcluster import fallback_clusterer
from spectralcluster import laplacian
from spectralcluster import multi_stage_clusterer
from spectralcluster import nystrom
from spectralcluster import refinement
from spectralcluster import spectral_clusterer
from spectralcluster import utils
from spectralcluster import vbx

AutoTune = autotune.AutoTune
AutoTuneProxy = autotune.AutoTuneProxy
ConstraintName = constraint.ConstraintName
ConstraintOptions = constraint.ConstraintOptions
Deflicker = multi_stage_clusterer.Deflicker
PreClustererType = multi_stage_clusterer.PreClustererType
EigenGapType = utils.EigenGapType
FallbackClustererType = fallback_clusterer.FallbackClustererType
FallbackOptions = fallback_clusterer.FallbackOptions
MultiStageClusterer = multi_stage_clusterer.MultiStageClusterer
RefinementName = refinement.RefinementName
RefinementOptions = refinement.RefinementOptions
SingleClusterCondition = fallback_clusterer.SingleClusterCondition
ThresholdType = refinement.ThresholdType
SymmetrizeType = refinement.SymmetrizeType
LaplacianType = laplacian.LaplacianType
SpectralClusterer = spectral_clusterer.SpectralClusterer
NystromOptions = nystrom.NystromOptions
VbxOptions = vbx.VbxOptions

# Configurations that are closest to the ICASSP2018 paper
# "Speaker Diarization with LSTM".
ICASSP2018_REFINEMENT_SEQUENCE = [
    RefinementName.CropDiagonal,
    RefinementName.GaussianBlur,
    RefinementName.RowWiseThreshold,
    RefinementName.Symmetrize,
    RefinementName.Diffuse,
    RefinementName.RowWiseNormalize,
]

icassp2018_refinement_options = RefinementOptions(
    gaussian_blur_sigma=1,
    p_percentile=0.95,
    thresholding_soft_multiplier=0.01,
    thresholding_type=ThresholdType.RowMax,
    refinement_sequence=ICASSP2018_REFINEMENT_SEQUENCE)

icassp2018_clusterer = SpectralClusterer(
    min_clusters=2,
    max_clusters=7,
    autotune=None,
    laplacian_type=None,
    refinement_options=icassp2018_refinement_options,
    custom_dist="cosine")

# Configurations of Turn-to-Diarize system using the
# Turn + Constraint Propagation + AutoTune method described in the paper
# "Turn-to-Diarize: Online Speaker Diarization Constrained by
# Transformer Transducer Speaker Turn Detection".
TURNTODIARIZE_REFINEMENT_SEQUENCE = [
    RefinementName.RowWiseThreshold, RefinementName.Symmetrize
]

turntodiarize_refinement_options = RefinementOptions(
    thresholding_soft_multiplier=0.01,
    thresholding_type=ThresholdType.Percentile,
    thresholding_with_binarization=True,
    thresholding_preserve_diagonal=True,
    symmetrize_type=SymmetrizeType.Average,
    refinement_sequence=TURNTODIARIZE_REFINEMENT_SEQUENCE)

turntodiarize_constraint_options = ConstraintOptions(
    constraint_name=ConstraintName.ConstraintPropagation,
    apply_before_refinement=True,
    constraint_propagation_alpha=0.4)

turntodiarize_auto_tune = AutoTune(
    p_percentile_min=0.40,
    p_percentile_max=0.95,
    init_search_step=0.05,
    search_level=1)

turntodiarize_clusterer = SpectralClusterer(
    min_clusters=2,
    max_clusters=7,
    refinement_options=turntodiarize_refinement_options,
    constraint_options=turntodiarize_constraint_options,
    autotune=turntodiarize_auto_tune,
    laplacian_type=LaplacianType.GraphCut,
    row_wise_renorm=True,
    custom_dist="cosine")

# Exact Park et al. (IEEE SPL 2019) NME-SC configuration:
# "Auto-Tuning Spectral Clustering for Speaker Diarization Using
# Normalized Maximum Eigengap" (arXiv:2003.02405).
NME2019_REFINEMENT_SEQUENCE = [
    RefinementName.RowWiseThreshold, RefinementName.Symmetrize
]

nme2019_refinement_options = RefinementOptions(
    thresholding_soft_multiplier=0.0,
    thresholding_type=ThresholdType.Percentile,
    thresholding_with_binarization=True,
    thresholding_preserve_diagonal=True,
    symmetrize_type=SymmetrizeType.Average,
    refinement_sequence=NME2019_REFINEMENT_SEQUENCE)

nme2019_auto_tune = AutoTune(
    p_percentile_min=0.75,
    p_percentile_max=0.99,
    init_search_step=0.02,
    search_level=1,
    proxy=AutoTuneProxy.PercentileOverNME,
    min_neighbors=2,
    max_neighbor_fraction=0.25)

nme2019_clusterer = SpectralClusterer(
    min_clusters=2,
    max_clusters=8,
    refinement_options=nme2019_refinement_options,
    autotune=nme2019_auto_tune,
    laplacian_type=LaplacianType.Unnormalized,
    eigengap_type=EigenGapType.NormalizedDiff,
    row_wise_renorm=False,
    custom_dist="euclidean")

# Modern default speaker diarization configuration:
# Sparse von Mises-Fisher (exponential cosine) k-NN affinity + GraphCut
# normalized Laplacian + regularized eigengap ratio + pivoted-QR discretization
# + O(1) subsampled single-speaker detection.
diarization_affinity_function = functools.partial(
    affinity.compute_vmf_affinity,
    temperature=0.09,
    n_neighbors=20,
    adaptive_neighbors=True,
    sparse_output=True)

diarization_refinement_options = RefinementOptions(
    thresholding_soft_multiplier=0.01,
    thresholding_type=ThresholdType.Percentile,
    thresholding_with_binarization=True,
    thresholding_preserve_diagonal=True,
    symmetrize_type=SymmetrizeType.Average,
    refinement_sequence=TURNTODIARIZE_REFINEMENT_SEQUENCE)

diarization_auto_tune = AutoTune(
    p_percentile_min=0.40,
    p_percentile_max=0.98,
    init_search_step=0.04,
    search_level=1,
    proxy=AutoTuneProxy.PercentileSqrtOverNME,
    min_neighbors=8)

diarization_fallback_options = FallbackOptions(
    spectral_min_embeddings=8,
    single_cluster_condition=SingleClusterCondition.FallbackClusterer,
    fallback_clusterer_type=FallbackClustererType.Agglomerative,
    agglomerative_threshold=0.50,
    single_cluster_max_samples=200)

diarization_clusterer = SpectralClusterer(
    min_clusters=1,
    max_clusters=15,
    fallback_options=diarization_fallback_options,
    laplacian_type=LaplacianType.GraphCut,
    eigengap_type=EigenGapType.RegularizedRatio,
    eigengap_reg=0.02,
    row_wise_renorm=True,
    affinity_function=diarization_affinity_function,
    post_eigen_cluster_function=discretize.run_cluster_qr,
    custom_dist="cosine")

# Far-field / reverberant speaker diarization configuration (e.g. AMI SDM):
# Local-scaling sparse cosine SelfTuning affinity + GraphCut + ClusterQR +
# pure-NumPy Variational Bayes HMM (VBx) temporal refinement.
farfield_affinity_function = functools.partial(
    affinity.compute_self_tuning_affinity,
    n_neighbors=20,
    local_scale_k=7,
    metric="cosine",
    sparse_output=True)

farfield_vbx_options = VbxOptions(
    fa=0.35,
    fb=12.0,
    p_loop=0.90,
    snr=1.5,
    init_overcluster=8)

farfield_clusterer = SpectralClusterer(
    min_clusters=1,
    max_clusters=15,
    fallback_options=diarization_fallback_options,
    laplacian_type=LaplacianType.GraphCut,
    eigengap_type=EigenGapType.RegularizedRatio,
    eigengap_reg=0.05,
    row_wise_renorm=True,
    affinity_function=farfield_affinity_function,
    post_eigen_cluster_function=discretize.run_cluster_qr,
    custom_dist="cosine",
    vbx_options=farfield_vbx_options)

# General-purpose Auto-K embedding / manifold clustering configuration:
# Zelnik-Manor & Perona (2004) sparse self-tuning local scaling + GraphCut +
# alignment-cost Auto-K + Damle-Minden-Ying (2019) pivoted-QR discretization.
general_affinity_function = functools.partial(
    affinity.compute_self_tuning_affinity,
    n_neighbors=15,
    local_scale_k=7,
    metric="euclidean",
    sparse_output=True)

general_clusterer = SpectralClusterer(
    min_clusters=2,
    max_clusters=15,
    laplacian_type=LaplacianType.GraphCut,
    eigengap_type=EigenGapType.AlignmentCost,
    row_wise_renorm=True,
    affinity_function=general_affinity_function,
    post_eigen_cluster_function=discretize.run_cluster_qr,
    alignment_cost_tol=0.05)


def make_clusterer(preset: str = "diarization", **overrides) -> (
    SpectralClusterer):
  """Create a fresh ``SpectralClusterer`` from a named preset."""
  key = preset.lower().strip()
  if key == "diarization":
    kwargs = dict(
        min_clusters=1,
        max_clusters=15,
        fallback_options=copy.copy(diarization_fallback_options),
        laplacian_type=LaplacianType.GraphCut,
        eigengap_type=EigenGapType.RegularizedRatio,
        eigengap_reg=0.02,
        row_wise_renorm=True,
        affinity_function=diarization_affinity_function,
        post_eigen_cluster_function=discretize.run_cluster_qr,
        custom_dist="cosine")
  elif key == "diarization_constrained":
    kwargs = dict(
        min_clusters=1,
        max_clusters=15,
        constraint_options=ConstraintOptions(
            constraint_name=ConstraintName.AffinityIntegration,
            apply_before_refinement=True,
            integration_type=constraint.IntegrationType.Smooth,
            enforce_hard_constraints=False),
        fallback_options=copy.copy(diarization_fallback_options),
        laplacian_type=LaplacianType.GraphCut,
        eigengap_type=EigenGapType.RegularizedRatio,
        eigengap_reg=0.02,
        row_wise_renorm=True,
        affinity_function=diarization_affinity_function,
        post_eigen_cluster_function=discretize.run_cluster_qr,
        custom_dist="cosine")
  elif key == "diarization_hard_constrained":
    kwargs = dict(
        min_clusters=1,
        max_clusters=15,
        constraint_options=ConstraintOptions(
            constraint_name=ConstraintName.HardConstrained,
            apply_before_refinement=True,
            enforce_hard_constraints=True),
        fallback_options=copy.copy(diarization_fallback_options),
        laplacian_type=LaplacianType.GraphCut,
        eigengap_type=EigenGapType.RegularizedRatio,
        eigengap_reg=0.02,
        row_wise_renorm=True,
        affinity_function=diarization_affinity_function,
        post_eigen_cluster_function=discretize.run_cluster_qr,
        custom_dist="cosine")
  elif key == "diarization_farfield":
    kwargs = dict(
        min_clusters=1,
        max_clusters=15,
        fallback_options=copy.copy(diarization_fallback_options),
        laplacian_type=LaplacianType.GraphCut,
        eigengap_type=EigenGapType.RegularizedRatio,
        eigengap_reg=0.05,
        row_wise_renorm=True,
        affinity_function=farfield_affinity_function,
        post_eigen_cluster_function=discretize.run_cluster_qr,
        custom_dist="cosine",
        vbx_options=copy.copy(farfield_vbx_options))
  elif key == "diarization_large":
    kwargs = dict(
        min_clusters=1,
        max_clusters=15,
        fallback_options=copy.copy(diarization_fallback_options),
        laplacian_type=LaplacianType.GraphCut,
        eigengap_type=EigenGapType.RegularizedRatio,
        eigengap_reg=0.02,
        row_wise_renorm=True,
        affinity_function=diarization_affinity_function,
        post_eigen_cluster_function=discretize.run_cluster_qr,
        custom_dist="cosine",
        nystrom_options=NystromOptions(
            n_landmarks=250,
            n_anchor_neighbors=12,
            temperature=0.10,
            min_samples=2500,
            metric="cosine"))
  elif key == "general":
    kwargs = dict(
        min_clusters=2,
        max_clusters=15,
        laplacian_type=LaplacianType.GraphCut,
        eigengap_type=EigenGapType.AlignmentCost,
        row_wise_renorm=True,
        affinity_function=general_affinity_function,
        post_eigen_cluster_function=discretize.run_cluster_qr,
        alignment_cost_tol=0.05)
  elif key == "icassp2018":
    kwargs = dict(
        min_clusters=2,
        max_clusters=7,
        autotune=None,
        laplacian_type=None,
        refinement_options=copy.copy(icassp2018_refinement_options),
        custom_dist="cosine")
  elif key == "turntodiarize":
    kwargs = dict(
        min_clusters=2,
        max_clusters=7,
        refinement_options=copy.copy(turntodiarize_refinement_options),
        constraint_options=copy.copy(turntodiarize_constraint_options),
        autotune=copy.copy(turntodiarize_auto_tune),
        laplacian_type=LaplacianType.GraphCut,
        row_wise_renorm=True,
        custom_dist="cosine")
  elif key == "nme2019":
    kwargs = dict(
        min_clusters=2,
        max_clusters=8,
        refinement_options=copy.copy(nme2019_refinement_options),
        autotune=copy.copy(nme2019_auto_tune),
        laplacian_type=LaplacianType.Unnormalized,
        eigengap_type=EigenGapType.NormalizedDiff,
        row_wise_renorm=False,
        custom_dist="euclidean")
  else:
    raise ValueError(
        "Unknown preset '{}'. Choose from: 'diarization', "
        "'diarization_farfield', 'diarization_large', "
        "'diarization_constrained', 'diarization_hard_constrained', "
        "'general', 'icassp2018', 'turntodiarize', 'nme2019'.".format(preset))
  kwargs.update(overrides)
  return SpectralClusterer(**kwargs)


def make_multistage_clusterer(
    preset: str = "diarization", **overrides) -> MultiStageClusterer:
  """Create a fresh ``MultiStageClusterer`` from a named preset."""
  key = preset.lower().strip()
  if key == "diarization":
    main = make_clusterer("diarization")
    kwargs = dict(
        main_clusterer=main,
        fallback_threshold=0.5,
        L=50,
        U1=200,
        U2=400,
        deflicker=Deflicker.Hungarian,
        weighted_compression=True,
        pre_clusterer_type=PreClustererType.WeightedWard)
  elif key == "diarization_constrained":
    main = make_clusterer("diarization_constrained")
    kwargs = dict(
        main_clusterer=main,
        fallback_threshold=0.5,
        L=50,
        U1=200,
        U2=400,
        deflicker=Deflicker.Hungarian,
        weighted_compression=True,
        pre_clusterer_type=PreClustererType.WeightedWard,
        constraint_threshold=1.0,
        turn_only_single_speaker=True)
  elif key == "multistage2022":
    main = make_clusterer("turntodiarize", min_clusters=1)
    kwargs = dict(
        main_clusterer=main,
        fallback_threshold=0.5,
        L=50,
        U1=300,
        U2=600,
        deflicker=Deflicker.Hungarian)
  else:
    raise ValueError(
        "Unknown MultiStageClusterer preset '{}'. Choose from: "
        "'diarization', 'diarization_constrained', 'multistage2022'.".format(
            preset))
  kwargs.update(overrides)
  return MultiStageClusterer(**kwargs)
