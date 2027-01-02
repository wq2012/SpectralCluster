"""__init__ file."""

from . import affinity
from . import autotune
from . import configs
from . import constraint
from . import custom_distance_kmeans
from . import discretize
from . import fallback_clusterer
from . import laplacian
from . import multi_stage_clusterer
from . import naive_clusterer
from . import nystrom
from . import refinement
from . import spectral_clusterer
from . import utils
from . import vbx

__version__ = "1.0.0"

AffinityType = affinity.AffinityType

AutoTune = autotune.AutoTune
AutoTuneProxy = autotune.AutoTuneProxy

ConstraintOptions = constraint.ConstraintOptions
ConstraintName = constraint.ConstraintName
ConstraintMatrix = constraint.ConstraintMatrix
IntegrationType = constraint.IntegrationType

CustomKMeans = custom_distance_kmeans.CustomKMeans

run_cluster_qr = discretize.run_cluster_qr
run_discretize = discretize.run_discretize

FallbackClusterer = fallback_clusterer.FallbackClusterer
FallbackOptions = fallback_clusterer.FallbackOptions
SingleClusterCondition = fallback_clusterer.SingleClusterCondition
FallbackClustererType = fallback_clusterer.FallbackClustererType

LaplacianType = laplacian.LaplacianType

Deflicker = multi_stage_clusterer.Deflicker
MultiStageClusterer = multi_stage_clusterer.MultiStageClusterer
PreClustererType = multi_stage_clusterer.PreClustererType
weighted_ward_compress = multi_stage_clusterer.weighted_ward_compress

NaiveClusterer = naive_clusterer.NaiveClusterer

NystromOptions = nystrom.NystromOptions
landmark_spectral_embedding = nystrom.landmark_spectral_embedding

RefinementName = refinement.RefinementName
RefinementOptions = refinement.RefinementOptions
ThresholdType = refinement.ThresholdType
SymmetrizeType = refinement.SymmetrizeType

SpectralClusterer = spectral_clusterer.SpectralClusterer

EigenGapType = utils.EigenGapType

VbxOptions = vbx.VbxOptions
vbx_refine = vbx.vbx_refine
vbx_refine_with_proba = vbx.vbx_refine_with_proba

ICASSP2018_REFINEMENT_SEQUENCE = configs.ICASSP2018_REFINEMENT_SEQUENCE
TURNTODIARIZE_REFINEMENT_SEQUENCE = configs.TURNTODIARIZE_REFINEMENT_SEQUENCE
NME2019_REFINEMENT_SEQUENCE = configs.NME2019_REFINEMENT_SEQUENCE

__all__ = [
    "__version__",
    "AffinityType",
    "AutoTune",
    "AutoTuneProxy",
    "ConstraintMatrix",
    "ConstraintName",
    "ConstraintOptions",
    "CustomKMeans",
    "Deflicker",
    "EigenGapType",
    "FallbackClusterer",
    "FallbackClustererType",
    "FallbackOptions",
    "ICASSP2018_REFINEMENT_SEQUENCE",
    "IntegrationType",
    "LaplacianType",
    "MultiStageClusterer",
    "NME2019_REFINEMENT_SEQUENCE",
    "NaiveClusterer",
    "NystromOptions",
    "PreClustererType",
    "RefinementName",
    "RefinementOptions",
    "SingleClusterCondition",
    "SpectralClusterer",
    "SymmetrizeType",
    "TURNTODIARIZE_REFINEMENT_SEQUENCE",
    "ThresholdType",
    "VbxOptions",
    "affinity",
    "autotune",
    "configs",
    "constraint",
    "custom_distance_kmeans",
    "discretize",
    "fallback_clusterer",
    "laplacian",
    "landmark_spectral_embedding",
    "multi_stage_clusterer",
    "naive_clusterer",
    "nystrom",
    "refinement",
    "run_cluster_qr",
    "run_discretize",
    "spectral_clusterer",
    "utils",
    "vbx",
    "vbx_refine",
    "vbx_refine_with_proba",
    "weighted_ward_compress",
]
