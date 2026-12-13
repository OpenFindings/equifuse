"""EquiFuse: Software Eye-in-Hand, Zero-Hardware Causal Duality & Effective Scaling Curation.

Backed by a 10-study empirical program (OpenFindings Papers 1-10):
  - Software Eye-in-Hand (CalibratedSoftWrist & uncalibrated SpatialFoveator)
  - Input-Output Causal Duality Cure (CausalModalityRegularizer & zero-input AuxModalityHead)
  - Geometry-Preserving Photometric Augmentation (GeometryPreservingPhotometricAug, Paper 9)
  - Stage 0 Embodied Data Auditor & Effective Scaling Curation (`equifuse-audit`, Paper 10)
  - 5-line drop-in wrapper for HuggingFace LeRobot & arbitrary PyTorch policies (EquiFuseWrapper)
"""

from .auditor import (
    AuditReport,
    EpisodeQualityScore,
    audit_dataset,
    audit_episodes_arrays,
    curate_episodes_by_quality,
    score_episode_motion,
)
from .causal import AuxModalityHead, CausalModalityRegularizer
from .foveator import CalibratedSoftWrist, SpatialFoveator, frozen_backbone_forward
from .photometric import GeometryPreservingPhotometricAug
from .wrapper import EquiFuseConfig, EquiFuseWrapper

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "CalibratedSoftWrist",
    "SpatialFoveator",
    "frozen_backbone_forward",
    "CausalModalityRegularizer",
    "AuxModalityHead",
    "GeometryPreservingPhotometricAug",
    "EquiFuseConfig",
    "EquiFuseWrapper",
    "AuditReport",
    "EpisodeQualityScore",
    "audit_dataset",
    "audit_episodes_arrays",
    "score_episode_motion",
    "curate_episodes_by_quality",
]
