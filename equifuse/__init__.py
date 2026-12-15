"""EquiFuse: Software Eye-in-Hand, Zero-Hardware Causal Duality & Effective Scaling Curation.

Backed by an 11-study empirical program (OpenFindings Papers 1-11):
  - Software Eye-in-Hand (CalibratedSoftWrist with Live-Pose moving camera support & SpatialFoveator)
  - Input-Output Causal Duality Cure (CausalModalityRegularizer & zero-input AuxModalityHead)
  - Geometry-Preserving Photometric Augmentation (GeometryPreservingPhotometricAug, Paper 9)
  - Stage 0 Embodied Data Auditor & Effective Scaling Curation (`equifuse-audit`, Paper 10)
  - Active EquiFuse under Physical Occlusion (Live-Pose CalibratedSoftWrist, Paper 11)
  - 5-line drop-in wrapper for HuggingFace LeRobot & arbitrary PyTorch policies (EquiFuseWrapper)
"""

from .auditor import (
    AuditReport,
    EpisodeQualityScore,
    audit_dataset,
    audit_episodes_arrays,
    audit_hf_lerobot,
    curate_episodes_by_quality,
    score_episode_motion,
)
from .causal import AuxModalityHead, CausalModalityRegularizer
from .foveator import CalibratedSoftWrist, SpatialFoveator, frozen_backbone_forward
from .photometric import GeometryPreservingPhotometricAug
from .wrapper import EquiFuseConfig, EquiFuseWrapper

__version__ = "0.3.1"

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
    "audit_hf_lerobot",
    "score_episode_motion",
    "curate_episodes_by_quality",
]
