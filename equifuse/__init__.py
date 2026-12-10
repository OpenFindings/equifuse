"""EquiFuse: Software Eye-in-Hand & Zero-Hardware Causal Duality Plugin for Robotic Manipulation.

Backed by an 8-study empirical program (OpenFindings or:2026:2145fee2 -- or:2026:ddb2ff7c):
  - Software Eye-in-Hand (CalibratedSoftWrist & uncalibrated SpatialFoveator)
  - Input-Output Causal Duality Cure (CausalModalityRegularizer & zero-input AuxModalityHead)
  - 5-line drop-in wrapper for HuggingFace LeRobot & arbitrary PyTorch policies (EquiFuseWrapper)
  - Stage 0 Embodied Data Auditor CLI (`equifuse-audit`) powered by dataclue.app
"""

from .auditor import AuditReport, audit_dataset, audit_episodes_arrays
from .causal import AuxModalityHead, CausalModalityRegularizer
from .foveator import CalibratedSoftWrist, SpatialFoveator, frozen_backbone_forward
from .wrapper import EquiFuseConfig, EquiFuseWrapper

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CalibratedSoftWrist",
    "SpatialFoveator",
    "frozen_backbone_forward",
    "CausalModalityRegularizer",
    "AuxModalityHead",
    "EquiFuseConfig",
    "EquiFuseWrapper",
    "AuditReport",
    "audit_dataset",
    "audit_episodes_arrays",
]
