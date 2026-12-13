"""5-line drop-in wrapper for HuggingFace LeRobot & arbitrary PyTorch manipulation policies.

Works seamlessly with any batch dictionary following LeRobot naming conventions
(e.g., `observation.images.top`, `observation.state`, `observation.wrench`) or
custom key names.

Example (5-line LeRobot integration):
    >>> from equifuse import EquiFuseConfig, EquiFuseWrapper
    >>> ef = EquiFuseWrapper(EquiFuseConfig(state_dim=14, foveator="learned_1h", aux_wrench_dim=6, latent_dim=256))
    >>> batch = ef.augment_batch(batch)                        # Adds Software Eye-in-Hand view + regularizes causal inputs
    >>> action_loss, latent = policy_forward_with_latent(batch)
    >>> total_loss = action_loss + ef.aux_loss(latent, batch)  # Zero-input Aux-Only wrench/finger supervision!
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .causal import AuxModalityHead, CausalModalityRegularizer
from .foveator import CalibratedSoftWrist, SpatialFoveator
from .photometric import GeometryPreservingPhotometricAug


@dataclass
class EquiFuseConfig:
    """Configuration for `EquiFuseWrapper`."""

    # Input / output batch dictionary keys (LeRobot defaults)
    image_key: str = "observation.images.top"
    state_key: str = "observation.state"
    soft_wrist_key: str = "observation.images.soft_wrist"
    soft_wrist_right_key: str = "observation.images.soft_wrist_right"
    ee_pos_key: str = "observation.ee_pos"  # Used when foveator="calibrated"
    wrench_key: str = "observation.wrench"
    finger_key: str = "observation.finger_state"

    # Invention 1: Software Eye-in-Hand
    # Modes: "none" | "learned_1h" | "learned_2h" | "calibrated"
    foveator: str = "learned_1h"
    state_dim: int = 14
    foveator_hidden_dim: int = 128
    out_size: Optional[Tuple[int, int]] = None
    # Calibration parameters (required only when foveator="calibrated")
    crop_radius_m: float = 0.14
    intrinsics_K: Optional[Sequence[Sequence[float]]] = None
    T_cam_world: Optional[Sequence[Sequence[float]]] = None
    raw_hw: Optional[Tuple[int, int]] = None
    mujoco_cam_pos: Optional[Sequence[float]] = None
    mujoco_cam_xmat: Optional[Sequence[Sequence[float]]] = None
    mujoco_fovy_deg: float = 52.0

    # Invention 2A: Causal input regularization (if keeping wrench/finger as input)
    causal_input_keys: Tuple[str, ...] = ()
    mod_dropout: float = 0.50
    mod_noise_std: float = 0.15
    mod_lag_p: float = 0.30

    # Invention 2B: Zero-input Output-Only Auxiliary Supervision (RECOMMENDED — C6/C8!)
    latent_dim: int = 256
    aux_wrench_dim: int = 0
    aux_wrench_weight: float = 0.25
    aux_finger_dim: int = 0
    aux_finger_weight: float = 0.25
    strip_aux_inputs_from_batch: bool = True

    # Invention 3 (v0.2.0 / Paper 9): Geometry-Preserving Photometric Augmentation (`V1-2k`)
    # WARNING: Never combine with SpatialNorm (`V6`), GlobalDrop (`V2`), or StateNoise (`V3`).
    photometric_aug: bool = False
    p_rgb_perm: float = 0.30
    p_cutout: float = 0.35


class EquiFuseWrapper(nn.Module):
    """Drop-in PyTorch plugin that adds Software Eye-in-Hand + Causal Duality + v2 Photometric Aug."""

    def __init__(self, cfg: EquiFuseConfig):
        super().__init__()
        self.cfg = cfg

        # Software Eye-in-Hand module
        if cfg.foveator == "none":
            self.foveator: Optional[nn.Module] = None
        elif cfg.foveator == "learned_1h":
            self.foveator = SpatialFoveator(
                cfg.state_dim, num_hands=1, hidden_dim=cfg.foveator_hidden_dim, out_size=cfg.out_size
            )
        elif cfg.foveator == "learned_2h":
            self.foveator = SpatialFoveator(
                cfg.state_dim, num_hands=2, hidden_dim=cfg.foveator_hidden_dim, out_size=cfg.out_size
            )
        elif cfg.foveator == "calibrated":
            self.foveator = CalibratedSoftWrist(
                crop_radius_m=cfg.crop_radius_m,
                out_size=cfg.out_size,
                intrinsics_K=cfg.intrinsics_K,
                T_cam_world=cfg.T_cam_world,
                raw_hw=cfg.raw_hw,
                mujoco_cam_pos=cfg.mujoco_cam_pos,
                mujoco_cam_xmat=cfg.mujoco_cam_xmat,
                mujoco_fovy_deg=cfg.mujoco_fovy_deg,
            )
        else:
            raise ValueError(f"Unknown foveator mode: {cfg.foveator!r}")

        # Causal input regularizer
        self.causal_reg = CausalModalityRegularizer(
            dropout_p=cfg.mod_dropout,
            noise_std=cfg.mod_noise_std,
            lag_p=cfg.mod_lag_p,
        )

        # Output-only auxiliary heads (zero deployment sensor cost!)
        self.aux_wrench_head: Optional[AuxModalityHead] = (
            AuxModalityHead(cfg.latent_dim, cfg.aux_wrench_dim, loss_weight=cfg.aux_wrench_weight)
            if cfg.aux_wrench_dim > 0 and cfg.aux_wrench_weight > 0.0
            else None
        )
        self.aux_finger_head: Optional[AuxModalityHead] = (
            AuxModalityHead(cfg.latent_dim, cfg.aux_finger_dim, loss_weight=cfg.aux_finger_weight)
            if cfg.aux_finger_dim > 0 and cfg.aux_finger_weight > 0.0
            else None
        )

        # EquiFuse v2: Geometry-Preserving Photometric Augmentation (Paper 9)
        self.photometric: Optional[GeometryPreservingPhotometricAug] = (
            GeometryPreservingPhotometricAug(p_rgb_perm=cfg.p_rgb_perm, p_cutout=cfg.p_cutout)
            if cfg.photometric_aug
            else None
        )

    def augment_batch(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Inject Software Eye-in-Hand view(s) & apply Causal Duality hygiene to a LeRobot batch.

        - Adds `cfg.soft_wrist_key` (and `cfg.soft_wrist_right_key` for `learned_2h`).
        - Optionally applies geometry-preserving photometric aug (`cfg.photometric_aug=True`)
          during training to both global and soft-wrist RGB views (Paper 9 `V1-2k`).
        - Applies training-only `CausalModalityRegularizer` to `cfg.causal_input_keys`.
        - When `cfg.strip_aux_inputs_from_batch=True` and `AuxModalityHead` is enabled,
          removes raw `wrench_key`/`finger_key` from the policy-visible batch (storing
          them under `_equifuse_aux_*` for `aux_loss()`) so the policy CANNOT leak or
          overfit on raw downstream sensors!
        """
        out = dict(batch)

        # 1. Software Eye-in-Hand synthesis
        if self.foveator is not None and self.cfg.image_key in out:
            img = out[self.cfg.image_key]
            if isinstance(self.foveator, CalibratedSoftWrist):
                if self.cfg.ee_pos_key in out:
                    ee_xyz = out[self.cfg.ee_pos_key]
                else:
                    # Fallback: first 3 entries of observation.state
                    ee_xyz = out[self.cfg.state_key][..., :3]
                out[self.cfg.soft_wrist_key] = self.foveator(img, ee_xyz)
            else:
                state = out[self.cfg.state_key]
                if state.ndim == 3:
                    state = state[:, -1, :]  # Latest timestep
                crops = self.foveator(img, state)
                if self.cfg.foveator == "learned_2h":
                    out[self.cfg.soft_wrist_key] = crops[:, 0]
                    out[self.cfg.soft_wrist_right_key] = crops[:, 1]
                else:
                    out[self.cfg.soft_wrist_key] = crops

        # 1b. EquiFuse v2 Geometry-Preserving Photometric Augmentation (train-only)
        if self.photometric is not None and self.training:
            for k in (self.cfg.image_key, self.cfg.soft_wrist_key, self.cfg.soft_wrist_right_key):
                if k in out and isinstance(out[k], torch.Tensor) and out[k].ndim == 4 and out[k].shape[1] == 3:
                    out[k] = self.photometric(out[k])

        # 2. CausalDrop + Noise on any explicitly kept action-coupled inputs
        for key in self.cfg.causal_input_keys:
            if key in out and isinstance(out[key], torch.Tensor):
                reg_x, _ = self.causal_reg(out[key])
                out[key] = reg_x

        # 3. Guarantee zero-input leakage for Aux-Only targets
        if self.aux_wrench_head is not None and self.cfg.wrench_key in out:
            out["_equifuse_aux_wrench"] = out[self.cfg.wrench_key]
            if self.cfg.strip_aux_inputs_from_batch:
                out.pop(self.cfg.wrench_key, None)
        if self.aux_finger_head is not None and self.cfg.finger_key in out:
            out["_equifuse_aux_finger"] = out[self.cfg.finger_key]
            if self.cfg.strip_aux_inputs_from_batch:
                out.pop(self.cfg.finger_key, None)

        return out

    def aux_loss(
        self,
        latent: torch.Tensor,
        batch: Dict[str, Any],
        *,
        wrench_target: Optional[torch.Tensor] = None,
        finger_target: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute total output-only auxiliary loss (returns 0 during eval or when targets absent)."""
        total = latent.new_zeros(())
        if self.aux_wrench_head is not None:
            wt = wrench_target if wrench_target is not None else batch.get("_equifuse_aux_wrench", batch.get(self.cfg.wrench_key))
            if wt is not None:
                total = total + self.aux_wrench_head.compute_loss(latent, wt)
        if self.aux_finger_head is not None:
            ft = finger_target if finger_target is not None else batch.get("_equifuse_aux_finger", batch.get(self.cfg.finger_key))
            if ft is not None:
                total = total + self.aux_finger_head.compute_loss(latent, ft)
        return total
