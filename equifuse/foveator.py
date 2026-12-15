"""Invention 1: Software Eye-in-Hand (Virtual Moving Wrist from Fixed Cameras).

Provides two drop-in PyTorch modules that synthesize coordinate-equivariant,
end-effector-centered views from an existing fixed camera with zero extra hardware:

1. `CalibratedSoftWrist`: Exact 3D pinhole projection (supports standard OpenCV/ROS
   intrinsics K + extrinsics T_cam_world, OR MuJoCo cam_pos/cam_xmat/fovy) feeding
   a differentiable bilinear `F.grid_sample` crop. Verified in Paper 8 (`C1`/`C8`)
   to lift a single fixed chest camera from 40.0%/0.0% -> 96.7% ID / 22.5% OOD.
2. `SpatialFoveator`: Zero-calibration differentiable 1-hand or 2-hand spatial
   foveator predicting bounded crop boxes from robot proprioception. Verified on
   real AgiBotWorld2026 G2 (`DINO A1`) to statistically beat physical dual wrist
   cameras on OOD (+5.97 pp*) with zero wrist hardware.
3. `frozen_backbone_forward`: Helper that keeps a pretrained ViT (DINOv2/SigLIP)
   strictly frozen while cleanly propagating spatial gradients into `SpatialFoveator`.
"""

from __future__ import annotations

import math
from typing import Callable, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def frozen_backbone_forward(backbone: nn.Module, image: torch.Tensor) -> torch.Tensor:
    """Run a frozen vision backbone while preserving input gradients when needed.

    When `image.requires_grad` is True (e.g., produced by `SpatialFoveator` via
    `F.grid_sample`), wrapping the backbone in `torch.no_grad()` would sever
    spatial gradients. Assuming backbone parameters have `requires_grad=False`,
    running without `torch.no_grad()` keeps weights strictly frozen while letting
    gradients flow back into the foveator MLP.
    """
    if image.requires_grad:
        return backbone(image)
    with torch.no_grad():
        return backbone(image)


def _sample_crop_boxes(
    image: torch.Tensor,
    cx: torch.Tensor,
    cy: torch.Tensor,
    scale_x: torch.Tensor,
    scale_y: Optional[torch.Tensor] = None,
    out_size: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """Differentiably crop `(B, C, H, W)` images around normalized centers `(cx, cy) in [-1, 1]`."""
    if image.ndim != 4:
        raise ValueError(f"Expected 4-D image tensor (B, C, H, W), got {tuple(image.shape)}")
    B, C, H, W = image.shape
    out_h, out_w = out_size if out_size is not None else (H, W)
    sy = scale_x if scale_y is None else scale_y
    theta = torch.zeros((B, 2, 3), device=image.device, dtype=image.dtype)
    theta[:, 0, 0] = scale_x
    theta[:, 1, 1] = sy
    theta[:, 0, 2] = cx
    theta[:, 1, 2] = cy
    grid = F.affine_grid(theta, size=(B, C, out_h, out_w), align_corners=False)
    return F.grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=False)


class CalibratedSoftWrist(nn.Module):
    """Exact 3D-projected Software Eye-in-Hand crop from a calibrated fixed camera.

    Supports either:
      - Standard robotics pinhole parameters: `intrinsics_K` (3x3), `T_cam_world` (4x4,
        OpenCV convention: +X right, +Y down, +Z forward), and `raw_hw=(H, W)`.
      - MuJoCo camera parameters: `mujoco_cam_pos` (3,), `mujoco_cam_xmat` (3x3,
        columns = [right, up, -forward]), and `mujoco_fovy_deg` (float).
    """

    def __init__(
        self,
        *,
        crop_radius_m: float = 0.14,
        min_scale: float = 0.24,
        max_scale: float = 0.65,
        out_size: Optional[Tuple[int, int]] = None,
        intrinsics_K: Optional[Sequence[Sequence[float]]] = None,
        T_cam_world: Optional[Sequence[Sequence[float]]] = None,
        raw_hw: Optional[Tuple[int, int]] = None,
        mujoco_cam_pos: Optional[Sequence[float]] = None,
        mujoco_cam_xmat: Optional[Sequence[Sequence[float]]] = None,
        mujoco_fovy_deg: float = 52.0,
    ):
        super().__init__()
        self.crop_radius_m = float(crop_radius_m)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.out_size = out_size

        if intrinsics_K is not None and T_cam_world is not None:
            if raw_hw is None:
                raise ValueError("raw_hw=(H, W) is required when using intrinsics_K + T_cam_world")
            self.mode = "pinhole"
            K = torch.as_tensor(intrinsics_K, dtype=torch.float32)
            T = torch.as_tensor(T_cam_world, dtype=torch.float32)
            self.register_buffer("K", K)
            self.register_buffer("R_cw", T[:3, :3].clone())
            self.register_buffer("t_cw", T[:3, 3].clone())
            self.raw_h, self.raw_w = int(raw_hw[0]), int(raw_hw[1])
        elif mujoco_cam_pos is not None and mujoco_cam_xmat is not None:
            self.mode = "mujoco"
            self.register_buffer("cam_pos", torch.as_tensor(mujoco_cam_pos, dtype=torch.float32))
            self.register_buffer("cam_xmat", torch.as_tensor(mujoco_cam_xmat, dtype=torch.float32))
            self.tan_half_y = math.tan(math.radians(float(mujoco_fovy_deg)) * 0.5)
        else:
            raise ValueError(
                "Provide either (intrinsics_K, T_cam_world, raw_hw) or (mujoco_cam_pos, mujoco_cam_xmat)."
            )

    def project(
        self,
        ee_xyz: torch.Tensor,
        img_hw: Tuple[int, int],
        *,
        T_cam_world: Optional[torch.Tensor] = None,
        cam_pos: Optional[torch.Tensor] = None,
        cam_xmat: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project 3D world end-effector positions `(B, 3)` to normalized `(cx, cy, sx, sy)`.

        For moving/active head cameras (Paper 11 `Active EquiFuse`), pass live per-frame
        camera extrinsics via `T_cam_world` `(4, 4)` or `(B, 4, 4)` (pinhole mode) or
        `(cam_pos, cam_xmat)` of shape `(3,)/(B, 3)` and `(3, 3)/(B, 3, 3)` (MuJoCo mode).
        """
        H, W = img_hw
        if self.mode == "pinhole":
            if T_cam_world is not None:
                T_dyn = T_cam_world.to(device=ee_xyz.device, dtype=ee_xyz.dtype)
                if T_dyn.ndim == 2:
                    R_cw = T_dyn[:3, :3]
                    t_cw = T_dyn[:3, 3]
                    p_cam = torch.matmul(ee_xyz, R_cw.T) + t_cw[None, :]
                else:
                    R_cw = T_dyn[:, :3, :3]
                    t_cw = T_dyn[:, :3, 3]
                    p_cam = torch.bmm(R_cw, ee_xyz.unsqueeze(-1)).squeeze(-1) + t_cw
            else:
                p_cam = torch.matmul(ee_xyz, self.R_cw.to(ee_xyz.dtype).T) + self.t_cw.to(ee_xyz.dtype)[None, :]
            z = p_cam[:, 2].clamp(min=0.05)
            fx, fy = self.K[0, 0], self.K[1, 1]
            cx0, cy0 = self.K[0, 2], self.K[1, 2]
            u = fx * (p_cam[:, 0] / z) + cx0
            v = fy * (p_cam[:, 1] / z) + cy0
            cx = (2.0 * u / float(self.raw_w) - 1.0).clamp(-0.85, 0.85)
            cy = (2.0 * v / float(self.raw_h) - 1.0).clamp(-0.85, 0.85)
            sx = (2.0 * fx * (self.crop_radius_m / z) / float(self.raw_w)).clamp(self.min_scale, self.max_scale)
            sy = (2.0 * fy * (self.crop_radius_m / z) / float(self.raw_h)).clamp(self.min_scale, self.max_scale)
            return cx, cy, sx, sy

        # MuJoCo convention: columns of cam_xmat are [right, up, -forward]
        cpos = self.cam_pos.to(device=ee_xyz.device, dtype=ee_xyz.dtype) if cam_pos is None else cam_pos.to(device=ee_xyz.device, dtype=ee_xyz.dtype)
        cmat = self.cam_xmat.to(device=ee_xyz.device, dtype=ee_xyz.dtype) if cam_xmat is None else cam_xmat.to(device=ee_xyz.device, dtype=ee_xyz.dtype)
        rel = ee_xyz - (cpos[None, :] if cpos.ndim == 1 else cpos)
        if cmat.ndim == 2:
            p_cam = torch.matmul(rel, cmat)  # (B, 3): x=right, y=up, z=-forward
        else:
            p_cam = torch.bmm(rel.unsqueeze(1), cmat).squeeze(1)
        depth = (-p_cam[:, 2]).clamp(min=0.05)
        aspect = float(W) / float(H)
        tan_x = self.tan_half_y * aspect
        cx = (p_cam[:, 0] / (depth * tan_x)).clamp(-0.85, 0.85)
        cy = (-p_cam[:, 1] / (depth * self.tan_half_y)).clamp(-0.85, 0.85)
        sy = (self.crop_radius_m / (depth * self.tan_half_y)).clamp(self.min_scale, self.max_scale)
        sx = (self.crop_radius_m / (depth * tan_x)).clamp(self.min_scale, self.max_scale)
        return cx, cy, sx, sy

    def forward(
        self,
        image: torch.Tensor,
        ee_xyz: torch.Tensor,
        *,
        T_cam_world: Optional[torch.Tensor] = None,
        cam_pos: Optional[torch.Tensor] = None,
        cam_xmat: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return end-effector-centered software wrist crop `(B, C, H_out, W_out)`."""
        cx, cy, sx, sy = self.project(
            ee_xyz.to(image.dtype),
            (image.shape[-2], image.shape[-1]),
            T_cam_world=T_cam_world,
            cam_pos=cam_pos,
            cam_xmat=cam_xmat,
        )
        return _sample_crop_boxes(image, cx, cy, sx, sy, out_size=self.out_size)


class SpatialFoveator(nn.Module):
    """Uncalibrated differentiable Software Eye-in-Hand foveator (1-hand or 2-hand).

    Maps normalized robot proprioception (`state: (B, state_dim)`) to bounded 2D crop
    boxes `(cx, cy, scale)` for `num_hands` hands and extracts differentiable virtual
    wrist views via `F.grid_sample`. Zero camera calibration required.
    """

    def __init__(
        self,
        state_dim: int,
        *,
        num_hands: int = 1,
        hidden_dim: int = 128,
        min_scale: float = 0.22,
        max_scale: float = 0.60,
        max_center: float = 0.75,
        out_size: Optional[Tuple[int, int]] = None,
    ):
        super().__init__()
        if num_hands not in (1, 2):
            raise ValueError(f"num_hands must be 1 or 2, got {num_hands}")
        self.state_dim = int(state_dim)
        self.num_hands = int(num_hands)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.max_center = float(max_center)
        self.out_size = out_size

        self.mlp = nn.Sequential(
            nn.Linear(self.state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3 * self.num_hands),
        )
        # Initialize near image center (or left/right halves for bimanual) at ~0.40 scale
        nn.init.zeros_(self.mlp[-1].weight)
        init_bias = torch.zeros(3 * self.num_hands)
        if self.num_hands == 2:
            init_bias[0] = -0.30  # left hand bias
            init_bias[3] = +0.30  # right hand bias
        self.mlp[-1].bias.data.copy_(init_bias)

    def predict_boxes(self, state: torch.Tensor) -> torch.Tensor:
        """Predict `(B, num_hands, 3)` boxes `[cx, cy, scale]`."""
        raw = self.mlp(state).view(state.shape[0], self.num_hands, 3)
        cx = self.max_center * torch.tanh(raw[..., 0])
        cy = self.max_center * torch.tanh(raw[..., 1])
        s = self.min_scale + (self.max_scale - self.min_scale) * torch.sigmoid(raw[..., 2])
        return torch.stack([cx, cy, s], dim=-1)

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """Return `(B, C, H_out, W_out)` for `num_hands=1` or `(B, 2, C, H_out, W_out)` for `num_hands=2`."""
        boxes = self.predict_boxes(state.to(image.dtype))
        crops = [
            _sample_crop_boxes(
                image,
                boxes[:, h, 0],
                boxes[:, h, 1],
                boxes[:, h, 2],
                out_size=self.out_size,
            )
            for h in range(self.num_hands)
        ]
        return crops[0] if self.num_hands == 1 else torch.stack(crops, dim=1)
