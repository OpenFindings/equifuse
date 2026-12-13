"""Geometry-Preserving Photometric Augmentation (EquiFuse v2 — Paper 9).

Paper 9 (OpenFindings) showed across 1,540 paired MuJoCo closed-loop rollouts
across 22 policies that strong *geometry-preserving* photometric augmentation
on top of EquiFuse-Zero (`V1-2k`) pushes closed-loop OOD success to 27.5%
(35.0% lift, 0.46 cm OOD wait jitter — lowest across all 22 policies) while
maintaining 90.0% ID success.

Crucially, this transform NEVER applies spatial flips, random resized crops, or
pixel translations, because any uncompensated spatial warp breaks the 3D FK ->
2D pinhole coordinate equivariance of Software Eye-in-Hand (`CalibratedSoftWrist`).

Four Silent OOD Traps to Avoid (Paper 9):
  1. SpatialNorm on soft-wrist features (`V6`): improves offline val ADE to
     0.389 cm while crashing closed-loop OOD to 2.5% (p = 0.0117).
  2. GlobalDrop (`V2`): randomly dropping the global camera dissociates grasping
     (96.7% ID lift) from placing (56.7% ID success).
  3. StateNoise (`V3`): injecting proprioceptive noise misaligns Soft-Wrist crop
     projection (63.3% ID / 7.5% OOD).
  4. Over-training (`V1-4k`): lowers offline val ADE (0.541 -> 0.415 cm) while
     collapsing closed-loop ID success (90.0% -> 60.0%, p = 0.0010 vs. C8).
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class GeometryPreservingPhotometricAug(nn.Module):
    """Strong RGB photometric augmentation that strictly preserves pixel geometry.

    Applies per-sample (during ``self.training`` only):
      - Random RGB channel permutation (prob ``p_rgb_perm``)
      - Random gain (contrast) and bias (brightness) jitter
      - Random gamma curve jitter
      - Random saturation jitter
      - Random solid-color rectangular cutouts (prob ``p_cutout``)

    Expects float image tensors in ``[0, 1]`` of shape ``(B, 3, H, W)``.
    Output is clamped to ``[0, 1]`` with identical shape and spatial alignment.
    """

    def __init__(
        self,
        p_rgb_perm: float = 0.30,
        gain_range: Tuple[float, float] = (0.70, 1.35),
        bias_range: Tuple[float, float] = (-0.15, 0.15),
        gamma_range: Tuple[float, float] = (0.75, 1.35),
        sat_range: Tuple[float, float] = (0.50, 1.50),
        p_cutout: float = 0.35,
        cutout_frac: Tuple[float, float] = (0.08, 0.22),
    ) -> None:
        super().__init__()
        self.p_rgb_perm = float(p_rgb_perm)
        self.gain_range = (float(gain_range[0]), float(gain_range[1]))
        self.bias_range = (float(bias_range[0]), float(bias_range[1]))
        self.gamma_range = (float(gamma_range[0]), float(gamma_range[1]))
        self.sat_range = (float(sat_range[0]), float(sat_range[1]))
        self.p_cutout = float(p_cutout)
        self.cutout_frac = (float(cutout_frac[0]), float(cutout_frac[1]))

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return img
        if img.ndim != 4 or img.shape[1] != 3:
            raise ValueError(f"Expected (B, 3, H, W) tensor, got {tuple(img.shape)}")

        B, _, H, W = img.shape
        device = img.device
        dtype = img.dtype
        x = img.clamp(0.0, 1.0).clone()

        # 1. Random RGB channel permutation (breaks color-shortcut memorization)
        if self.p_rgb_perm > 0.0:
            perm_mask = torch.rand(B, device=device) < self.p_rgb_perm
            for i in torch.nonzero(perm_mask, as_tuple=False).flatten().tolist():
                perm = torch.randperm(3, device=device)
                x[i] = x[i, perm]

        # 2. Random gamma
        g_lo, g_hi = self.gamma_range
        gamma = torch.empty((B, 1, 1, 1), device=device, dtype=dtype).uniform_(g_lo, g_hi)
        x = x.clamp(min=1e-6).pow(gamma)

        # 3. Random saturation
        s_lo, s_hi = self.sat_range
        sat = torch.empty((B, 1, 1, 1), device=device, dtype=dtype).uniform_(s_lo, s_hi)
        luma = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        x = luma + sat * (x - luma)

        # 4. Random per-channel gain & bias
        gain = torch.empty((B, 3, 1, 1), device=device, dtype=dtype).uniform_(*self.gain_range)
        bias = torch.empty((B, 3, 1, 1), device=device, dtype=dtype).uniform_(*self.bias_range)
        x = (x * gain + bias).clamp(0.0, 1.0)

        # 5. Random color cutout (occlusion robustness without spatial shift)
        if self.p_cutout > 0.0 and H >= 8 and W >= 8:
            cut_mask = torch.rand(B, device=device) < self.p_cutout
            f_lo, f_hi = self.cutout_frac
            for i in torch.nonzero(cut_mask, as_tuple=False).flatten().tolist():
                fh = float(torch.empty(1).uniform_(f_lo, f_hi).item())
                fw = float(torch.empty(1).uniform_(f_lo, f_hi).item())
                ch = max(1, int(round(H * fh)))
                cw = max(1, int(round(W * fw)))
                y0 = int(torch.randint(0, max(1, H - ch + 1), (1,)).item())
                x0 = int(torch.randint(0, max(1, W - cw + 1), (1,)).item())
                fill = torch.rand((3, 1, 1), device=device, dtype=dtype)
                x[i, :, y0 : y0 + ch, x0 : x0 + cw] = fill

        return x
