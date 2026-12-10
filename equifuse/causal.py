"""Invention 2: Input-Output Causal Duality Cure for Action-Coupled Modalities.

Paper 7 (`or:2026:f30dbc5f`) proved that feeding downstream action-coupled sensors
(contact wrench / joint effort / 5-finger pre-shaping) as raw inputs causes
catastrophic closed-loop causal collapse (Spearman rho = -0.536: 3.3% / 26.7% ID).

Paper 8 (`or:2026:ddb2ff7c`) established two cures:
1. `CausalModalityRegularizer`: Training-only modality dropout + causal 1-frame
   lag + scale-aware Gaussian noise (breaks brittle shortcut co-adaptation when
   keeping a sensor as an input).
2. `AuxModalityHead` (RECOMMENDED — Input-Output Causal Duality Cure): Removes
   the shortcut sensor from policy inputs altogether (zero test-time covariate shift,
   zero test-time force/tactile hardware!) and supervises logged training-station
   wrench/finger signals strictly as an output-only auxiliary target. Verified to
   jump single-camera closed-loop success from 26.7% -> 86.7% (`C6`, +60.0 pp*)
   and 96.7% ID / 22.5% OOD when paired with Software Eye-in-Hand (`C8`).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalModalityRegularizer(nn.Module):
    """Training-only causal regularizer for action-coupled proprioceptive streams.

    During `self.training`:
      - Drops the entire modality stream per sample with probability `dropout_p`.
      - Applies a 1-step causal lag along the temporal axis with probability `lag_p`
        (when input is 3-D `(B, T, D)` with `T >= 2`).
      - Adds scale-aware Gaussian noise `noise_std * per_feature_std`.
    During `eval()`, returns inputs untouched.
    """

    def __init__(
        self,
        dropout_p: float = 0.5,
        noise_std: float = 0.15,
        lag_p: float = 0.3,
    ):
        super().__init__()
        self.dropout_p = float(dropout_p)
        self.noise_std = float(noise_std)
        self.lag_p = float(lag_p)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if not self.training:
            return x, valid_mask

        out = x.clone()
        mask = valid_mask.clone() if valid_mask is not None else None
        B = out.shape[0]

        # 1. Causal 1-frame lag on 3-D temporal streams (B, T, D)
        if self.lag_p > 0.0 and out.ndim == 3 and out.shape[1] >= 2:
            do_lag = torch.rand((B,), device=out.device) < self.lag_p
            if do_lag.any():
                lagged = torch.cat([out[:, :1, :], out[:, :-1, :]], dim=1)
                out = torch.where(do_lag[:, None, None], lagged, out)

        # 2. Scale-aware Gaussian noise
        if self.noise_std > 0.0:
            dims = tuple(range(out.ndim - 1))
            feat_std = out.detach().std(dim=dims, keepdim=True).clamp(min=1e-3)
            out = out + torch.randn_like(out) * (self.noise_std * feat_std)

        # 3. Sample-level modality dropout
        if self.dropout_p > 0.0:
            drop = torch.rand((B,), device=out.device) < self.dropout_p
            if drop.any():
                view_shape = (B,) + (1,) * (out.ndim - 1)
                out = torch.where(drop.view(view_shape), torch.zeros_like(out), out)
                if mask is not None:
                    m_shape = (B,) + (1,) * (mask.ndim - 1)
                    mask = torch.where(drop.view(m_shape), torch.zeros_like(mask), mask)

        return out, mask


class AuxModalityHead(nn.Module):
    """Zero-Input Output-Only Auxiliary Supervision Head (Wrench / Finger Aux-Only).

    Supervises contact wrench, joint effort, or dexterous finger states purely from
    the policy's visual-proprioceptive latent during training. At deployment time,
    this head is unused — requiring ZERO physical force/tactile sensors on the robot
    and guaranteeing ZERO closed-loop input covariate shift.
    """

    def __init__(
        self,
        latent_dim: int,
        target_dim: int,
        *,
        hidden_dim: int = 256,
        loss_weight: float = 0.25,
        loss_type: str = "smooth_l1",
    ):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.target_dim = int(target_dim)
        self.loss_weight = float(loss_weight)
        self.loss_type = str(loss_type)

        self.net = nn.Sequential(
            nn.LayerNorm(self.latent_dim),
            nn.Linear(self.latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.target_dim),
        )
        # Running standardization buffers (updated lazily or via set_stats)
        self.register_buffer("target_mean", torch.zeros(self.target_dim))
        self.register_buffer("target_std", torch.ones(self.target_dim))

    @torch.no_grad()
    def set_target_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.target_mean.copy_(mean.to(self.target_mean.device, self.target_mean.dtype))
        self.target_std.copy_(std.to(self.target_std.device, self.target_std.dtype).clamp(min=1e-4))

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        """Predict normalized auxiliary modality from `(..., latent_dim)` -> `(..., target_dim)`."""
        return self.net(latent)

    def compute_loss(
        self,
        latent: torch.Tensor,
        target: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute weighted auxiliary regression loss; returns 0 if `loss_weight <= 0`."""
        if self.loss_weight <= 0.0:
            return latent.new_zeros(())
        pred = self.forward(latent)
        target_norm = (target.to(pred.dtype) - self.target_mean) / self.target_std
        if self.loss_type == "mse":
            err = F.mse_loss(pred, target_norm, reduction="none")
        else:
            err = F.smooth_l1_loss(pred, target_norm, reduction="none")

        if valid_mask is not None:
            m = valid_mask.to(err.dtype)
            while m.ndim < err.ndim:
                m = m.unsqueeze(-1)
            denom = m.sum().clamp(min=1.0) * (err.shape[-1] if m.shape[-1] == 1 else 1.0)
            loss = (err * m).sum() / denom
        else:
            loss = err.mean()
        return self.loss_weight * loss
