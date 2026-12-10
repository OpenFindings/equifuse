"""Minimal 5-line EquiFuse-Zero quickstart for HuggingFace LeRobot-style policies.

Demonstrates:
  1. Training a frozen-backbone visual manipulation policy with `EquiFuseWrapper`:
     - Synthesizes a Software Eye-in-Hand (`observation.images.soft_wrist`) view from a
       single fixed camera (`observation.images.top`) with ZERO physical wrist camera.
     - Automatically strips raw `observation.wrench` from the policy-visible batch to
       prevent closed-loop causal shortcut collapse, while supervising wrench strictly
       as an output-only auxiliary loss (`ef.aux_loss(latent, batch)`).
  2. Deploying in `eval()` mode with ZERO wrench/force sensors in the input batch!
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from equifuse import EquiFuseConfig, EquiFuseWrapper, frozen_backbone_forward


class TinyLeRobotPolicy(nn.Module):
    """Toy LeRobot-style policy with a frozen vision backbone (proxy for DINOv2 ViT-S/14)."""

    def __init__(self, state_dim: int = 14, action_dim: int = 7, latent_dim: int = 128):
        super().__init__()
        # Frozen visual backbone (in practice: torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14'))
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=7, stride=4, padding=3),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        for p in self.backbone.parameters():
            p.requires_grad_(False)

        self.fusion = nn.Sequential(
            nn.Linear(32 * 2 + state_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        self.action_head = nn.Linear(latent_dim, action_dim)

    def forward_with_latent(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        # Sanity guarantee: raw wrench was stripped by EquiFuseWrapper!
        assert "observation.wrench" not in batch, "Raw wrench must NOT enter policy inputs!"
        z_top = frozen_backbone_forward(self.backbone, batch["observation.images.top"])
        z_wrist = frozen_backbone_forward(self.backbone, batch["observation.images.soft_wrist"])
        latent = self.fusion(torch.cat([z_top, z_wrist, batch["observation.state"]], dim=-1))
        pred_action = self.action_head(latent)
        return pred_action, latent


def main() -> None:
    torch.manual_seed(0)
    B, state_dim, action_dim, latent_dim = 4, 14, 7, 128

    policy = TinyLeRobotPolicy(state_dim=state_dim, action_dim=action_dim, latent_dim=latent_dim)

    # --- 5-LINE EQUIFUSE-ZERO INTEGRATION ---
    ef = EquiFuseWrapper(
        EquiFuseConfig(state_dim=state_dim, foveator="learned_1h", aux_wrench_dim=6, latent_dim=latent_dim)
    )
    opt = torch.optim.AdamW(list(policy.parameters()) + list(ef.parameters()), lr=1e-3)

    # 1. Training step (training station logs wrench; EquiFuse moves it to output-only Aux Head!)
    train_batch = {
        "observation.images.top": torch.randn(B, 3, 64, 64),
        "observation.state": torch.randn(B, state_dim),
        "observation.wrench": torch.randn(B, 6),  # Logged at training station only
        "action": torch.randn(B, action_dim),
    }
    policy.train()
    ef.train()
    aug_batch = ef.augment_batch(train_batch)
    pred_action, latent = policy.forward_with_latent(aug_batch)
    action_loss = F.mse_loss(pred_action, aug_batch["action"])
    total_loss = action_loss + ef.aux_loss(latent, aug_batch)

    opt.zero_grad()
    total_loss.backward()
    opt.step()

    # Verify frozen backbone stayed 100% frozen while SpatialFoveator learned!
    assert all(p.grad is None for p in policy.backbone.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in ef.foveator.parameters())
    print(
        f"[TRAIN] action_loss={action_loss.item():.4f} | total_loss={total_loss.item():.4f} | "
        f"soft_wrist={tuple(aug_batch['observation.images.soft_wrist'].shape)}"
    )

    # 2. Deployment step (ZERO wrist cameras, ZERO force/torque sensors!)
    policy.eval()
    ef.eval()
    deploy_batch = {
        "observation.images.top": torch.randn(1, 3, 64, 64),
        "observation.state": torch.randn(1, state_dim),
    }
    with torch.no_grad():
        deploy_aug = ef.augment_batch(deploy_batch)
        deploy_action, _ = policy.forward_with_latent(deploy_aug)
    print(f"[DEPLOY] zero-hardware inference OK! action_shape={tuple(deploy_action.shape)}")


if __name__ == "__main__":
    main()
