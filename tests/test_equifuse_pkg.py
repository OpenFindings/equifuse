"""Unit and integration tests for the standalone `equifuse` package."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from equifuse import (
    AuditReport,
    AuxModalityHead,
    CalibratedSoftWrist,
    CausalModalityRegularizer,
    EquiFuseConfig,
    EquiFuseWrapper,
    SpatialFoveator,
    audit_dataset,
    audit_episodes_arrays,
    frozen_backbone_forward,
)
from equifuse.auditor import main as auditor_main


def test_calibrated_soft_wrist_pinhole_and_mujoco() -> None:
    B = 3
    img = torch.randn(B, 3, 96, 128)
    ee_xyz = torch.tensor(
        [
            [0.0, 0.0, 1.0],
            [0.1, -0.05, 0.8],
            [-0.1, 0.08, 1.2],
        ],
        dtype=torch.float32,
    )

    # 1. OpenCV / ROS pinhole convention
    K = [[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]]
    T = np.eye(4, dtype=np.float32)
    sw_pin = CalibratedSoftWrist(
        crop_radius_m=0.14,
        out_size=(64, 64),
        intrinsics_K=K,
        T_cam_world=T,
        raw_hw=(480, 640),
    )
    crop_pin = sw_pin(img, ee_xyz)
    assert crop_pin.shape == (B, 3, 64, 64)
    assert torch.isfinite(crop_pin).all()

    # Check center projection for [0, 0, 1] maps exactly to cx=0, cy=0
    cx, cy, sx, sy = sw_pin.project(ee_xyz[:1], (96, 128))
    assert abs(float(cx.item())) < 1e-5
    assert abs(float(cy.item())) < 1e-5
    assert 0.24 - 1e-6 <= float(sx.item()) <= 0.65 + 1e-6
    assert 0.24 - 1e-6 <= float(sy.item()) <= 0.65 + 1e-6

    # 2. MuJoCo convention: camera at [0, 0, 1.5] looking straight down -Z
    # columns = [right (+X), up (+Y), -forward (+Z)] = Identity
    sw_mj = CalibratedSoftWrist(
        crop_radius_m=0.14,
        out_size=(48, 48),
        mujoco_cam_pos=[0.0, 0.0, 1.5],
        mujoco_cam_xmat=np.eye(3, dtype=np.float32),
        mujoco_fovy_deg=52.0,
    )
    ee_mj = torch.tensor([[0.0, 0.0, 0.5], [0.05, -0.05, 0.5], [-0.05, 0.02, 0.6]], dtype=torch.float32)
    crop_mj = sw_mj(img, ee_mj)
    assert crop_mj.shape == (B, 3, 48, 48)
    assert torch.isfinite(crop_mj).all()
    cx_m, cy_m, _, _ = sw_mj.project(ee_mj[:1], (96, 128))
    assert abs(float(cx_m.item())) < 1e-5
    assert abs(float(cy_m.item())) < 1e-5


@pytest.mark.parametrize("num_hands", [1, 2])
def test_spatial_foveator_and_frozen_backbone_grad_flow(num_hands: int) -> None:
    torch.manual_seed(42)
    B, state_dim = 4, 14
    img = torch.randn(B, 3, 64, 64)
    state = torch.randn(B, state_dim)

    fov = SpatialFoveator(state_dim=state_dim, num_hands=num_hands, out_size=(32, 32))
    backbone = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.GELU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )
    for p in backbone.parameters():
        p.requires_grad_(False)

    crops = fov(img, state)
    if num_hands == 1:
        assert crops.shape == (B, 3, 32, 32)
        feat = frozen_backbone_forward(backbone, crops)
    else:
        assert crops.shape == (B, 2, 3, 32, 32)
        feat = frozen_backbone_forward(backbone, crops[:, 0]) + frozen_backbone_forward(backbone, crops[:, 1])

    loss = feat.pow(2).mean()
    loss.backward()

    # Frozen backbone weights MUST receive zero gradients (None)
    for p in backbone.parameters():
        assert p.grad is None

    # SpatialFoveator MLP weights MUST receive non-zero spatial gradients
    foveator_grad_norm = sum(p.grad.abs().sum().item() for p in fov.parameters() if p.grad is not None)
    assert foveator_grad_norm > 0.0


def test_causal_modality_regularizer_train_vs_eval() -> None:
    torch.manual_seed(7)
    reg = CausalModalityRegularizer(dropout_p=0.5, noise_std=0.2, lag_p=0.5)
    x = torch.randn(16, 5, 6)
    mask = torch.ones(16, dtype=torch.float32)

    reg.train()
    x_tr, m_tr = reg(x, mask)
    assert x_tr.shape == x.shape
    assert m_tr is not None and m_tr.shape == mask.shape
    assert not torch.allclose(x_tr, x)
    # Some samples dropped to exact zero
    dropped = (x_tr.abs().sum(dim=(1, 2)) == 0).sum().item()
    assert 0 < dropped < 16

    reg.eval()
    x_ev, m_ev = reg(x, mask)
    assert torch.equal(x_ev, x)
    assert m_ev is not None and torch.equal(m_ev, mask)


def test_equifuse_wrapper_5line_zero_leakage_and_deploy() -> None:
    torch.manual_seed(123)
    B, state_dim, latent_dim = 4, 14, 64
    ef = EquiFuseWrapper(
        EquiFuseConfig(
            state_dim=state_dim,
            foveator="learned_2h",
            out_size=(32, 32),
            aux_wrench_dim=6,
            aux_finger_dim=12,
            latent_dim=latent_dim,
            strip_aux_inputs_from_batch=True,
        )
    )

    batch = {
        "observation.images.top": torch.randn(B, 3, 48, 48),
        "observation.state": torch.randn(B, state_dim),
        "observation.wrench": torch.randn(B, 6),
        "observation.finger_state": torch.randn(B, 12),
    }

    ef.train()
    aug = ef.augment_batch(batch)
    # 2-hand virtual wrist views synthesized
    assert aug["observation.images.soft_wrist"].shape == (B, 3, 32, 32)
    assert aug["observation.images.soft_wrist_right"].shape == (B, 3, 32, 32)
    # Raw wrench & finger keys stripped from policy-visible batch to guarantee zero leakage
    assert "observation.wrench" not in aug
    assert "observation.finger_state" not in aug

    latent = torch.randn(B, latent_dim, requires_grad=True)
    aux_loss = ef.aux_loss(latent, aug)
    assert aux_loss.ndim == 0 and aux_loss.item() > 0.0
    aux_loss.backward()
    assert latent.grad is not None and latent.grad.abs().sum().item() > 0.0

    # Zero-hardware eval inference: NO wrench/finger keys in batch!
    ef.eval()
    deploy_batch = {
        "observation.images.top": torch.randn(2, 3, 48, 48),
        "observation.state": torch.randn(2, state_dim),
    }
    deploy_aug = ef.augment_batch(deploy_batch)
    assert deploy_aug["observation.images.soft_wrist"].shape == (2, 3, 32, 32)
    zero_aux = ef.aux_loss(torch.randn(2, latent_dim), deploy_aug)
    assert zero_aux.item() == 0.0


def test_auditor_arrays_npz_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rng = np.random.default_rng(1)
    ee_list, wr_list, hd_list = [], [], []
    for i in range(6):
        T = 70
        ee = np.zeros((T, 3), dtype=np.float64)
        wr = rng.normal(0.0, 0.03, size=(T, 6))
        hd = rng.normal(0.0, 0.02, size=(T, 6))
        for t in range(30, T):
            a = min(1.0, (t - 30) / 18.0)
            ee[t] = np.array([0.20 * a, 0.12 * a, 0.05 * math.sin(math.pi * a)])
        wr[26:48] += rng.normal(0.0, 0.5, size=(22, 6))
        hd[24:45] += rng.normal(0.0, 0.4, size=(21, 6))
        ee_list.append(ee)
        wr_list.append(wr)
        hd_list.append(hd)
        np.savez(tmp_path / f"ep_{i:02d}.npz", ee_pos=ee, wrench=wr, head=hd)

    rep_arr = audit_episodes_arrays(
        ee_list,
        dataset_name="unit_test_arr",
        hz=10.0,
        has_physical_wrist_cam=False,
        has_camera_calibration=True,
        head_signals=hd_list,
        wrench_signals=wr_list,
    )
    assert isinstance(rep_arr, AuditReport)
    assert rep_arr.wrench_shortcut_auc is not None and rep_arr.wrench_shortcut_auc > 0.70
    assert rep_arr.head_motion_auc is not None and rep_arr.head_motion_auc > 0.70
    assert "EquiFuse-Zero" in rep_arr.recommended_recipe
    assert "dataclue.app" in rep_arr.to_markdown()

    rep_dir = audit_dataset(tmp_path, hz=10.0, has_physical_wrist_cam=False, has_camera_calibration=True)
    assert rep_dir.n_episodes == 6
    assert rep_dir.recommended_config["foveator"] == "calibrated"

    # CLI --demo Markdown and --json
    auditor_main(["--demo"])
    md_out = capsys.readouterr().out
    assert "EquiFuse Stage 0 Embodied Data Audit" in md_out
    assert "dataclue.app" in md_out

    auditor_main(["--demo", "--json"])
    json_out = json.loads(capsys.readouterr().out)
    assert json_out["dataset_name"] == "demo_fixed_camera_robot"
    assert json_out["recommended_config"]["foveator"] == "calibrated"


def test_v2_geometry_preserving_photometric_aug() -> None:
    from equifuse import GeometryPreservingPhotometricAug

    torch.manual_seed(0)
    aug = GeometryPreservingPhotometricAug(p_rgb_perm=0.5, p_cutout=0.5)
    img = torch.rand(4, 3, 32, 32)

    # Train mode modifies pixel intensities while preserving shape and [0, 1] bounds
    aug.train()
    out_train = aug(img)
    assert out_train.shape == img.shape
    assert float(out_train.min()) >= 0.0 and float(out_train.max()) <= 1.0
    assert not torch.allclose(out_train, img)

    # Eval mode is exact identity
    aug.eval()
    out_eval = aug(img)
    assert torch.equal(out_eval, img)

    # Wrapper integration with photometric_aug=True
    ef = EquiFuseWrapper(
        EquiFuseConfig(state_dim=8, foveator="learned_1h", out_size=(24, 24), photometric_aug=True)
    )
    ef.train()
    batch = {
        "observation.images.top": torch.rand(2, 3, 32, 32),
        "observation.state": torch.randn(2, 8),
    }
    res = ef.augment_batch(batch)
    assert res["observation.images.soft_wrist"].shape == (2, 3, 24, 24)
    assert not torch.allclose(res["observation.images.top"], batch["observation.images.top"])


def test_paper10_stage0_quality_scorer_and_curation() -> None:
    from equifuse import EpisodeQualityScore, curate_episodes_by_quality, score_episode_motion

    T = 60
    # Episode 0: purely static (0 cm displacement)
    ep_static = np.zeros((T, 2, 3), dtype=np.float64)
    # Episode 1: active large reaches (>= 15 cm per 1.6 s)
    t = np.linspace(0.0, 1.0, T)[:, None]
    ep_active = np.stack([np.hstack([0.6 * t, 0.2 * t, np.zeros_like(t)]), np.hstack([-0.5 * t, 0.3 * t, np.zeros_like(t)])], axis=1)
    # Episode 2: moderate motion
    ep_mid = 0.25 * ep_active

    s_stat = score_episode_motion(ep_static, episode_idx=0)
    s_act = score_episode_motion(ep_active, episode_idx=1)
    assert isinstance(s_stat, EpisodeQualityScore)
    assert s_stat.static_frac == 1.0 and s_stat.large_frac == 0.0
    assert abs(s_stat.quality_score - (-0.75)) < 1e-6
    assert s_act.large_frac > 0.9 and s_act.static_frac == 0.0
    assert s_act.quality_score > s_stat.quality_score

    curated = curate_episodes_by_quality([ep_static, ep_active, ep_mid, ep_static], top_fraction=0.25)
    assert curated["selected_indices"] == [1]
    assert curated["selected_large_frac"] > curated["raw_large_frac"]
    assert curated["selected_static_frac"] < curated["raw_static_frac"]


def test_v3_live_pose_moving_camera_soft_wrist() -> None:
    """Paper 11 (Active EquiFuse): verify batched dynamic moving-camera pose overrides."""
    B = 2
    img = torch.randn(B, 3, 96, 128)

    # 1. MuJoCo moving head camera: camera slides +0.20 m along X on batch item 1 while EE also shifts +0.20 m -> identical center cx=0!
    sw_mj = CalibratedSoftWrist(
        crop_radius_m=0.14,
        out_size=(48, 48),
        mujoco_cam_pos=[0.0, 0.0, 1.5],
        mujoco_cam_xmat=np.eye(3, dtype=np.float32),
        mujoco_fovy_deg=54.0,
    )
    ee = torch.tensor([[0.0, 0.0, 0.5], [0.20, -0.10, 0.5]], dtype=torch.float32)
    cam_pos = torch.tensor([[0.0, 0.0, 1.5], [0.20, -0.10, 1.5]], dtype=torch.float32)
    cam_xmat = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(B, 1, 1)
    cx, cy, _, _ = sw_mj.project(ee, (96, 128), cam_pos=cam_pos, cam_xmat=cam_xmat)
    assert torch.allclose(cx, torch.zeros(B), atol=1e-5)
    assert torch.allclose(cy, torch.zeros(B), atol=1e-5)
    crop_mj = sw_mj(img, ee, cam_pos=cam_pos, cam_xmat=cam_xmat)
    assert crop_mj.shape == (B, 3, 48, 48) and torch.isfinite(crop_mj).all()

    # 2. Pinhole moving camera: batched T_cam_world (B, 4, 4)
    K = [[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]]
    T0 = torch.eye(4, dtype=torch.float32)
    T1 = torch.eye(4, dtype=torch.float32)
    T1[0, 3] = -0.25  # camera translated +0.25 m in world X -> t_cw_x = -0.25
    T_batch = torch.stack([T0, T1], dim=0)
    ee_pin = torch.tensor([[0.0, 0.0, 1.0], [0.25, 0.0, 1.0]], dtype=torch.float32)
    sw_pin = CalibratedSoftWrist(crop_radius_m=0.14, out_size=(48, 48), intrinsics_K=K, T_cam_world=T0.numpy(), raw_hw=(480, 640))
    cx_p, cy_p, _, _ = sw_pin.project(ee_pin, (96, 128), T_cam_world=T_batch)
    assert torch.allclose(cx_p, torch.zeros(B), atol=1e-5)
    assert torch.allclose(cy_p, torch.zeros(B), atol=1e-5)
    crop_pin = sw_pin(img, ee_pin, T_cam_world=T_batch)
    assert crop_pin.shape == (B, 3, 48, 48) and torch.isfinite(crop_pin).all()


