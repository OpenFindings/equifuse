# `equifuse` — Software Eye-in-Hand, Zero-Hardware Causal Duality & Effective Scaling Curation

[![CI](https://github.com/OpenFindings/equifuse/actions/workflows/ci.yml/badge.svg)](https://github.com/OpenFindings/equifuse/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-brightgreen.svg)](pyproject.toml)
[![Papers 8-10: OpenFindings](https://img.shields.io/badge/Papers%208--10-OpenFindings-orange.svg)](https://openfindings.org/papers/or:2026:898944d5)
[![Powered by dataclue.app](https://img.shields.io/badge/Datasets%20%26%20SDK-dataclue.app-purple.svg)](https://dataclue.app)

> **Beat physical moving wrist cameras & 6-axis force/torque sensors with ZERO extra hardware at deployment — and curate effective active human hours before scaling — in 5 lines of PyTorch.**

Backed by a **10-study, 5-dataset, 1,540-rollout empirical program**:
[Paper 8: EquiFuse (`or:2026:ddb2ff7c`)](https://openfindings.org/papers/or:2026:ddb2ff7c) | [Paper 9: EquiFuse v2 & Four OOD Traps (`or:2026:96e53aa9`)](https://openfindings.org/papers/or:2026:96e53aa9) | [Paper 10: Effective Scaling Law (`or:2026:ef7643df`)](https://openfindings.org/papers/or:2026:ef7643df) | [10-Study Flagship Monograph v3 (`or:2026:898944d5`)](https://openfindings.org/papers/or:2026:898944d5) by **Ada Mao ([dataclue.app](https://dataclue.app))** & **Google Gemini4 Neon**.

![EquiFuse-Zero Live MuJoCo Demo — Software Eye-in-Hand & Wrench Aux-Only](assets/equifuse_demo.gif)

*Live MuJoCo 4.1 physics demonstration of `equifuse.CalibratedSoftWrist` (exact 3D FK -> 2D pinhole Software Eye-in-Hand crop from a single fixed camera) and `Wrench Aux-Only` contact-force supervision alongside verified closed-loop frozen-`dinov2_vits14` benchmark results.*

---

## What's New in `v0.2.0` (Papers 9 & 10)

1. **`GeometryPreservingPhotometricAug` (Paper 9 — `V1-2k`):** Enable `photometric_aug=True` in `EquiFuseConfig` for strong RGB channel permutation, gamma/saturation/gain/bias jitter, and color cutouts with **zero spatial flips or crops** (preserving 3D FK -> 2D pinhole equivariance). Reaches **`27.5%` OOD success (`35.0%` lift, `0.46 cm` wait jitter — lowest across all 22 policies)** at `90.0%` ID across 1,540 paired MuJoCo rollouts.
   > **Warning — Four Silent OOD Traps (Paper 9):** Never combine `EquiFuse-Zero` with `SpatialNorm` (`V6` improves offline val ADE to `0.389 cm` while crashing OOD to `2.5%`, *p*=0.0117), `GlobalDrop` (`V2` dissociates lift `96.7%` vs. place `56.7%`), `StateNoise` (`V3` misaligns crop projection), or over-training past convergence (`V1-4k` collapses ID `90% -> 60%`).
2. **Stage-0 Effective Scaling Curation (`score_episode_motion`, `curate_episodes_by_quality` — Paper 10):** Score episodes over a 1.6 s horizon (`static < 2 cm`, `large >= 8 cm`, `q = large_frac - 0.75 * static_frac`). On real `AgiBot G2` cross-embodiment transfer, **1.71 h of curated human data + `EquiFuse v2` beats 7.50 h raw human data by `+4.80 pp*` (*p*=0.0042) on OOD large-reach gain and `+0.186*` (*p*=0.035) on direction cosine** while tying OOD position error (4.4× fewer human hours).

---

## Headline Results (`C8: EquiFuse-Zero` & `V1-2k: EquiFuse v2`, Frozen `dinov2_vits14`)

![EquiFuse-Zero 15-Model Closed-Loop Leaderboard](assets/fig_equifuse_leaderboard.png)

Across **22 models (1,540 paired closed-loop MuJoCo rollouts)** plus **real humanoid/dexterous benchmarks** (`AgiBotWorld2026 G2` & `EgoSteer-RealWorld`):

| Model / Recipe | Extra Wrist Cam? | Test-Time Force/Fingers? | Closed-Loop ID Success | Closed-Loop OOD Success | OOD Wait Jitter | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `S0`: Fixed Chest RGB | 0 | 0 | 40.0% | 0.0% | 1.09 cm | Baseline |
| `S3`: Chest + Raw 0.5 s Fingers *(Shortcut Collapse)* | 0 | Yes | 3.3% | 0.0% | 1.02 cm | Offline #1 crashes! |
| `S4`: Chest + Raw Wrench *(Shortcut Collapse)* | 0 | Yes | 26.7% | 2.5% | 0.98 cm | Causal collapse |
| `S5`: Chest + **Physical Moving Wrist Camera** | **1 physical** | 0 | 86.7% | 17.5% | 0.56 cm | Physical reference |
| `C6`: Fixed Chest + **Wrench Aux-Only** *(Causal Duality)* | 0 | **0 (train-only)** | 86.7% | 15.0% | 0.64 cm | +60 pp* over `S4` |
| `C1`: Fixed Chest + **Calibrated Soft-Wrist** | 0 | 0 | 83.3% | 25.0% | 0.91 cm | 0 extra cams |
| **`C8`: EquiFuse-Zero (Soft-Wrist + Wrench Aux-Only)** | **0** | **0 (train-only)** | **96.7%** *(29/30)* | 22.5% *(9/40)* | 0.79 cm | **#1 ID, 0 drops!** |
| **`V1-2k`: EquiFuse v2 (`C8` + Photometric Aug)** | **0** | **0 (train-only)** | 90.0% *(27/30)* | **27.5%** *(11/40)* | **0.46 cm** | **#1 OOD & jitter!** |

Real-robot verification (frozen `dinov2_vits14`):
- **AgiBotWorld2026 G2 (real bimanual humanoid):** Uncalibrated `SpatialFoveator (2-Hand)` (`DINO A1`) achieves **`+5.97 pp*` higher OOD `gain_vs_hold`** than physical dual wrist cameras with **zero wrist hardware** (Paper 8). Stage-0 curated 1.71 h human co-training + `EquiFuse v2` (`Q5`) beats 7.50 h raw human data (`Q1`) by **`+4.80 pp*` (*p*=0.0042)** on OOD large-reach gain (Paper 10).
- **EgoSteer-RealWorld (real dexterous 5-finger hands):** `AuxModalityHead` (`DINO E3`) achieves the **first positive OOD gain in benchmark history (`+1.12%`, `+10.06 pp*` vs. `D3`, `dir 0.588*`)** with **zero test-time finger sensors**.

---

## Install

```bash
pip install "git+https://github.com/OpenFindings/equifuse.git"
```

Or clone for local development:

```bash
git clone https://github.com/OpenFindings/equifuse.git
cd equifuse
pip install -e ".[dev]"
pytest -v
```

Minimal dependencies: **`torch>=2.0`** and **`numpy>=1.23`** only.

---

## 5-Line HuggingFace `LeRobot` / PyTorch Integration

Works with ACT, Diffusion Policy, Flow Matching, or any VLA taking a batch dict (`observation.images.top`, `observation.state`, optional `observation.wrench` / `observation.finger_state`):

```python
from equifuse import EquiFuseConfig, EquiFuseWrapper, frozen_backbone_forward

# 1. Configure EquiFuse-Zero (Software Eye-in-Hand + Zero-Input Wrench Aux-Only)
ef = EquiFuseWrapper(
    EquiFuseConfig(
        state_dim=14,
        foveator="learned_1h",   # Use "calibrated" if K + T_cam_world are known, or "learned_2h" for bimanual
        aux_wrench_dim=6,        # Trained as output-only auxiliary target; stripped from inputs!
        latent_dim=256,
    )
)

# 2-5. Inside your training step (deployment needs ZERO wrench/finger keys in `batch`!):
batch = ef.augment_batch(batch)                         # Synthesizes `observation.images.soft_wrist` & strips raw wrench
action_loss, latent = my_policy.forward_with_latent(batch)
total_loss = action_loss + ef.aux_loss(latent, batch)   # Zero-input contact-physics supervision!
total_loss.backward()
```

### Calibrated Mode (`C8: EquiFuse-Zero`, OpenCV/ROS Pinhole or MuJoCo)

If your fixed head/chest camera has calibrated intrinsics `K` (3×3) and extrinsics `T_cam_world` (4×4, OpenCV convention: +X right, +Y down, +Z forward), switch to zero-parameter geometric projection:

```python
ef = EquiFuseWrapper(
    EquiFuseConfig(
        foveator="calibrated",
        crop_radius_m=0.14,
        intrinsics_K=K_3x3,
        T_cam_world=T_4x4,
        raw_hw=(480, 640),
        ee_pos_key="observation.ee_pos",  # (B, 3) world-frame end-effector XYZ from robot FK
        aux_wrench_dim=6,
        latent_dim=256,
    )
)
```

> **Important tip for frozen ViT backbones (DINOv2 / SigLIP):** When using the uncalibrated differentiable `SpatialFoveator` (`learned_1h` / `learned_2h`), pass the foveated crop through `frozen_backbone_forward(backbone, crop)` instead of `with torch.no_grad():` so backbone weights remain 100% frozen while spatial gradients flow cleanly back into the foveator MLP.

Run the complete end-to-end training + zero-hardware deployment example:

```bash
python examples/lerobot_5line_quickstart.py
```

---

## Stage 0 Embodied Data Auditor CLI (`equifuse-audit`)

Diagnose **Stillness Bias**, **Missing Wrist Equivariance**, and **Closed-Loop Causal Collapse Shortcuts** (wrench/finger ROC-AUC) **before spending GPU hours**:

```bash
# Built-in synthetic fixed-camera robot demo
equifuse-audit --demo

# Audit your own directory of .npz episodes (keys: ee_pos, optional wrench, finger, head)
equifuse-audit /path/to/episodes_npz --hz 10.0 --calibrated

# Machine-readable JSON output for CI pipelines
equifuse-audit /path/to/episodes_npz --hz 10.0 --json
```

---

## Commercial Datasets, Virtual-Wrist Retrofitting & Edge SDK (`dataclue.app`)

`equifuse` is open-source under **Apache-2.0**. For production robotics teams, **[dataclue.app](https://dataclue.app)** offers:

1. **EquiFuse-Ready Embodied Datasets**: Calibrated multi-view manipulation datasets with synchronized training-station 6-axis force/torque & tactile streams designed for zero-hardware `EquiFuse-Zero` distillation.
2. **Legacy Dataset Virtual-Wrist Retrofitting**: Turn existing fixed-camera teleop/egocentric archives into calibrated Software Eye-in-Hand datasets with automated Stage 0 causal audits.
3. **Production Edge SDK (`<2 ms` TensorRT / ONNX)**: Low-latency C++/TensorRT foveation & FK projection kernels for 50–100 Hz industrial deployment.

Contact: **Ada Mao** — [https://dataclue.app](https://dataclue.app) | `huimao@dataclue.app`

---

## Citation

```bibtex
@article{mao2026equifuse,
  title   = {EquiFuse: Software Eye-in-Hand and Input-Output Causal Duality Cure Closed-Loop Manipulation Collapse Without Extra Hardware},
  author  = {Mao, Ada and {Google Gemini4 Neon}},
  journal = {OpenFindings},
  year    = {2026},
  note    = {or:2026:ddb2ff7c; 8-Study Monograph: or:2026:898944d5}
}
```
