# `equifuse` — Software Eye-in-Hand & Zero-Hardware Causal Duality for Robotic Manipulation

[![CI](https://github.com/OpenFindings/equifuse/actions/workflows/ci.yml/badge.svg)](https://github.com/OpenFindings/equifuse/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-brightgreen.svg)](pyproject.toml)
[![Paper 8: OpenFindings](https://img.shields.io/badge/Paper%208-or%3A2026%3Addb2ff7c-orange.svg)](https://openfindings.org/papers/or:2026:ddb2ff7c)
[![Powered by dataclue.app](https://img.shields.io/badge/Datasets%20%26%20SDK-dataclue.app-purple.svg)](https://dataclue.app)

> **Beat physical moving wrist cameras & 6-axis force/torque sensors with ZERO extra hardware at deployment — in 5 lines of PyTorch.**

Backed by an **8-study, 5-dataset, 1,050-rollout empirical program** ([Paper 8: EquiFuse (`or:2026:ddb2ff7c`)](https://openfindings.org/papers/or:2026:ddb2ff7c) | [8-Study Flagship Monograph (`or:2026:898944d5`)](https://openfindings.org/papers/or:2026:898944d5)) by **Ada Mao ([dataclue.app](https://dataclue.app))** & **Google Gemini4 Neon**.

![EquiFuse-Zero Live MuJoCo Demo — Software Eye-in-Hand & Wrench Aux-Only](assets/equifuse_demo.gif)

*Live MuJoCo 4.1 physics demonstration of `equifuse.CalibratedSoftWrist` (exact 3D FK -> 2D pinhole Software Eye-in-Hand crop from a single fixed camera) and `Wrench Aux-Only` contact-force supervision alongside verified 1,050-rollout frozen-`dinov2_vits14` closed-loop benchmark results.*

---

## Headline Results (`C8: EquiFuse-Zero`, Frozen `dinov2_vits14`)

![EquiFuse-Zero 15-Model Closed-Loop Leaderboard](assets/fig_equifuse_leaderboard.png)

Across **15 models (1,050 paired closed-loop MuJoCo rollouts)** plus **real humanoid/dexterous benchmarks** (`AgiBotWorld2026 G2` & `EgoSteer-RealWorld`):

| Model / Recipe | Extra Wrist Cam? | Test-Time Force/Fingers? | Closed-Loop ID Success | Closed-Loop OOD Success | Lift-to-Place Conversion | Combined Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `S0`: Fixed Chest RGB | 0 | 0 | 40.0% | 0.0% | 100% / 0% | 20.0% |
| `S3`: Chest + Raw 0.5 s Fingers *(Shortcut Collapse)* | 0 | Yes | 3.3% | 0.0% | 33% / 0% | 1.7% |
| `S4`: Chest + Raw Wrench *(Shortcut Collapse)* | 0 | Yes | 26.7% | 2.5% | 50% / 100% | 14.6% |
| `S5`: Chest + **Physical Moving Wrist Camera** | **1 physical** | 0 | 86.7% | 17.5% | 92.9% / 87.5% | 52.1% |
| `C6`: Fixed Chest + **Wrench Aux-Only** *(Causal Duality)* | 0 | **0 (train-only)** | 86.7% | 15.0% | 92.9% / 75.0% | 50.8% |
| `C1`: Fixed Chest + **Calibrated Soft-Wrist** | 0 | 0 | 83.3% | **25.0%** | 100% / 76.9% | 54.2% |
| **`C8`: EquiFuse-Zero (Soft-Wrist + Wrench Aux-Only)** | **0** | **0 (train-only)** | **96.7%** *(29/30)* | **22.5%** *(9/40)* | **100% / 100% (0 drops!)** | **59.6% (#1)** |

Real-robot verification (frozen `dinov2_vits14`):
- **AgiBotWorld2026 G2 (real bimanual humanoid, 303 episodes):** Uncalibrated `SpatialFoveator (2-Hand)` (`DINO A1`) achieves **`+5.97 pp*` higher OOD `gain_vs_hold`** than physical dual wrist cameras with **zero wrist hardware**.
- **EgoSteer-RealWorld (real dexterous 5-finger hands, 300 episodes):** `AuxModalityHead` (`DINO E3`) lifts OOD `gain_vs_hold` from `-1.19%` (raw finger shortcut collapse) to **`+20.23%`** (`+21.42 pp*`) with **zero test-time finger sensors**.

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
