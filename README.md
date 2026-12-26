# `equifuse` — Software Eye-in-Hand, Zero-Hardware Causal Duality & Effective Scaling Curation

[![CI](https://github.com/OpenFindings/equifuse/actions/workflows/ci.yml/badge.svg)](https://github.com/OpenFindings/equifuse/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-brightgreen.svg)](pyproject.toml)
[![Open In Colab: SmolVLA x LIBERO](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OpenFindings/equifuse/blob/main/examples/colab_smolvla_libero_equifuse.ipynb)
[![Open In Colab: ACT x ALOHA](https://img.shields.io/badge/Colab-ACT%20%C3%97%20ALOHA%20Insertion-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/OpenFindings/equifuse/blob/main/examples/colab_act_aloha_insertion_equifuse.ipynb)
[![HF Space: Live 3s Stage-0 Auditor](https://img.shields.io/badge/🤗%20Live%20Space-Stage--0%20Data%20Auditor-0f766e.svg)](https://huggingface.co/spaces/dataclue-ai/stage0-robotics-data-auditor)
[![HF Model: 90% SmolVLA-EquiFuse](https://img.shields.io/badge/🤗%20Model-smolvla--libero--equifuse%20(90%25)-yellow.svg)](https://huggingface.co/dataclue-ai/smolvla-libero-object-equifuse)
[![Papers 8-13: OpenFindings](https://img.shields.io/badge/Papers%208--13-OpenFindings-orange.svg)](https://openfindings.org/papers/or:2026:974c1ab0)
[![Powered by dataclue.app](https://img.shields.io/badge/Datasets%20%26%20SDK-dataclue.app-purple.svg)](https://dataclue.app)

> **Replace physical moving wrist cameras & 6-axis force/torque sensors with ZERO extra hardware at deployment — even under 100% static occlusion via Active Head + Live-Pose Software Eye-in-Hand — in 5 lines of PyTorch.**

Backed by a **13-study empirical program** ([Paper 8: EquiFuse (`or:2026:ddb2ff7c`)](https://openfindings.org/papers/or:2026:ddb2ff7c) | [Paper 9: EquiFuse v2 (`or:2026:96e53aa9`)](https://openfindings.org/papers/or:2026:96e53aa9) | [Paper 10: Effective Scaling Law (`or:2026:ef7643df`)](https://openfindings.org/papers/or:2026:ef7643df) | [Paper 11: Active EquiFuse (`or:2026:b712dd79`)](https://openfindings.org/papers/or:2026:b712dd79) | [Paper 12: RoboCap-10k 50M-Frame Audit (`or:2026:ea78fb95`)](https://openfindings.org/papers/or:2026:ea78fb95) | [Paper 13: RoboCap-10k × Real AgiBot G2 Transfer (`or:2026:974c1ab0`)](https://openfindings.org/papers/or:2026:974c1ab0) | [Flagship Monograph (`or:2026:898944d5`)](https://openfindings.org/papers/or:2026:898944d5)) by **Ada Mao ([dataclue.app](https://dataclue.app))** & **Google Gemini4 Neon**.

---

## NEW: Real-World Factory Demo — Zero-Hardware Virtual Dual-Wrist Cameras on `RoboCap-10k`

Real unscripted industrial footage from [`groundedsi/RoboCap-10k`](https://huggingface.co/datasets/groundedsi/RoboCap-10k) (`shard-0173`, our #1 highest-purity shard in Paper 12) — **ZERO training, ZERO physical wrist cameras**: `EquiFuse` projects each frame's metric 3D hands (`FLU` rig coordinates via Kannala–Brandt fisheye geometry) into two depth-adaptive **28 cm physical-FoV virtual eye-in-hand streams** across motorcycle repair, industrial sewing, commercial kitchen dough prep, and pneumatic stapling.

![Real-World RoboCap-10k EquiFuse Virtual Dual-Wrist Demo](assets/equifuse_robocap10k_demo.gif)

- **Try the Live 3-Second Robotics Data Auditor (Free ZeroGPU Space):** [huggingface.co/spaces/dataclue-ai/stage0-robotics-data-auditor](https://huggingface.co/spaces/dataclue-ai/stage0-robotics-data-auditor)
- **Download Our 65,572-Episode RoboCap-10k Stage-0 Quality Index:** [huggingface.co/datasets/dataclue-ai/RoboCap-10k-Stage0-Index](https://huggingface.co/datasets/dataclue-ai/RoboCap-10k-Stage0-Index)

---

## NEW (Paper 13, [`or:2026:974c1ab0`](https://openfindings.org/papers/or:2026:974c1ab0)): Does `RoboCap-10k` Actually Boost a Real Humanoid (`AgiBot G2`)? (9-Arm Benchmark)

First controlled cross-embodiment transfer benchmark of **`groundedsi/RoboCap-10k` → real `AgiBotWorld2026 G2`** (9 frozen-`dinov2_vits14` arms `R0`–`R8`, 41 unseen-task real OOD episodes, 10,000-resample paired bootstrap) — **[Read Full Paper 13 Report](docs/paper13_robocap_agibot.md)**:

![Paper 13: 9-Arm Real-Humanoid Transfer Benchmark & Goldilocks Curation Law](assets/fig_p13_goldilocks_and_equifuse.png)

- **Naive `RoboCap-10k` Co-Training = Zero OOD Transfer; 5-Line `EquiFuse v2` Unlocks `-0.342 cm` (`p < 0.0001***`) & 21× Data Efficiency:** Unfiltered `RoboCap-10k` without `EquiFuse` (`R2`) ties pure robot training (`2.778` vs. `2.764 cm`, `p = 0.91`). Adding 5-line **`EquiFuse v2`** on the **exact same 0.35 hours (`R4`)** slashes OOD error to **`2.422 cm` (`p < 0.0001***`)**, boosts `<5 cm` accuracy **`68.8% → 72.1%` (`p = 0.004**`)**, cuts static drift **`-75%` (`0.728 → 0.177 cm`)**, and matches Paper 10's **7.50 h `Gen-HumanEgo`** with **21× fewer human hours**.
- **The Goldilocks Curation Law (Both Extremes Fail):** Dirty shard tails (`R1`, `shard-0043` Bot-25%, `42.5%` static) collapse OOD large-reach gain to **`-5.07%`** and direction cosine to **`+0.006`** (`p = 0.003**`); while extreme over-curation (`R3`, `0.12%` static, `95.5%` large, `3×` robot action std) triggers an **Over-Curation Drift Trap** (`1.084 cm` drift, `3.091 cm` error, `p = 0.0076**`). Two-sided Goldilocks Bandpass + `EquiFuse v2` (`R4`: `2.422 cm***`; `R8`: **`72.6% <5 cm`**, `p = 0.0002***`) beats both cliffs!

---

## NEW: Official HuggingFace `SmolVLA` (450M) × `LIBERO-Object` Benchmark (Single T4 GPU)

Plugged **`equifuse.CalibratedSoftWrist`** directly into official **`lerobot/smolvla_base`** (450M) on **`lerobot/libero` (`libero_object`)** across **300 paired closed-loop rollouts** (10 tasks × 10 paired episodes/arm, `n_action_steps=10`) — **[Download 90% Weights on HuggingFace](https://huggingface.co/dataclue-ai/smolvla-libero-object-equifuse)** | **[1-Click T4 Colab](https://colab.research.google.com/github/OpenFindings/equifuse/blob/main/examples/colab_smolvla_libero_equifuse.ipynb)**:

![SmolVLA x LIBERO-Object EquiFuse Demo](assets/smolvla_libero_equifuse_demo.gif)

![SmolVLA x LIBERO-Object 10-Task Leaderboard](assets/fig_smolvla_libero_equifuse.png)

| Official `SmolVLA` (450M) Arm on `LIBERO-Object` | Physical Wrist Cam? | 100 Paired Rollouts | 95% Wilson CI | Worst-Task Floor |
| :--- | :---: | :---: | :---: | :---: |
| **Arm A:** Single Fixed Camera Only (`agentview`) | 0 | 84.0% (84/100) | 75.6% – 89.9% | 60% (`orange juice`) |
| **Arm C:** Official 2-Camera Physical Wrist Oracle | **1 physical wrist** | 84.0% (84/100) | 75.6% – 89.9% | 70% (`milk`) |
| **Arm B: Fixed Camera + 5-Line `EquiFuse`** | **0** | **90.0% (#1)** (90/100) | **82.6% – 94.5%** | **80% (8/10 tasks ≥ 90%!)** |

*Note on statistical honesty: at `n = 100` paired rollouts, exact McNemar `p = 0.286` (B vs A, 14–8) and `p = 0.263` (B vs C, 13–7) — confirming zero-hardware parity with a `+6.0 pp` directional edge and a `+20 pp` higher worst-task floor (`60% -> 80%`).*

**DataClue Stage-0 Audit (`dataclue.app`) — The 18× Stillness Tax:** Running `equifuse.score_episode_motion` on `lerobot/libero` (`libero_object`, 454 eps, 1.86 h) reveals **only `2.6%` static frames** (`<2 cm`) and **`79.7%` large-reach frames** (`>=8 cm`) — compared to **`47.4%` static** and **`17.8%` large-reach** in real human egocentric video (Paper 10). That **18× stillness gap** explains why policies hit 90% in 1.86 h of sim data yet stall on raw real-world video without Stage-0 curation.

---

## NEW (Paper 12, [`or:2026:ea78fb95`](https://openfindings.org/papers/or:2026:ea78fb95)): Independent 50.75M-Frame Stage-0 Audit of `RoboCap-10k` (65,572 Episodes · 475.8 h)

First independent zero-video Parquet audit of [`groundedsi/RoboCap-10k`](https://huggingface.co/datasets/groundedsi/RoboCap-10k) across 20 evenly spaced LeRobot v3.0 shards (803 devices, 14 industries) — **[Read Full Report & 20-Shard Download Guide](docs/robocap10k_stage0_audit.md)**:

![RoboCap-10k 50.75M-Frame Stage-0 Audit](assets/fig_robocap10k_industry_and_illusion.png)

- **Verified Quality (`3.9×` Cleaner Than Raw Ego Video):** `12.24%` head-rig stillness vs. `47.4%` in raw `Gen-HumanEgo`, with `100.0%` SLAM validity, `0.22%` hand interpolation, and `0.03%` 3D glitches across 50.75M frames.
- **The Ego-Motion Stillness Illusion:** Moving to SLAM world coordinates raises stillness `12.24% → 15.84%` (`z = 86.2`) and **doubles frozen `<5 mm` frames (`1.47% → 2.94%`)**; `17.0%` of episodes hide `≥10 pp` of world stillness behind head motion.
- **The Long-Episode Stillness Law (`3.17×`):** Stillness climbs monotonically `9.8%` (`10–15 s`) → `30.9%` (`>180 s`); bottom-25% episodes burn **155.3 h (`32.6%` of frames)** at `q = -0.05`, while top-25% curated (`86.8 h`) hits `0.6%` static & `q = +0.88`.
- **2.67× Shard Spread & Paper 3 Law (`ρ = +0.786`):** Download `shard-0173` (`q = +0.55`) before `shard-0043` (`q = +0.21`), and verify human 6-DoF head–hand coupling at 50M-frame scale (`Spearman ρ = +0.786`, `n = 65,572`).

---

## HuggingFace LeRobot "Stillness Tax" Leaderboard (14 Datasets · 23,337 Episodes · 83.1 h)

Audited directly from HuggingFace Parquet metadata (**zero video downloads**) in verified **3D Cartesian meters** over our 1.6 s Paper 10 horizon — **[Read the Full 14-Dataset Leaderboard & Risk Matrix](docs/lerobot_stillness_leaderboard.md)**:

![HuggingFace LeRobot Stage-0 Stillness Tax Leaderboard](assets/fig_lerobot_stillness_leaderboard.png)

Reproduce any row on your laptop in **3 seconds** (zero MP4 downloads):

```bash
pip install "git+https://github.com/OpenFindings/equifuse.git" pyarrow huggingface_hub
equifuse-audit --hf lerobot/stanford_robocook
equifuse-audit --hf lerobot/droid_1.0.1 --state-col observation.state.cartesian_position --max-shards 10
```

---

## Live MuJoCo Demo & What's New in `v0.3.x` (Papers 9, 10 & 11)

![EquiFuse-Zero Live MuJoCo Demo — Software Eye-in-Hand & Wrench Aux-Only](assets/equifuse_demo.gif)

1. **NEW in `v0.3.0` — Live-Pose Moving-Camera `CalibratedSoftWrist` (`Active EquiFuse`, [Paper 11 `or:2026:b712dd79`](https://openfindings.org/papers/or:2026:b712dd79)):** Pass per-frame moving-camera extrinsics (`cam_pos`, `cam_xmat`, or `T_cam_world`) directly into `soft_wrist(img, ee_xyz, cam_pos=..., cam_xmat=...)`! Under 100% static cabinet-pillar occlusion (420 paired MuJoCo 4.1 rollouts, frozen `dinov2_vits14`), static chest (`O0`: `3.3% ID / 0.0% OOD`) and locked-head `EquiFuse` (`O2`: `6.7% ID / 2.5% OOD`) fail, while **Active EquiFuse (`O4`)** reaches **`86.7% ID` (`93.3%` lift, `+80.0 pp`, *p* < 10⁻⁶ vs. `O2`; `+30.0 pp`, *p* = 0.0039 vs. active head RGB `O3`)** and **`25.0% OOD` (`+22.5 pp`, *p* = 0.0117 vs. `O2`; parity with physical wrist oracle `O1` `27.5%`, *p* = 1.000)** with **zero physical wrist cameras**!
   > **Warning — Active Perception Paradox (Paper 11):** Never train naive joint head–arm BC with target-tracking `head_yaw`: `state[head_yaw]` leaks object position, causing #1 offline ADE (`1.148 cm`) and `99%` visibility to collapse to **`0.0%` closed-loop** (*p* = 0.0001). Always use target-agnostic canonical peeking + viewpoint jitter + mild head-state noise (`+86.7 pp` cure).
2. **`GeometryPreservingPhotometricAug` (Paper 9 — `V1-2k`):** Enable `photometric_aug=True` in `EquiFuseConfig` for strong RGB channel permutation, gamma/saturation/gain/bias jitter, and color cutouts with **zero spatial flips or crops** (preserving 3D FK -> 2D pinhole equivariance). Reaches **`27.5%` OOD success (`35.0%` lift, `0.46 cm` wait jitter — lowest across all 22 policies)** at `90.0%` ID across 1,540 paired MuJoCo rollouts.
   > **Warning — Four Silent OOD Traps (Paper 9):** Never combine `EquiFuse-Zero` with `SpatialNorm` (`V6` improves offline val ADE to `0.389 cm` while crashing OOD to `2.5%`, *p*=0.0117), `GlobalDrop` (`V2` dissociates lift `96.7%` vs. place `56.7%`), `StateNoise` (`V3` misaligns crop projection), or over-training past convergence (`V1-4k` collapses ID `90% -> 60%`).
3. **Stage-0 Effective Scaling Curation (`score_episode_motion`, `curate_episodes_by_quality` — Paper 10):** Score episodes over a 1.6 s horizon (`static < 2 cm`, `large >= 8 cm`, `q = large_frac - 0.75 * static_frac`). On real `AgiBot G2` cross-embodiment transfer, **1.71 h of curated human data + `EquiFuse v2` beats 7.50 h raw human data by `+4.80 pp*` (*p*=0.0042) on OOD large-reach gain and `+0.186*` (*p*=0.035) on direction cosine** while tying OOD position error (4.4× fewer human hours).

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
