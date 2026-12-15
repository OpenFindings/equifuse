# HuggingFace LeRobot Stage-0 "Stillness Tax" Leaderboard (23,337 Episodes · 3.62M Frames · 83.1 h)

> **How much of your VLA / ACT / Diffusion Policy GPU budget is spent learning to stand still?**
> Audited directly from HuggingFace Parquet metadata (**zero video downloads**) using `equifuse-audit --hf` ([Paper 10 Effective Scaling Law `or:2026:ef7643df`](https://openfindings.org/papers/or:2026:ef7643df)).
> Powered by **[dataclue.app](https://dataclue.app)** — curated, Stage-0 audited multi-view & force-equipped embodied datasets.

![HuggingFace LeRobot Stage-0 Stillness Tax Leaderboard](../assets/fig_lerobot_stillness_leaderboard.png)

## 1. Unified Physical Protocol (Zero Unit Mixing)

Every dataset in the primary leaderboard below exposes **verified 3D Cartesian End-Effector position `(x, y, z)` in meters** (checked individually via workspace bounds and `meta/info.json`; joint-space datasets are **never** mixed with meter-scale datasets).

Over a standardized **1.6 s prediction horizon** (exact Paper 1–10 protocol, sampled at ~5 Hz):
- **Dead / Frozen (`< 5 mm`):** Pure idle pauses, teleop start/end dead-time, or complete stalls.
- **Static (`< 2 cm`):** Total Stillness Tax (`Dead < 5 mm` + `Near-Static 0.5–2 cm`), where a trivial `hold` baseline dominates MSE.
- **Active Large Reach (`>= 8 cm`):** High-signal gross transport & reaching frames.
- **Stage-0 Quality Score (`q`):** `q = large_frac - 0.75 * static_frac` (Paper 10 Effective Scaling Law).
- **Physical Wrist Camera (`Wrist Cam?`):** From `meta/info.json` (`observation.images.*`). Datasets without a physical wrist camera hit fixed-camera OOD ceilings unless paired with **`EquiFuse` Software Eye-in-Hand** (`pip install git+https://github.com/OpenFindings/equifuse.git`).

---

## 2. Complete 14-Dataset HuggingFace LeRobot Leaderboard (Ranked by Stillness Tax)

| Rank | HuggingFace LeRobot Dataset | Domain | Audited Eps (Hours) | Wrist Cam? | Dead `<5 mm` | **Static `<2 cm`** | **Large `>=8 cm`** | **Raw `q`** | **Eps `>=30%` Static** | **Top-25% Curated `q`** |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | [`lerobot/stanford_robocook`](https://huggingface.co/datasets/lerobot/stanford_robocook) | Real Deformable | 2,460 (6.28 h) | **NO** | **52.4%** | **63.1%** | 7.4% | **-0.399** | 82.4% | -0.029 |
| 2 | [`lerobot/cmu_stretch`](https://huggingface.co/datasets/lerobot/cmu_stretch) | Real Mobile | 135 (1.39 h) | **NO** | **41.5%** | **52.7%** | 9.2% | **-0.303** | 100.0% | -0.189 |
| *Ref* | *`Gen-HumanEgo` Raw (Paper 10)* | *Real Human Video* | *185 (7.50 h)* | ***NO*** | *—* | ***47.4%*** | *17.8%* | ***-0.178*** | *—* | ***+0.304*** |
| 3 | [`lerobot/stanford_kuka_multimodal_dataset`](https://huggingface.co/datasets/lerobot/stanford_kuka_multimodal_dataset) | Real Peg Insertion | 3,000 (2.08 h) | **NO** | 7.1% | **26.6%** | 7.4% | **-0.125** | 31.5% | **+0.288** |
| *Ref* | *`lerobot/aloha_sim_insertion_human` (MuJoCo FK)* | *Sim Bimanual* | *50 (0.14 h)* | ***NO*** | *—* | *23.2%* | *39.1%* | *+0.217* | *—* | *—* |
| 4 | [`lerobot/berkeley_autolab_ur5`](https://huggingface.co/datasets/lerobot/berkeley_autolab_ur5) | Real Tabletop | 1,000 (5.44 h) | Yes | **13.6%** | **20.7%** | 49.7% | +0.342 | 15.3% | **+0.894** |
| 5 | [`lerobot/austin_buds_dataset`](https://huggingface.co/datasets/lerobot/austin_buds_dataset) | Real Kitchen | 50 (1.90 h) | Yes | 6.1% | **19.2%** | 35.1% | +0.207 | 0.0% | +0.274 |
| 6 | [`lerobot/droid_1.0.1`](https://huggingface.co/datasets/lerobot/droid_1.0.1) *(10/156 stratified shards)* | Real Multi-Lab | **8,079 (43.60 h)** | Yes | 3.0% | **10.8%** | 55.3% | +0.472 | **6.8%** *(~6.5k eps!)* | **+0.847** |
| 7 | [`lerobot/jaco_play`](https://huggingface.co/datasets/lerobot/jaco_play) | Real Kitchen | 1,085 (2.17 h) | Yes | 3.4% | 9.5% | 59.4% | +0.522 | 7.4% | +0.834 |
| 8 | [`lerobot/stanford_hydra_dataset`](https://huggingface.co/datasets/lerobot/stanford_hydra_dataset) | Real Long-Horizon | 570 (9.95 h) | Yes | 0.7% | 7.8% | 58.5% | +0.526 | 0.0% | +0.671 |
| 9 | [`lerobot/nyu_franka_play_dataset`](https://huggingface.co/datasets/lerobot/nyu_franka_play_dataset) *(dims 7:10)* | Real Kitchen | 456 (2.49 h) | **NO** | 3.0% | 7.0% | 74.1% | +0.689 | 2.6% | +0.870 |
| 10 | [`lerobot/berkeley_cable_routing`](https://huggingface.co/datasets/lerobot/berkeley_cable_routing) *(60/1001 shards)* | Real Deformable | 1,647 (1.22 h) | Yes | 0.3% | 5.7% | 37.2% | +0.329 | 5.2% | **+1.000** |
| 11 | [`lerobot/libero`](https://huggingface.co/datasets/lerobot/libero) *(80/377 shards)* | Sim Benchmark | 350 (1.61 h) | Yes | 0.3% | 5.1% | 67.0% | +0.631 | 2.3% | +0.849 |
| 12 | [`lerobot/taco_play`](https://huggingface.co/datasets/lerobot/taco_play) | Real Kitchen | 3,603 (4.40 h) | Yes | 0.2% | 3.7% | 63.3% | +0.606 | 2.3% | +0.951 |
| 13 | [`lerobot/utokyo_xarm_pick_and_place`](https://huggingface.co/datasets/lerobot/utokyo_xarm_pick_and_place) | Real Pick & Place | 102 (0.21 h) | Yes | 0.0% | 0.4% | 86.8% | +0.865 | 0.0% | +0.935 |
| 14 | [`lerobot/xarm_lift_medium`](https://huggingface.co/datasets/lerobot/xarm_lift_medium) | Sim Benchmark | 800 (0.37 h) | **NO** | 0.0% | **0.0%** | **99.6%** | **+0.996** | 0.0% | +1.000 |

![Stage-0 Curation Lift & Dataset Risk Matrix](../assets/fig_lerobot_curation_and_risk_matrix.png)

---

## 3. Four Takeaways for Robotics & VLA Teams

1. **The Sim-to-Real Stillness Chasm (`0.0%` vs `63.1%`):** Simulation benchmarks (`xArm Lift` `0.0%`, `LIBERO` `5.1%`) hide how idle real-world robot & human data actually is. Real datasets reach **52.7%–63.1% static frames** (`CMU Stretch`, `Stanford RoboCook`), with **41.5%–52.4% completely frozen (`<5 mm` over 1.6 s)**.
2. **Distinguish Pure Idle Waste (`<5 mm`) from Fine Contact (`0.5–2 cm`):** Not all low-displacement frames are bugs. `Stanford KUKA` peg insertion has only `7.1%` truly frozen `<5 mm` frames vs `26.6%` `<2 cm` (millimeter-scale precision contact inside a 10.5 cm workspace), whereas `Stanford RoboCook` (`52.4%` `<5 mm`), `CMU Stretch` (`41.5%` `<5 mm`), and `Berkeley UR5` (`13.6%` `<5 mm`) carry massive pure dead-time.
3. **Massive Episode-Level Curation Headroom — Even in `DROID 1.0.1`:** Across 8,079 audited `DROID 1.0.1` episodes (43.6 h), `6.8%` of episodes exceed `30%` static frames (~6,500 idle-heavy episodes across the full 95,658-episode corpus). Stage-0 Top-25% curation jumps `q` from **`+0.472 → +0.847`** on `DROID`, **`+0.342 → +0.894`** on `Berkeley UR5`, and **`-0.125 → +0.288`** on `Stanford KUKA`.
4. **The "No-Wrist-Cam + High-Stillness" Double Trap:** Five of the six highest-stillness benchmarks (`RoboCook`, `CMU Stretch`, `Gen-HumanEgo`, `Stanford KUKA`, `ALOHA Sim Insertion`) plus `NYU Franka Play` have **zero physical wrist cameras** — making them prime targets for **`EquiFuse` Software Eye-in-Hand** (`equifuse.CalibratedSoftWrist`) or calibrated multi-view datasets from **[dataclue.app](https://dataclue.app)**.

---

## 4. Reproduce Any Row in 3 Seconds (Zero Video Downloads)

```bash
pip install "git+https://github.com/OpenFindings/equifuse.git#egg=equifuse[hf]"

# Audit any 3D Cartesian HuggingFace LeRobot dataset directly from Parquet metadata:
equifuse-audit --hf lerobot/stanford_robocook
equifuse-audit --hf lerobot/berkeley_autolab_ur5
equifuse-audit --hf lerobot/droid_1.0.1 --state-col observation.state.cartesian_position --max-shards 10
equifuse-audit --hf lerobot/nyu_franka_play_dataset --xyz-slice 7:10
```

*Want a free Stage-0 audit of your private fleet/teleop corpus or custom high-purity, wrist-calibrated & force-equipped datasets? Visit **[https://dataclue.app](https://dataclue.app)** (`huimao@dataclue.app`).*
