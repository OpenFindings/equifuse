---
license: cc-by-4.0
task_categories:
  - robotics
tags:
  - robotics
  - lerobot
  - egocentric-video
  - robocap-10k
  - data-curation
  - equifuse
  - dataclue
size_categories:
  - 10K<n<100K
---

# RoboCap-10k Stage-0 Motion & Quality Index (`65,572` Episodes · `50.75M` Frames · `475.8 h`)

> **NEW — Paper 13 Real-Humanoid Transfer Proof ([`or:2026:974c1ab0`](https://openfindings.org/papers/or:2026:974c1ab0)):** Across **9 controlled arms on real `AgiBot G2`** (41 unseen OOD tasks, 10k paired bootstrap), **0.35 h of `RoboCap-10k` + 5-line `EquiFuse v2`** slashes OOD error **`2.764 → 2.422 cm` (`p < 0.0001***`)** and cuts hallucinated static drift **`-75%`** — matching **7.50 h of `Gen-HumanEgo` with 21× fewer human hours** — while proving the **Goldilocks Curation Law**: use this index as a **bandpass filter** to drop dirty shard tails (`world_static2cm >= 0.25`, which collapse direction cosine to `0.006`) *and* avoid hyper-motion extremes (`world_static2cm < 0.01 & world_large8cm > 0.85`).

> **Don't download 127 TB blindly.** This **4.90 MB** open-source Parquet index scores **65,572 real occupational manipulation episodes** across **20 evenly spaced shards (`shard-0000`..`shard-0411`)** of [`groundedsi/RoboCap-10k`](https://huggingface.co/datasets/groundedsi/RoboCap-10k) (*arXiv:2611.26916*) in **both Head-Rig and SLAM World coordinates** using [`equifuse`](https://github.com/OpenFindings/equifuse) Stage-0 diagnostics.
>
> **Maintained by [Ada Mao (`dataclue.app`)](https://dataclue.app)** · [Paper 12 Audit (`or:2026:ea78fb95`)](https://openfindings.org/papers/or:2026:ea78fb95) · [Paper 13 Real-Humanoid Transfer (`or:2026:974c1ab0`)](https://openfindings.org/papers/or:2026:974c1ab0) · [Live 3s Auditor Space](https://huggingface.co/spaces/dataclue-ai/stage0-robotics-data-auditor) · [GitHub: `OpenFindings/equifuse`](https://github.com/OpenFindings/equifuse)

![Paper 13: Real AgiBot G2 9-Arm Benchmark & Goldilocks Curation Law](https://raw.githubusercontent.com/OpenFindings/equifuse/main/assets/fig_p13_goldilocks_and_equifuse.png)

## Headline Findings (Paper 12 Audit + Paper 13 Real-Humanoid Proof)

1. **Real-Humanoid Transfer (`21×` Efficiency, Paper 13):** Naive `RoboCap-10k` co-training without alignment gives **zero** OOD position transfer (`2.764 → 2.778 cm`, `p = 0.91`), whereas adding 5-line zero-hardware **`EquiFuse v2`** (`pip install git+https://github.com/OpenFindings/equifuse.git`) drops OOD error to **`2.422 cm` (`p < 0.0001***`)** and lifts `<5 cm` precision to **`72.1%–72.6%` (`p = 0.0002***`)**.
2. **Verified Quality (`3.9×` Cleaner Than Raw Ego Video):** `RoboCap-10k` achieves **`12.24%`** head-rig stillness (`<2 cm` over 1.6 s) vs. `47.4%` in raw `Gen-HumanEgo`, with **`100.0%` SLAM validity**, **`0.22%` hand interpolation**, and only **`0.03%` 3D wrist glitches (`>2.4 m/s`)**.
3. **The Ego-Motion Stillness Illusion:** Removing head rotation via SLAM world coordinates raises stillness from **`12.24% → 15.84%`** (`+3.60 pp`, `z = 86.2`) and **doubles pure frozen `<5 mm` frames (`1.47% → 2.94%`)**. **`17.0%`** of episodes hide ≥10 pp of world-frame stillness behind head motion.
4. **The Long-Episode Stillness Law & Goldilocks Band:** Episodes `>180 s` have **`3.17×` higher world stillness (`30.9%` vs. `9.8%` for `10–15 s`)**. Bottom-25% stillest episodes burn **155.3 hours (`32.6%` of frames)** at `q = -0.049` (poisoning reach direction to `+0.006`), while extreme `0.1%`-static hyper-motion tails triple action variance (`3×` AgiBot G2) and cause drift (`1.08 cm`). Filter into the **Goldilocks Band (`3%–20%` static, `35%–75%` large)** for best humanoid transfer!
5. **2.67× Shard Spread — Which ~310 GB Shards to Download First:**
   - **Top 5 Shards:** `shard-0173` (`q = +0.551`, `9.0%` static), `shard-0129` (`+0.519`), `shard-0151` (`+0.499`), `shard-0064` (`+0.494`), `shard-0000` (`+0.489`).
   - **Lowest-Purity Shards:** `shard-0043` (`q = +0.206`, `21.0%` static, `21.8%` eps ≥30% static), `shard-0216` (`+0.255`).
6. **50M-Frame Head–Hand Law:** Across 65,572 episodes (803 devices), 6-DoF head angular speed correlates with hand displacement at **Spearman ρ = +0.786** (Pearson r = +0.766).

## Quick Start (Goldilocks Bandpass Filter in Python)

```python
import pandas as pd

df = pd.read_parquet("hf://datasets/dataclue-ai/RoboCap-10k-Stage0-Index/robocap10k_stage0_index_clean.parquet")

# 1. Recommended Goldilocks Bandpass Filter (Paper 13): drops BOTH dirty tails & hyper-motion extremes!
goldilocks = df[
    (df["world_static2cm"].between(0.03, 0.20))
    & (df["world_large8cm"].between(0.35, 0.75))
    & (df["wrist_glitch_frac"] == 0.0)
    & (df["duration_s"] <= 60.0)
]

# 2. Or grab the top-25% highest-activity episodes (86.8 h: 0.6% static, 88.9% large reach)
curated = df[df["curated_top25_flag"]]

# 3. Inspect shard ranking before downloading 310 GB video shards
print(df.groupby("shard")["world_q"].mean().sort_values(ascending=False).head(5))
```

## Schema (`25` Columns)

`shard`, `episode_index`, `episode_id`, `device_id`, `n_frames`, `duration_s`, `industry_vertical`, `rig_dead5mm`, `rig_static2cm`, `rig_large8cm`, `rig_q`, `world_dead5mm`, `world_static2cm`, `world_large8cm`, `world_q`, `ego_illusion_pp`, `both_static2cm`, `rig_mean_disp_cm`, `head_ang_mean_rads`, `wrist_glitch_frac`, `hand_interp_L`, `hand_interp_R`, `stage0_tier`, `curated_top25_flag`, `caption`.

## Attribution & License

Derived strictly from public Parquet metadata of [`groundedsi/RoboCap-10k`](https://huggingface.co/datasets/groundedsi/RoboCap-10k) (Hughes et al., 2026, *arXiv:2611.26916*) under **CC-BY-4.0** (contains zero video frames or raw trajectories).

---

*Need force/tactile-equipped, wrist-calibrated, Stage-0 audited robotic datasets or a custom audit of your private fleet? Visit **[https://dataclue.app](https://dataclue.app)** (`huimao@dataclue.app`).*
