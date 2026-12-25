# Independent Stage-0 Audit of `RoboCap-10k` (65,572 Episodes · 50.75M Frames · 475.8 h · 803 Devices)

> **Paper 12 ([OpenFindings `or:2026:ea78fb95`](https://openfindings.org/papers/or:2026:ea78fb95)):** *The Ego-Motion Stillness Illusion, the Long-Episode Stillness Law, and 50-Million-Frame Verification of Human Head–Hand Coupling in RoboCap-10k*
>
> Audited strictly from LeRobot v3.0 Parquet trajectories (**zero video downloads, free CPU runtime**) across **20 evenly spaced shards** (`shard-0000`..`shard-0411`) of [`groundedsi/RoboCap-10k`](https://huggingface.co/datasets/groundedsi/RoboCap-10k) (*arXiv:2611.26916*, CC-BY-4.0).
> Powered by **[`equifuse`](https://github.com/OpenFindings/equifuse)** & **[dataclue.app](https://dataclue.app)**.

![Independent Stage-0 Audit of RoboCap-10k: 14-Industry Stillness Spread, Ego-Motion Illusion, and Long-Episode Stillness Law](../assets/fig_robocap10k_industry_and_illusion.png)

---

## Five Verified Findings (with Paired Bootstrap 95% CIs)

1. **Verified Engineering Quality (`3.9×` Cleaner Than Raw Ego Video):**
   - `RoboCap-10k` achieves **`12.24%`** `[12.05%, 12.47%]` head-rig stillness (`<2 cm` over 1.6 s) — **`3.9×` cleaner** than raw `Gen-HumanEgo` (`47.4%`) and matching real-robot `DROID 1.0.1` (`10.8%`).
   - Across **50,749,431 frames**: `100.0%` SLAM validity, only `0.23%` (L) / `0.21%` (R) hand-tracker interpolation, and **`0.03%`** inter-frame 3D wrist glitches (`>2.4 m/s`).
2. **The Ego-Motion Stillness Illusion (`2.0×` Hidden Frozen Frames):**
   - Moving from the head-mounted rig frame to the gravity-aligned SLAM world frame raises stillness from **`12.24% → 15.84%`** `[15.57%, 16.04%]` (`+3.60 pp`, paired `z = 86.2`, `p < 1e-300`), and **doubles pure frozen `<5 mm` frames (`1.47% → 2.94%`)**.
   - In **`17.01%`** of episodes (**~234,400 extrapolated episodes** across the 1.38M corpus), world-frame stillness exceeds rig-frame stillness by **≥10 pp** (e.g., *Digital/Desk* `26.8% → 37.1%`, *Vehicle Repair* `11.3% → 17.8%`).
3. **The Long-Episode Stillness Law (`3.17×` Monotonic Collapse):**
   - World-frame stillness climbs monotonically from **`9.77%`** (`10–15 s`) → **`19.2%`** (`45–90 s`) → **`30.93%`** (`>180 s`), while active large reaches (`≥8 cm`) drop from **`61.5%` → `29.7%`** (`Spearman ρ = +0.260`).
   - The **bottom-25% stillest episodes burn `155.3 hours` (`32.6%` of all frames)** at **`34.5%` static and negative quality (`q = -0.049`)**, while the **top-25% curated cohort (`86.8 h`) hits `0.6%` static, `88.9%` large reach, and `q = +0.884`**.
4. **5.8× Industry Spread & 2.67× Shard-to-Shard Download Spread:**
   - World stillness ranges from **`37.6%`** (*Electronics & Soldering*) and **`37.1%`** (*Digital/Desk*) down to **`6.4%`** (*Cleaning & Sanitation*, `q = +0.620`).
   - Across 20 equal-size (~310 GB) shards, quality spans **`2.67×`** from **`shard-0173` (`q = +0.551`, `9.0%` static)** to **`shard-0043` (`q = +0.206`, `21.0%` static)**.
5. **50-Million-Frame Verification of Paper 3 Human Head–Hand Coupling:**
   - Across 65,572 episodes and 803 devices, mean 6-DoF head angular velocity correlates with 1.6 s hand displacement at **Spearman `ρ = +0.7857`** (`Pearson r = +0.7665`, `p < 1e-300`), confirming Paper 3 at 15× larger scale.

![RoboCap-10k 20-Shard Download Guide and 50.75M-Frame Head-Hand Coupling](../assets/fig_robocap10k_shards_and_head_law.png)

---

## Actionable 20-Shard Download Guide (Save Terabytes!)

Don't download 127 TB blindly. If you have limited storage and approved `RoboCap-10k` access, prioritize these top-ranked shards first:

| Priority Tier | Shard | Audited Eps (Hours) | Rig Static `<2 cm` | **World Static `<2 cm`** | **World Large `≥8 cm`** | **World Quality `q`** | Eps `≥30%` Static |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Top 1 (Download First)** | `shard-0173` | 4,336 (25.7 h) | 7.2% | **9.0%** | **61.8%** | **+0.551** | **5.6%** |
| **Top 2** | `shard-0129` | 3,418 (25.8 h) | 9.2% | 10.6% | 59.8% | **+0.519** | 8.5% |
| **Top 3** | `shard-0151` | 3,668 (25.6 h) | 12.8% | 13.8% | 60.3% | **+0.499** | 11.6% |
| **Top 4** | `shard-0064` | 3,741 (25.6 h) | 10.1% | 11.7% | 58.1% | **+0.494** | 9.7% |
| **Top 5** | `shard-0000` | 4,702 (25.9 h) | 6.9% | 10.9% | 57.1% | **+0.489** | 8.7% |
| *Lowest-Purity (Skip / Curate)* | `shard-0216` | 2,853 (26.1 h) | 16.9% | **20.8%** | 41.1% | **+0.255** | 17.2% |
| *Lowest-Purity (Skip / Curate)* | `shard-0043` | 3,647 (25.3 h) | 13.3% | **21.0%** | **36.3%** | **+0.206** | **21.8%** |

```bash
# Download the #1 highest-purity shard (~25.7 h, q = +0.551) after RoboCap-10k approval:
hf download groundedsi/RoboCap-10k --repo-type dataset --include "shards/shard-0173/*" --local-dir ./RoboCap-10k
```

---

## Reproducibility & Commercial Complement (`dataclue.app`)

- **Full Paper 12 (PDF & OpenFindings):** [`https://openfindings.org/papers/or:2026:ea78fb95`](https://openfindings.org/papers/or:2026:ea78fb95)
- **Zero-Video CPU Colab Audit Notebook:** [`colab_robocap10k_stage0_audit.ipynb`](https://github.com/OpenFindings/robotics_theory/blob/main/notebooks/colab_robocap10k_stage0_audit.ipynb)
- **Canonical JSON Summary:** [`docs/robocap10k_500h_audit_summary.json`](robocap10k_500h_audit_summary.json)

*Need calibrated wrist-camera, force/tactile-equipped, Stage-0 audited robotic datasets to complement vision-only human corpora? Visit **[https://dataclue.app](https://dataclue.app)** (`huimao@dataclue.app`).*
