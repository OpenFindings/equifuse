"""DataClue Stage-0 Robotics Data Auditor — Free HuggingFace Gradio Space.

Zero-video, 3-second physical audit of HuggingFace LeRobot datasets and private .parquet/.npz
manipulation trajectories using the Paper 10 Effective Scaling Law (`equifuse` v0.3.1).

Powered by https://dataclue.app & https://github.com/OpenFindings/equifuse
"""

from __future__ import annotations

import concurrent.futures
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import spaces  # Must be imported before torch on HuggingFace ZeroGPU
    _gpu_decorator = spaces.GPU(duration=30)
except Exception:
    def _gpu_decorator(fn):
        return fn

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

try:
    import torch
except Exception:
    torch = None

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
DATA_DIR = BASE_DIR / "data"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "xtick.color": "#334155",
    "ytick.color": "#0f172a",
    "text.color": "#0f172a",
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
})

PRESETS: Dict[str, Tuple[str, str, str, int]] = {
    "Stanford RoboCook (Real · 63% Static Trap!)": ("lerobot/stanford_robocook", "observation.state", "0:3", 1),
    "CMU Stretch (Real Mobile · 53% Static!)": ("lerobot/cmu_stretch", "observation.state", "0:3", 1),
    "Berkeley UR5 (Real · 21% Static / 14% Frozen)": ("lerobot/berkeley_autolab_ur5", "observation.state", "0:3", 1),
    "DROID 1.0.1 (Real Franka · Stratified Sample)": ("lerobot/droid_1.0.1", "observation.state.cartesian_position", "0:3", 3),
    "NYU Franka Play (Real · No Wrist Cam!)": ("lerobot/nyu_franka_play_dataset", "observation.state", "7:10", 1),
    "TACO Play (Real Kitchen · High Purity)": ("lerobot/taco_play", "observation.state", "0:3", 1),
    "UTokyo xArm (Real Pick&Place · 0.4% Static)": ("lerobot/utokyo_xarm_pick_and_place", "observation.state", "0:3", 1),
    "LIBERO Suite (Sim Contrast · 5% Static)": ("lerobot/libero", "observation.state", "0:3", 10),
}


@_gpu_decorator
def _score_episodes(
    episodes: List[np.ndarray],
    fps: float,
    horizon_s: float = 1.6,
    dead_thresh_m: float = 0.005,
    static_thresh_m: float = 0.02,
    large_thresh_m: float = 0.08,
    static_penalty: float = 0.75,
) -> Tuple[Dict[str, Any], pd.DataFrame, np.ndarray]:
    """Exact Paper 10 / equifuse Stage-0 metric over a 1.6 s Cartesian meter horizon (ZeroGPU accelerated)."""
    horizon = max(1, int(round(horizon_s * fps)))
    stride = max(1, int(round(fps / 5.0)))
    use_cuda = (torch is not None) and torch.cuda.is_available()

    ep_rows: List[Dict[str, Any]] = []
    all_disps: List[np.ndarray] = []
    total_frames = 0

    for ei, arr in enumerate(episodes):
        ep = np.asarray(arr, dtype=np.float32)
        if ep.ndim == 2 and ep.shape[1] >= 3:
            ep = ep[:, None, :3]
        elif ep.ndim == 3 and ep.shape[2] >= 3:
            ep = ep[:, :, :3]
        else:
            continue
        T = ep.shape[0]
        total_frames += T
        dur_s = float(T / max(fps, 1e-6))
        if T <= horizon:
            ep_rows.append({
                "episode_idx": ei, "n_frames": T, "duration_s": round(dur_s, 2),
                "dead_5mm": 1.0, "static_2cm": 1.0, "large_8cm": 0.0,
                "mean_disp_cm": 0.0, "quality_q": -static_penalty,
            })
            continue

        if use_cuda:
            t_ep = torch.from_numpy(np.ascontiguousarray(ep)).to("cuda", non_blocking=True)
            t_idx = torch.arange(0, T - horizon, stride, device="cuda")
            t_d = torch.linalg.norm(t_ep[t_idx + horizon] - t_ep[t_idx], dim=-1).reshape(-1)
            t_d = t_d[torch.isfinite(t_d)]
            if t_d.numel() == 0:
                continue
            d5 = float((t_d < dead_thresh_m).float().mean().item())
            st = float((t_d < static_thresh_m).float().mean().item())
            lg = float((t_d >= large_thresh_m).float().mean().item())
            mean_cm = float(t_d.mean().item() * 100.0)
            d = t_d.cpu().numpy().astype(np.float64)
        else:
            idx = np.arange(0, T - horizon, stride)
            d = np.linalg.norm(ep[idx + horizon].astype(np.float64) - ep[idx].astype(np.float64), axis=-1).reshape(-1)
            d = d[np.isfinite(d)]
            if d.size == 0:
                continue
            d5 = float((d < dead_thresh_m).mean())
            st = float((d < static_thresh_m).mean())
            lg = float((d >= large_thresh_m).mean())
            mean_cm = float(d.mean() * 100.0)

        all_disps.append(d)
        q = float(lg - static_penalty * st)
        ep_rows.append({
            "episode_idx": ei, "n_frames": T, "duration_s": round(dur_s, 2),
            "dead_5mm": round(d5, 4), "static_2cm": round(st, 4), "large_8cm": round(lg, 4),
            "mean_disp_cm": round(mean_cm, 2), "quality_q": round(q, 4),
        })

    if not all_disps or not ep_rows:
        raise ValueError("No valid episodes longer than the 1.6 s horizon were found. Check FPS and XYZ slice.")

    df = pd.DataFrame(ep_rows)
    disp_cat = np.concatenate(all_disps)

    dead_frac = float((disp_cat < dead_thresh_m).mean())
    static_frac = float((disp_cat < static_thresh_m).mean())
    small_frac = float(((disp_cat >= static_thresh_m) & (disp_cat < large_thresh_m)).mean())
    large_frac = float((disp_cat >= large_thresh_m).mean())
    q_all = float(large_frac - static_penalty * static_frac)

    q_p75 = float(np.percentile(df["quality_q"], 75))
    df["curated_top25_flag"] = df["quality_q"] >= q_p75
    top25 = df[df["curated_top25_flag"]]
    hours = float(total_frames / max(fps, 1e-6) / 3600.0)

    # Sanity check workspace span
    all_xyz = np.concatenate([e[:, :3] if e.ndim == 2 else e[:, 0, :3] for e in episodes if len(e) > 0], axis=0)
    span_m = np.round(np.nanmax(all_xyz, axis=0) - np.nanmin(all_xyz, axis=0), 3).tolist()

    summary = {
        "n_episodes": int(len(df)),
        "n_frames": int(total_frames),
        "fps": float(fps),
        "audited_hours": round(hours, 3),
        "effective_active_hours": round(hours * (1.0 - static_frac), 3),
        "dead_5mm_frac": round(dead_frac, 4),
        "static_2cm_frac": round(static_frac, 4),
        "small_2_8cm_frac": round(small_frac, 4),
        "large_8cm_frac": round(large_frac, 4),
        "quality_score_q": round(q_all, 4),
        "mean_disp_1p6s_cm": round(float(disp_cat.mean() * 100.0), 2),
        "eps_ge_30pct_static": round(float((df["static_2cm"] >= 0.30).mean()), 4),
        "eps_ge_50pct_static": round(float((df["static_2cm"] >= 0.50).mean()), 4),
        "top25_curated_q": round(float(top25["quality_q"].mean()), 4),
        "top25_curated_static": round(float(top25["static_2cm"].mean()), 4),
        "top25_curated_large": round(float(top25["large_8cm"].mean()), 4),
        "xyz_span_m": span_m,
    }
    return summary, df.sort_values("quality_q", ascending=False).reset_index(drop=True), disp_cat


def _grade_and_advice(summary: Dict[str, Any], has_wrist_cam: Optional[bool], cams: List[str]) -> Tuple[str, str, str, List[str]]:
    st = summary["static_2cm_frac"] * 100.0
    d5 = summary["dead_5mm_frac"] * 100.0
    q = summary["quality_score_q"]
    span_max = max(summary.get("xyz_span_m", [0.5]))

    if q >= 0.55 and st < 10.0:
        grade, badge_col, verdict = "A", "#0d9488", "High-Purity Active Corpus"
    elif q >= 0.35 and st < 20.0:
        grade, badge_col, verdict = "B", "#2563eb", "Good Base — Still Benefits from Tail Curation"
    elif q >= 0.10 and st < 35.0:
        grade, badge_col, verdict = "C", "#d97706", "Moderate Stillness Tax — Curate Before Scaling"
    elif q >= -0.15:
        grade, badge_col, verdict = "D", "#ea580c", "Heavy Stillness Bias — High Risk of Amplitude Compression"
    else:
        grade, badge_col, verdict = "F", "#dc2626", "Severe Stillness Trap — Do Not Train Raw!"

    flags: List[str] = []
    if span_max > 10.0:
        flags.append(
            f"⚠️ **UNIT WARNING (`max span = {span_max:.1f}`):** Coordinates look like degrees/millimeters/pixels rather than meters! "
            "Verify `state_col` and `xyz_slice` for accurate cm thresholds."
        )
    if d5 >= 10.0:
        flags.append(
            f"🚨 **HIGH FROZEN DEAD-TIME (`{d5:.1f}% < 5 mm`):** Large pauses where the end-effector is completely stationary. "
            "Strip dead frames or train on the Stage-0 Top-25% curated cohort first."
        )
    if st >= 20.0:
        flags.append(
            f"⚠️ **STILLNESS TAX (`{st:.1f}% < 2 cm`):** MSE and flow-matching policies will suffer amplitude compression & OOD static hallucination "
            f"(Papers 1–2, 5, 10). Top-25% Stage-0 curation lifts quality `q` from **`{q:+.2f}` → `{summary['top25_curated_q']:+.2f}`**."
        )
    if summary["eps_ge_30pct_static"] >= 0.05:
        flags.append(
            f"✂️ **TAIL WASTE (`{summary['eps_ge_30pct_static']*100:.1f}%` of episodes are ≥30% static):** "
            "Download the Curated Episode CSV below and filter `curated_top25_flag == True` or `static_2cm < 0.25`."
        )
    if has_wrist_cam is False:
        flags.append(
            f"📷 **NO PHYSICAL WRIST CAMERA DETECTED** (cameras: `{cams or ['none']}`): Fixed-camera policies hit an OOD ceiling (Papers 5–8). "
            "Plug in 5-line `equifuse.CalibratedSoftWrist` (`pip install git+https://github.com/OpenFindings/equifuse.git`) or source wrist-calibrated data from **dataclue.app**."
        )
    if not flags:
        flags.append("✅ **Clean Stage-0 Motion Profile!** Low stillness and strong reach density; verify physical wrist-camera coverage and closed-loop rollouts.")
    return grade, badge_col, verdict, flags


def _render_cards_html(name: str, summary: Dict[str, Any], grade: str, col: str, verdict: str, has_wrist: Optional[bool]) -> str:
    wrist_str = "YES" if has_wrist is True else ("NO (Fixed Cam!)" if has_wrist is False else "Unknown")
    wrist_col = "#0d9488" if has_wrist is True else ("#dc2626" if has_wrist is False else "#64748b")
    return f"""
    <div style="font-family:Inter,system-ui,sans-serif;border:1px solid #e2e8f0;border-radius:12px;padding:16px;background:#ffffff;">
      <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px;margin-bottom:14px;">
        <div>
          <div style="font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:#64748b;font-weight:700;">DataClue Stage-0 Diagnostic Report</div>
          <div style="font-size:20px;font-weight:800;color:#0f172a;margin-top:2px;">{name}</div>
          <div style="font-size:13px;color:#475569;margin-top:2px;">{summary['n_episodes']:,} episodes · {summary['n_frames']:,} frames · {summary['audited_hours']:.2f} h @ {summary['fps']:.1f} Hz · {verdict}</div>
        </div>
        <div style="background:{col};color:#fff;border-radius:12px;padding:8px 20px;text-align:center;min-width:86px;">
          <div style="font-size:11px;opacity:.9;font-weight:700;">GRADE</div>
          <div style="font-size:28px;font-weight:900;line-height:1.05;">{grade}</div>
        </div>
      </div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px;">
        <div style="background:#fef2f2;border:1px solid #fecaca;border-radius:9px;padding:10px;">
          <div style="font-size:11px;color:#991b1b;font-weight:700;">DEAD / FROZEN (&lt;5 mm)</div>
          <div style="font-size:22px;font-weight:800;color:#b91c1c;">{summary['dead_5mm_frac']*100:.1f}%</div>
        </div>
        <div style="background:#fff7ed;border:1px solid #fed7aa;border-radius:9px;padding:10px;">
          <div style="font-size:11px;color:#9a3412;font-weight:700;">STILLNESS TAX (&lt;2 cm)</div>
          <div style="font-size:22px;font-weight:800;color:#c2410c;">{summary['static_2cm_frac']*100:.1f}%</div>
        </div>
        <div style="background:#f0fdfa;border:1px solid #99f6e4;border-radius:9px;padding:10px;">
          <div style="font-size:11px;color:#115e59;font-weight:700;">ACTIVE LARGE (&ge;8 cm)</div>
          <div style="font-size:22px;font-weight:800;color:#0d9488;">{summary['large_8cm_frac']*100:.1f}%</div>
        </div>
        <div style="background:#f8fafc;border:1px solid #cbd5e1;border-radius:9px;padding:10px;">
          <div style="font-size:11px;color:#334155;font-weight:700;">QUALITY q (RAW &rarr; TOP-25%)</div>
          <div style="font-size:20px;font-weight:800;color:#0f172a;">{summary['quality_score_q']:+.2f} &rarr; <span style="color:#0d9488;">{summary['top25_curated_q']:+.2f}</span></div>
        </div>
        <div style="background:#f8fafc;border:1px solid #cbd5e1;border-radius:9px;padding:10px;">
          <div style="font-size:11px;color:#334155;font-weight:700;">EFFECTIVE ACTIVE HOURS</div>
          <div style="font-size:20px;font-weight:800;color:#0f172a;">{summary['effective_active_hours']:.2f}h <span style="font-size:12px;color:#64748b;">/ {summary['audited_hours']:.2f}h</span></div>
        </div>
        <div style="background:#f8fafc;border:1px solid #cbd5e1;border-radius:9px;padding:10px;">
          <div style="font-size:11px;color:#334155;font-weight:700;">PHYSICAL WRIST CAM</div>
          <div style="font-size:17px;font-weight:800;color:{wrist_col};margin-top:3px;">{wrist_str}</div>
        </div>
      </div>
    </div>
    """


def _make_diagnostic_figure(name: str, summary: Dict[str, Any], df: pd.DataFrame) -> plt.Figure:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.0, 4.1), gridspec_kw={"width_ratios": [1.15, 1.15, 0.95], "wspace": 0.28})

    # Panel 1: Stacked Motion Composition vs Reference Benchmarks
    bars = [
        ("This Dataset", summary["dead_5mm_frac"]*100, (summary["static_2cm_frac"] - summary["dead_5mm_frac"])*100, summary["small_2_8cm_frac"]*100, summary["large_8cm_frac"]*100),
        ("DROID 1.0.1 (Ref)", 3.0, 7.8, 33.9, 55.3),
        ("RoboCap-10k World (Ref)", 2.9, 12.9, 34.2, 50.0),
        ("Gen-HumanEgo Raw (Ref)", 0.0, 47.4, 34.8, 17.8),
        ("Stanford RoboCook (Ref)", 52.4, 10.7, 29.5, 7.4),
    ]
    y = np.arange(len(bars))[::-1]
    for yi, (lbl, b1, b2, b3, b4) in zip(y, bars):
        ax1.barh(yi, b1, height=0.62, color="#b91c1c", edgecolor="white", linewidth=0.5)
        ax1.barh(yi, b2, left=b1, height=0.62, color="#f97316", edgecolor="white", linewidth=0.5)
        ax1.barh(yi, b3, left=b1+b2, height=0.62, color="#cbd5e1", edgecolor="white", linewidth=0.5)
        ax1.barh(yi, b4, left=b1+b2+b3, height=0.62, color="#0d9488", edgecolor="white", linewidth=0.5)
        ax1.text(101.5, yi, f"{b1+b2:.1f}%", va="center", ha="left", fontsize=8.2, fontweight="bold" if yi == len(bars)-1 else "normal", color="#991b1b" if b1+b2 >= 20 else "#334155")
    ax1.set_yticks(y)
    ax1.set_yticklabels([b[0] for b in bars], fontsize=8.3)
    ax1.get_yticklabels()[0].set_fontweight("bold")
    ax1.set_xlim(0, 117)
    ax1.set_xlabel("Frame Motion Composition (%)", fontsize=8.8, fontweight="bold")
    ax1.set_title("A. Stillness Tax vs. Industry Refs", fontsize=10.0, fontweight="bold", loc="left")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    leg = [
        mpatches.Patch(color="#b91c1c", label="<5 mm"),
        mpatches.Patch(color="#f97316", label="0.5–2 cm"),
        mpatches.Patch(color="#cbd5e1", label="2–8 cm"),
        mpatches.Patch(color="#0d9488", label="≥8 cm"),
    ]
    ax1.legend(handles=leg, loc="lower center", bbox_to_anchor=(0.45, -0.32), ncol=4, frameon=False, fontsize=7.6)

    # Panel 2: Episode-Level Stillness Histogram
    st_pct = df["static_2cm"].values * 100.0
    ax2.hist(st_pct, bins=np.linspace(0, 100, 21), color="#0284c7", alpha=0.82, edgecolor="white", linewidth=0.6)
    ax2.axvline(30.0, color="#dc2626", linestyle="--", linewidth=1.3)
    ax2.text(32.0, ax2.get_ylim()[1] * 0.88, f"≥30% Static Tail:\n{summary['eps_ge_30pct_static']*100:.1f}% of eps", fontsize=8.0, fontweight="bold", color="#b91c1c", va="top")
    ax2.set_xlabel("Per-Episode Static Frame % (<2 cm)", fontsize=8.8, fontweight="bold")
    ax2.set_ylabel("Episode Count", fontsize=8.8, fontweight="bold")
    ax2.set_title("B. Episode Stillness Distribution", fontsize=10.0, fontweight="bold", loc="left")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    # Panel 3: Raw 100% vs Top-25% Curated Quality Score q
    vals = [summary["quality_score_q"], summary["top25_curated_q"]]
    cols = ["#dc2626" if vals[0] < 0 else "#f59e0b", "#0d9488"]
    ax3.axhline(0.0, color="#334155", linewidth=0.9)
    bars3 = ax3.bar(["Raw 100%", "Stage-0\nTop-25%"], vals, width=0.52, color=cols, edgecolor="white")
    for b, v in zip(bars3, vals):
        ax3.text(b.get_x() + b.get_width() / 2.0, v + (0.04 if v >= 0 else -0.08), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=9.5, fontweight="bold")
    lo = min(-0.25, min(vals) - 0.18)
    hi = max(0.35, max(vals) + 0.18)
    ax3.set_ylim(lo, hi)
    ax3.set_ylabel("Quality Score q = Large − 0.75·Static", fontsize=8.8, fontweight="bold")
    ax3.set_title("C. Stage-0 Curation Lift", fontsize=10.0, fontweight="bold", loc="left")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.grid(axis="y", linestyle="--", alpha=0.3)

    fig.suptitle(f"DataClue Stage-0 Physical Audit — {name}", fontsize=11.4, fontweight="bold", y=0.99)
    plt.subplots_adjust(left=0.14, right=0.98, top=0.84, bottom=0.22)
    return fig


def run_hf_audit(
    repo_id: str,
    state_col: str,
    xyz_slice_str: str,
    max_shards: int,
    hf_token: str,
):
    repo_id = (repo_id or "").strip()
    if not repo_id:
        raise gr.Error("Please enter a HuggingFace dataset repo ID (e.g., `lerobot/stanford_robocook`).")
    token = (hf_token or "").strip() or None
    try:
        s0, s1 = [int(x.strip()) for x in xyz_slice_str.split(":")]
    except Exception:
        raise gr.Error("XYZ Slice must be `start:end`, e.g. `0:3` or `7:10`.")

    t0 = time.time()
    api = HfApi(token=token)
    try:
        info_path = hf_hub_download(repo_id, "meta/info.json", repo_type="dataset", token=token)
        info = json.loads(Path(info_path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise gr.Error(f"Could not read `meta/info.json` from `{repo_id}`. Check repo name or provide an HF token if gated. ({exc})")

    fps = float(info.get("fps", 10.0))
    feats = info.get("features", {})
    cams = [k.replace("observation.images.", "") for k in feats if k.startswith("observation.images.")]
    has_wrist = any(any(w in c.lower() for w in ("wrist", "hand", "gripper", "image2")) for c in cams)

    all_pq = sorted(
        f for f in api.list_repo_files(repo_id, repo_type="dataset")
        if f.startswith("data/") and f.endswith(".parquet")
    )
    if not all_pq:
        raise gr.Error(f"No `data/*.parquet` files found in `{repo_id}` (standard LeRobot format expected).")

    k_sh = max(1, int(max_shards))
    if len(all_pq) > k_sh:
        pick = np.linspace(0, len(all_pq) - 1, k_sh, dtype=int)
        chosen = [all_pq[i] for i in sorted(set(pick.tolist()))]
    else:
        chosen = all_pq

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        local_pqs = list(ex.map(lambda f: hf_hub_download(repo_id, f, repo_type="dataset", token=token), chosen))

    ep_chunks: Dict[int, List[np.ndarray]] = {}
    for lp in local_pqs:
        avail = pq.read_schema(lp).names
        if state_col not in avail:
            raise gr.Error(f"Column `{state_col}` not found in `{repo_id}`! Available columns: {avail}")
        tbl = pq.read_table(lp, columns=[state_col, "episode_index"])
        ep_arr = np.asarray(tbl["episode_index"].to_pylist(), dtype=np.int64)
        st_arr = np.asarray(tbl[state_col].to_pylist(), dtype=np.float64)[:, s0:s1]
        if len(ep_arr) == 0:
            continue
        change = np.flatnonzero(np.diff(ep_arr) != 0) + 1
        for a, b in zip(np.concatenate([[0], change]), np.concatenate([change, [len(ep_arr)]])):
            ep_chunks.setdefault(int(ep_arr[a]), []).append(st_arr[a:b])

    episodes = [np.concatenate(ep_chunks[k], axis=0) for k in sorted(ep_chunks)]
    summary, df, _ = _score_episodes(episodes, fps=fps)
    summary["repo_id"] = repo_id
    summary["shards_audited"] = f"{len(chosen)}/{len(all_pq)}"
    summary["cams"] = cams
    summary["has_wrist_cam"] = has_wrist
    summary["elapsed_s"] = round(time.time() - t0, 2)

    grade, col, verdict, flags = _grade_and_advice(summary, has_wrist, cams)
    cards_html = _render_cards_html(repo_id, summary, grade, col, verdict, has_wrist)
    fig = _make_diagnostic_figure(repo_id, summary, df)

    advice_md = (
        f"### Detected Risks & Recommended Recipe (`{summary['elapsed_s']:.1f}s` · Shards `{summary['shards_audited']}` · ZERO videos downloaded)\n\n"
        + "\n".join(f"- {fl}" for fl in flags)
        + "\n\n---\n"
        "🚀 **Want to eliminate the Stillness Tax & OOD Ceiling on your robot fleet?**\n"
        "- **5-line open-source software cure (`equifuse`):** `pip install \"git+https://github.com/OpenFindings/equifuse.git\"`\n"
        "- **Custom Stage-0 audited, wrist-calibrated & force/tactile-equipped robot datasets:** **[https://dataclue.app](https://dataclue.app)** (`huimao@dataclue.app`)"
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="dataclue_audit_"))
    csv_path = tmp_dir / f"{repo_id.replace('/', '_')}_stage0_curated_episodes.csv"
    df.to_csv(csv_path, index=False)
    json_path = tmp_dir / f"{repo_id.replace('/', '_')}_stage0_report.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return cards_html, fig, advice_md, df.head(50), str(csv_path), str(json_path)


def run_private_file_audit(file_obj, fps: float, state_col: str, xyz_slice_str: str, has_wrist_choice: str):
    if file_obj is None:
        raise gr.Error("Please upload a `.parquet` (LeRobot format) or `.npz` trajectory file.")
    p = Path(file_obj.name if hasattr(file_obj, "name") else str(file_obj))
    try:
        s0, s1 = [int(x.strip()) for x in xyz_slice_str.split(":")]
    except Exception:
        raise gr.Error("XYZ Slice must be `start:end`, e.g. `0:3`.")

    episodes: List[np.ndarray] = []
    if p.suffix.lower() == ".parquet":
        tbl = pq.read_table(p)
        avail = tbl.column_names
        col_use = state_col if state_col in avail else next(
            (c for c in ("observation.state.cartesian_position", "observation.state", "ee_pos", "state") if c in avail),
            None,
        )
        if col_use is None:
            raise gr.Error(f"Could not locate state column `{state_col}`. Available columns: {avail}")
        st_arr = np.asarray(tbl[col_use].to_pylist(), dtype=np.float64)[:, s0:s1]
        if "episode_index" in avail:
            ep_arr = np.asarray(tbl["episode_index"].to_pylist(), dtype=np.int64)
            change = np.flatnonzero(np.diff(ep_arr) != 0) + 1
            for a, b in zip(np.concatenate([[0], change]), np.concatenate([change, [len(ep_arr)]])):
                episodes.append(st_arr[a:b])
        else:
            episodes.append(st_arr)
    elif p.suffix.lower() == ".npz":
        d = np.load(p)
        key = state_col if state_col in d else next((k for k in ("ee_pos", "state", "observation.state") if k in d), list(d.keys())[0])
        arr = np.asarray(d[key], dtype=np.float64)
        if arr.ndim == 2:
            episodes.append(arr[:, s0:s1])
        elif arr.ndim == 3:
            episodes = [arr[i, :, s0:s1] for i in range(len(arr))]
        else:
            raise gr.Error(f"Unsupported .npz array shape {arr.shape}; expected (T, >=3) or (N, T, >=3).")
    else:
        raise gr.Error("Unsupported file type. Please upload `.parquet` or `.npz`.")

    has_wrist = True if has_wrist_choice == "Yes" else (False if has_wrist_choice == "No (Fixed Camera Only)" else None)
    summary, df, _ = _score_episodes(episodes, fps=float(fps))
    summary["source_file"] = p.name
    grade, col, verdict, flags = _grade_and_advice(summary, has_wrist, [])
    cards_html = _render_cards_html(p.name, summary, grade, col, verdict, has_wrist)
    fig = _make_diagnostic_figure(p.name, summary, df)

    advice_md = (
        "### Private Corpus Audit Diagnosis *(Processed in-memory only — never stored)*\n\n"
        + "\n".join(f"- {fl}" for fl in flags)
        + "\n\n---\n"
        "📩 **Need a full multi-terabyte fleet audit, Virtual Wrist retrofitting, or custom high-purity force/multi-view datasets?**\n"
        "Visit **[https://dataclue.app](https://dataclue.app)** or email `huimao@dataclue.app`."
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="dataclue_priv_"))
    csv_path = tmp_dir / f"{p.stem}_stage0_curated.csv"
    df.to_csv(csv_path, index=False)
    return cards_html, fig, advice_md, df.head(50), str(csv_path)


def _load_leaderboard_df() -> pd.DataFrame:
    js = DATA_DIR / "lerobot_14datasets_canonical.json"
    if not js.exists():
        return pd.DataFrame()
    raw = json.loads(js.read_text(encoding="utf-8"))
    rows = []
    for r in raw["datasets"]:
        rows.append({
            "Dataset": r["repo"],
            "Domain": r["domain"],
            "Audited Eps": r["audited_episodes"],
            "Hours": r["audited_hours"],
            "Wrist Cam": "Yes" if r["has_wrist_cam"] else "NO",
            "Dead <5mm (%)": round(r["dead_5mm_frac"] * 100, 1),
            "Static <2cm (%)": round(r["static_2cm_frac"] * 100, 1),
            "Large >=8cm (%)": round(r["large_8cm_frac"] * 100, 1),
            "Raw q": round(r["quality_score_q"], 3),
            "Top-25% q": round(r["top25_q"], 3),
        })
    return pd.DataFrame(rows)


def _load_robocap_shards_df() -> pd.DataFrame:
    js = DATA_DIR / "robocap10k_500h_audit_summary.json"
    if not js.exists():
        return pd.DataFrame()
    raw = json.loads(js.read_text(encoding="utf-8"))
    rows = []
    for i, r in enumerate(raw["shards_ranked"], 1):
        rows.append({
            "Rank": i,
            "Shard": r["shard"],
            "Episodes": r["n"],
            "Hours": r["hours"],
            "Rig Static (%)": round(r["rig_st"], 1),
            "World Static (%)": round(r["wld_st"], 1),
            "World Large (%)": round(r["wld_lg"], 1),
            "World Quality q": round(r["wld_q"], 3),
            "Eps >=30% Static (%)": round(r["eps30"], 1),
        })
    return pd.DataFrame(rows)


def _apply_preset(choice: str):
    repo, col, sl, msh = PRESETS[choice]
    return repo, col, sl, msh


def _gradio_major() -> int:
    try:
        return int(str(gr.__version__).split(".")[0])
    except Exception:
        return 5


def build_demo() -> gr.Blocks:
    theme = gr.themes.Soft(primary_hue="teal", neutral_hue="slate")
    blocks_kwargs = {"title": "DataClue Stage-0 Robotics Data Auditor"}
    if _gradio_major() < 6:
        blocks_kwargs["theme"] = theme
    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            """
            <div style="background:linear-gradient(135deg,#0f172a 0%,#0f766e 100%);color:#fff;padding:22px 26px;border-radius:14px;margin-bottom:12px;">
              <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
                <div>
                  <div style="font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:#99f6e4;font-weight:700;">Powered by dataclue.app &middot; OpenFindings Papers 1–12 &middot; equifuse v0.3.1</div>
                  <h1 style="margin:4px 0 6px 0;font-size:26px;font-weight:900;color:#ffffff;">🔬 Stage-0 Robotics Data Auditor</h1>
                  <div style="font-size:14px;color:#e2e8f0;max-width:780px;">
                    Measure the <b>Stillness Tax (&lt;2 cm / &lt;5 mm)</b>, <b>Effective Active Hours</b>, and <b>Wrist-Camera OOD Risk</b> of any HuggingFace LeRobot dataset or private trajectory file in <b>3 seconds — ZERO video downloads</b>.
                  </div>
                </div>
                <div style="display:flex;gap:8px;flex-wrap:wrap;">
                  <a href="https://dataclue.app" target="_blank" style="background:#ffffff;color:#0f172a;text-decoration:none;padding:10px 16px;border-radius:9px;font-weight:800;font-size:13px;">🚀 Get Curated Robot Data (dataclue.app)</a>
                  <a href="https://github.com/OpenFindings/equifuse" target="_blank" style="background:rgba(255,255,255,0.14);color:#ffffff;border:1px solid rgba(255,255,255,0.35);text-decoration:none;padding:10px 14px;border-radius:9px;font-weight:700;font-size:13px;">⭐ GitHub: equifuse</a>
                </div>
              </div>
            </div>
            """
        )

        with gr.Tabs():
            # TAB 1: Live HuggingFace Zero-Video Auditor
            with gr.Tab("⚡ Audit Any HuggingFace LeRobot Dataset (3s, Zero Video)"):
                with gr.Row():
                    preset_dd = gr.Dropdown(
                        choices=list(PRESETS.keys()),
                        value="Stanford RoboCook (Real · 63% Static Trap!)",
                        label="1-Click Famous Benchmark Presets",
                        scale=2,
                    )
                    repo_in = gr.Textbox(value="lerobot/stanford_robocook", label="HuggingFace Dataset Repo ID", scale=2)
                    run_btn = gr.Button("🔍 Run 3-Second Zero-Video Audit", variant="primary", scale=1)

                with gr.Accordion("Advanced Coordinate & Gated-Repo Options", open=False):
                    with gr.Row():
                        col_in = gr.Textbox(value="observation.state", label="Cartesian EE State Column")
                        slice_in = gr.Textbox(value="0:3", label="3D Meter XYZ Slice (start:end)")
                        shards_in = gr.Slider(1, 20, value=1, step=1, label="Max Evenly Spaced Parquet Shards")
                        tok_in = gr.Textbox(value="", type="password", label="Optional HF Read Token (for private/gated repos; never stored)")

                preset_dd.change(_apply_preset, inputs=[preset_dd], outputs=[repo_in, col_in, slice_in, shards_in])

                hf_cards = gr.HTML()
                hf_plot = gr.Plot(label="Stage-0 Motion Profile & Curation Lift")
                hf_advice = gr.Markdown()
                with gr.Row():
                    hf_csv = gr.File(label="Download Curated Episode Ranking (.csv)")
                    hf_json = gr.File(label="Download Full Stage-0 JSON Report (.json)")
                hf_table = gr.Dataframe(label="Top-50 Ranked Episodes (Highest Motion Quality q First)", interactive=False)

                run_btn.click(
                    run_hf_audit,
                    inputs=[repo_in, col_in, slice_in, shards_in, tok_in],
                    outputs=[hf_cards, hf_plot, hf_advice, hf_table, hf_csv, hf_json],
                )

            # TAB 2: Private File Upload
            with gr.Tab("🔒 Audit Your Own Private File (.parquet / .npz)"):
                gr.Markdown(
                    "Upload a single LeRobot `.parquet` trajectory shard or `.npz` file (`ee_pos` / `state` in **meters**). "
                    "**100% ephemeral in-memory processing** — files are never saved or shared."
                )
                with gr.Row():
                    priv_file = gr.File(label="Drop .parquet or .npz Trajectory File", file_types=[".parquet", ".npz"])
                    with gr.Column():
                        priv_fps = gr.Number(value=10.0, label="Sampling Frequency (Hz)")
                        priv_col = gr.Textbox(value="observation.state", label="State / EE Column Key")
                        priv_slice = gr.Textbox(value="0:3", label="3D Meter XYZ Slice (start:end)")
                        priv_wrist = gr.Radio(["Yes", "No (Fixed Camera Only)", "Unknown"], value="No (Fixed Camera Only)", label="Physical Wrist Camera?")
                        priv_btn = gr.Button("🔬 Audit Private File", variant="primary")

                priv_cards = gr.HTML()
                priv_plot = gr.Plot()
                priv_advice = gr.Markdown()
                priv_csv = gr.File(label="Download Curated Episode CSV (filter `curated_top25_flag == True`)")
                priv_table = gr.Dataframe(label="Top-50 Ranked Episodes", interactive=False)

                priv_btn.click(
                    run_private_file_audit,
                    inputs=[priv_file, priv_fps, priv_col, priv_slice, priv_wrist],
                    outputs=[priv_cards, priv_plot, priv_advice, priv_table, priv_csv],
                )

            # TAB 3: 14-Dataset LeRobot Leaderboard
            with gr.Tab("🏆 14-Dataset LeRobot Leaderboard (23,337 Eps)"):
                gr.Markdown(
                    "### Complete 14-Dataset HuggingFace LeRobot Stillness Tax Leaderboard (`23,337` episodes · `3.62M` frames · `83.1 h`)\n"
                    "Every row is audited strictly in verified **3D Cartesian meters** over a **1.6 s** horizon (zero unit mixing). "
                    "Reproduce locally via `equifuse-audit --hf <repo>`."
                )
                if (ASSETS_DIR / "fig_lerobot_stillness_leaderboard.png").exists():
                    gr.Image(value=str(ASSETS_DIR / "fig_lerobot_stillness_leaderboard.png"), label="Stillness Tax & Quality Score Leaderboard", interactive=False)
                gr.Dataframe(value=_load_leaderboard_df(), interactive=False, label="Sortable 14-Dataset Physical Audit Table")
                if (ASSETS_DIR / "fig_lerobot_curation_and_risk_matrix.png").exists():
                    gr.Image(value=str(ASSETS_DIR / "fig_lerobot_curation_and_risk_matrix.png"), label="Stage-0 Curation Lift & Wrist-Cam Risk Matrix", interactive=False)

            # TAB 4: RoboCap-10k 50.75M-Frame Audit (Paper 12)
            with gr.Tab("🌍 RoboCap-10k 50M-Frame Audit & Shard Guide (Paper 12)"):
                gr.Markdown(
                    "### Independent Stage-0 Audit of `groundedsi/RoboCap-10k` (`65,572` episodes · `50.75M` frames · `475.8 h` · `803` devices)\n"
                    "Full paper: **[OpenFindings Paper 12 (`or:2026:ea78fb95`)](https://openfindings.org/papers/or:2026:ea78fb95)** · "
                    "3.9× cleaner than raw ego video (`12.2%` rig static, `0.03%` 3D glitch rate), yet reveals the **Ego-Motion Stillness Illusion (`2.0×` hidden frozen frames)**, "
                    "**Long-Episode Stillness Law (`3.17×` worse `>180 s`)**, **2.67× Shard Spread**, and **Spearman `ρ = +0.786`** head–hand coupling!"
                )
                if (ASSETS_DIR / "fig_robocap10k_industry_and_illusion.png").exists():
                    gr.Image(value=str(ASSETS_DIR / "fig_robocap10k_industry_and_illusion.png"), label="14-Industry Spread, Ego-Motion Illusion & Long-Episode Law", interactive=False)
                gr.Dataframe(value=_load_robocap_shards_df(), interactive=False, label="20-Shard Download Priority Guide (Download shard-0173 Before shard-0043!)")
                if (ASSETS_DIR / "fig_robocap10k_shards_and_head_law.png").exists():
                    gr.Image(value=str(ASSETS_DIR / "fig_robocap10k_shards_and_head_law.png"), label="20-Shard Download Guide & 50M-Frame Head-Hand Law", interactive=False)

        gr.Markdown(
            "---\n"
            "**Built by [Ada Mao (`dataclue.app`)](https://dataclue.app) & Google Gemini4 Neon** · "
            "[12-Paper OpenFindings Series](https://openfindings.org/papers/or:2026:898944d5) · "
            "[`OpenFindings/equifuse`](https://github.com/OpenFindings/equifuse) · "
            "Need high-purity, Stage-0 audited, multi-view calibrated & force-equipped robot datasets? Email **`huimao@dataclue.app`**."
        )
    return demo


if __name__ == "__main__":
    demo = build_demo()
    if _gradio_major() >= 6:
        demo.launch(theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"))
    else:
        demo.launch()
