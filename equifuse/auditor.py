"""Stage 0 Embodied Data Auditor (`equifuse-audit` CLI) — Powered by dataclue.app.

Diagnoses an embodied manipulation dataset BEFORE spending GPU compute or deploying
on physical robots, directly implementing the empirical laws of OpenFindings Papers 1-8:
  1. Stillness Bias Risk (fraction of static frames where a `hold` baseline dominates MSE)
  2. Coordinate-Frame Equivariance Check (physical wrist camera vs. Software Eye-in-Hand need)
  3. Input-Output Causal Duality Audit (ROC-AUC of upstream head motion vs. downstream
     wrench/finger shortcuts that cause closed-loop collapse if fed as raw inputs!)
  4. Actionable `EquiFuseConfig` recommendation + dataclue.app dataset upgrade guidance.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np


def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Dependency-free exact Mann-Whitney U ROC-AUC."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    mask = np.isfinite(s)
    y, s = y[mask], s[mask]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    # Average ranks for ties
    s_sorted = s[order]
    i = 0
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos = ranks[y == 1].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


@dataclass
class AuditReport:
    dataset_name: str
    n_episodes: int
    n_frames: int
    hz: float
    static_fraction: float
    large_motion_fraction: float
    has_physical_wrist_cam: bool
    has_camera_calibration: bool
    head_motion_auc: Optional[float]
    wrench_shortcut_auc: Optional[float]
    finger_shortcut_auc: Optional[float]
    risk_flags: List[str]
    recommended_recipe: str
    recommended_config: Dict[str, object]

    def to_markdown(self) -> str:
        lines = [
            f"# EquiFuse Stage 0 Embodied Data Audit — `{self.dataset_name}`",
            "",
            f"- **Episodes / Frames:** `{self.n_episodes}` episodes / `{self.n_frames:,}` frames (`{self.hz:.1f} Hz`)",
            f"- **Stillness Fraction (`<2 cm` over 1.6 s):** **`{self.static_fraction * 100:.1f}%`** "
            f"| **Large Motion (`>=8 cm`):** `{self.large_motion_fraction * 100:.1f}%`",
            f"- **Physical Wrist Camera:** `{'YES' if self.has_physical_wrist_cam else 'NO (Fixed Camera Only)'}` "
            f"| **Camera Calibration:** `{'YES' if self.has_camera_calibration else 'NO'}`",
        ]
        if self.head_motion_auc is not None:
            lines.append(f"- **Upstream Head-Motion Precursor ROC-AUC:** `{self.head_motion_auc:.3f}`")
        if self.wrench_shortcut_auc is not None:
            lines.append(f"- **Downstream Wrench/Effort Shortcut ROC-AUC:** `{self.wrench_shortcut_auc:.3f}`")
        if self.finger_shortcut_auc is not None:
            lines.append(f"- **Downstream Finger Pre-Shaping Shortcut ROC-AUC:** `{self.finger_shortcut_auc:.3f}`")

        lines += ["", "## Detected Risks"]
        for flag in self.risk_flags:
            lines.append(f"- {flag}")

        lines += [
            "",
            "## Recommended `EquiFuse` Recipe",
            f"> **{self.recommended_recipe}**",
            "",
            "```json",
            json.dumps(self.recommended_config, indent=2),
            "```",
            "",
            "---",
            "*Need calibrated EquiFuse-Ready datasets, Virtual Wrist track retrofitting, or TensorRT edge SDK (<2 ms)?*",
            "*Run full fleet audits & custom data collection at **https://dataclue.app** (contact: `huimao@dataclue.app`).*",
        ]
        return "\n".join(lines)


def audit_episodes_arrays(
    ee_positions: Sequence[np.ndarray],
    *,
    dataset_name: str = "custom_dataset",
    hz: float = 10.0,
    horizon_sec: float = 1.6,
    has_physical_wrist_cam: bool = False,
    has_camera_calibration: bool = False,
    head_signals: Optional[Sequence[np.ndarray]] = None,
    wrench_signals: Optional[Sequence[np.ndarray]] = None,
    finger_signals: Optional[Sequence[np.ndarray]] = None,
) -> AuditReport:
    """Audit raw episode trajectories `(T_i, 3)` + optional head/wrench/finger streams."""
    H = max(1, int(round(hz * horizon_sec)))
    W_hist = max(1, int(round(hz * 0.5)))

    future_disps: List[float] = []
    head_scores: List[float] = []
    wrench_scores: List[float] = []
    finger_scores: List[float] = []
    total_frames = 0

    for idx, ee in enumerate(ee_positions):
        ee = np.asarray(ee, dtype=np.float64)
        if ee.ndim != 2 or ee.shape[1] < 3:
            raise ValueError(f"Episode {idx} ee_positions must have shape (T, >=3), got {ee.shape}")
        T = len(ee)
        total_frames += T
        if T <= H + W_hist:
            continue
        pos = ee[:, :3]
        for t in range(W_hist, T - H):
            disp = float(np.linalg.norm(pos[t + 1 : t + 1 + H] - pos[t : t + 1], axis=-1).mean())
            future_disps.append(disp)
            if head_signals is not None:
                h_seg = np.asarray(head_signals[idx][t - W_hist : t + 1], dtype=np.float64)
                head_scores.append(float(np.linalg.norm(np.diff(h_seg, axis=0), axis=-1).mean()))
            if wrench_signals is not None:
                w_seg = np.asarray(wrench_signals[idx][t - W_hist : t + 1], dtype=np.float64)
                wrench_scores.append(float(np.linalg.norm(np.diff(w_seg, axis=0), axis=-1).mean()))
            if finger_signals is not None:
                f_seg = np.asarray(finger_signals[idx][t - W_hist : t + 1], dtype=np.float64)
                finger_scores.append(float(np.linalg.norm(np.diff(f_seg, axis=0), axis=-1).mean()))

    disps = np.asarray(future_disps, dtype=np.float64)
    static_frac = float((disps < 0.02).mean()) if len(disps) else 0.0
    large_frac = float((disps >= 0.08).mean()) if len(disps) else 0.0
    is_large = (disps >= 0.08).astype(np.int64)
    is_static = (disps < 0.02).astype(np.int64)
    eval_mask = (is_large == 1) | (is_static == 1)

    head_auc = _roc_auc(is_large[eval_mask], np.asarray(head_scores)[eval_mask]) if head_signals is not None and eval_mask.any() else None
    wrench_auc = _roc_auc(is_large[eval_mask], np.asarray(wrench_scores)[eval_mask]) if wrench_signals is not None and eval_mask.any() else None
    finger_auc = _roc_auc(is_large[eval_mask], np.asarray(finger_scores)[eval_mask]) if finger_signals is not None and eval_mask.any() else None

    risks: List[str] = []
    if static_frac >= 0.35:
        risks.append(
            f"HIGH STILLNESS BIAS ({static_frac*100:.1f}% static frames): Standard MSE/flow policies will suffer "
            "amplitude compression & OOD static hallucination (Papers 1-2, 5). Always log gain_vs_hold & p_stat."
        )
    if not has_physical_wrist_cam:
        if has_camera_calibration:
            risks.append(
                "MISSING PHYSICAL WRIST CAMERA (Calibrated): Fixed-camera policies hit an OOD ceiling. "
                "Enable `CalibratedSoftWrist` (`foveator='calibrated'`) — proven to lift OOD 0% -> 22.5-25.0%."
            )
        else:
            risks.append(
                "MISSING PHYSICAL WRIST CAMERA (Uncalibrated): Enable differentiable `SpatialFoveator` "
                "(`foveator='learned_2h'` or `'learned_1h'`) with frozen DINOv2 (`frozen_backbone_forward`)."
            )
    if wrench_auc is not None and wrench_auc >= 0.62:
        risks.append(
            f"CLOSED-LOOP CAUSAL COLLAPSE WARNING (Wrench AUC={wrench_auc:.3f}): Feeding raw wrench as an input "
            "wins offline ADE but crashes in closed-loop physics (26.7% ID, Paper 7). Move wrench to `AuxModalityHead` "
            "(Aux-Only output supervision) -> +60.0 pp* cure with ZERO test-time force sensors!"
        )
    if finger_auc is not None and finger_auc >= 0.62:
        risks.append(
            f"DEXTEROUS SHORTCUT TRAP WARNING (Finger AUC={finger_auc:.3f}): Raw finger history causes OOD "
            "degradation & closed-loop collapse (3.3% ID, Papers 6-7). Use `AuxModalityHead` or `CausalModalityRegularizer`."
        )
    if head_auc is not None and head_auc >= 0.70:
        risks.append(
            f"UPSTREAM INTENT SIGNAL DETECTED (Head AUC={head_auc:.3f}): Per the Input-Output Causal Duality Law "
            "(Papers 3 & 8), feed 0.5 s causal 6-DoF head motion directly as an INPUT."
        )
    if not risks:
        risks.append("No severe Stage 0 causal or stillness anomalies detected; verify with closed-loop rollouts.")

    foveator_mode = (
        "none" if has_physical_wrist_cam else ("calibrated" if has_camera_calibration else "learned_1h")
    )
    use_aux_wrench = wrench_signals is not None
    use_aux_finger = finger_signals is not None

    if foveator_mode == "calibrated" and use_aux_wrench:
        recipe = "EquiFuse-Zero (C8 Champion): CalibratedSoftWrist + Wrench Aux-Only (0 extra cameras, 0 test-time force!)"
    elif foveator_mode != "none" and (use_aux_wrench or use_aux_finger):
        recipe = f"EquiFuse Software Eye-in-Hand ({foveator_mode}) + Aux-Only Output Supervision"
    elif foveator_mode != "none":
        recipe = f"Software Eye-in-Hand ({foveator_mode}) + Frozen Foundation Vision (dinov2_vits14)"
    elif use_aux_wrench:
        recipe = "Physical Wrist + Wrench Aux-Only Supervision (Zero-Input Contact Physics)"
    else:
        recipe = "Frozen Foundation Vision (dinov2_vits14) + Physical Wrist Cameras"

    rec_cfg: Dict[str, object] = {
        "foveator": foveator_mode,
        "freeze_vision_backbone": True,
        "aux_wrench_weight": 0.25 if use_aux_wrench else 0.0,
        "aux_finger_weight": 0.25 if use_aux_finger else 0.0,
        "strip_aux_inputs_from_batch": True,
    }

    return AuditReport(
        dataset_name=dataset_name,
        n_episodes=len(ee_positions),
        n_frames=total_frames,
        hz=hz,
        static_fraction=static_frac,
        large_motion_fraction=large_frac,
        has_physical_wrist_cam=has_physical_wrist_cam,
        has_camera_calibration=has_camera_calibration,
        head_motion_auc=head_auc,
        wrench_shortcut_auc=wrench_auc,
        finger_shortcut_auc=finger_auc,
        risk_flags=risks,
        recommended_recipe=recipe,
        recommended_config=rec_cfg,
    )


@dataclass
class EpisodeQualityScore:
    """Paper 10 Stage-0 motion quality score for a single manipulation episode."""

    episode_idx: int
    n_samples: int
    duration_s: float
    static_frac: float
    large_frac: float
    mean_disp_cm: float
    quality_score: float


def score_episode_motion(
    ee_positions: np.ndarray,
    *,
    episode_idx: int = 0,
    hz: float = 10.0,
    horizon_s: float = 1.6,
    static_thresh_m: float = 0.02,
    large_thresh_m: float = 0.08,
    static_penalty: float = 0.75,
    stride: int = 2,
) -> EpisodeQualityScore:
    """Score a single episode using the Paper 10 Effective Scaling Law Stage-0 metric.

    Computes 1.6 s horizon displacement per hand (camera frame or robot base frame):
      - static frame: displacement < 2 cm (0.02 m)
      - large-reach frame: displacement >= 8 cm (0.08 m)
      - quality_score = large_frac - 0.75 * static_frac

    Accepts ``(T, 3)`` (single-hand) or ``(T, H_hands, 3)`` (bimanual) arrays in meters.
    """
    arr = np.asarray(ee_positions, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] >= 3:
        arr = arr[:, None, :3]
    elif arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected (T, 3) or (T, hands, 3) array, got {arr.shape}")
    arr = arr[:, :, :3]
    T = arr.shape[0]
    horizon = max(1, int(round(horizon_s * hz)))
    duration_s = float(T / max(hz, 1e-6))

    if T <= horizon:
        return EpisodeQualityScore(
            episode_idx=episode_idx,
            n_samples=0,
            duration_s=duration_s,
            static_frac=1.0,
            large_frac=0.0,
            mean_disp_cm=0.0,
            quality_score=-float(static_penalty),
        )

    idx = np.arange(0, T - horizon, max(1, int(stride)))
    disp = np.linalg.norm(arr[idx + horizon] - arr[idx], axis=-1).reshape(-1)
    disp = disp[np.isfinite(disp)]
    if disp.size == 0:
        return EpisodeQualityScore(
            episode_idx=episode_idx,
            n_samples=0,
            duration_s=duration_s,
            static_frac=1.0,
            large_frac=0.0,
            mean_disp_cm=0.0,
            quality_score=-float(static_penalty),
        )

    static_frac = float((disp < static_thresh_m).mean())
    large_frac = float((disp >= large_thresh_m).mean())
    mean_disp_cm = float(disp.mean() * 100.0)
    q = float(large_frac - static_penalty * static_frac)
    return EpisodeQualityScore(
        episode_idx=episode_idx,
        n_samples=int(disp.size),
        duration_s=duration_s,
        static_frac=static_frac,
        large_frac=large_frac,
        mean_disp_cm=mean_disp_cm,
        quality_score=q,
    )


def curate_episodes_by_quality(
    episodes: Sequence[np.ndarray],
    *,
    top_fraction: float = 0.25,
    hz: float = 10.0,
    horizon_s: float = 1.6,
    static_thresh_m: float = 0.02,
    large_thresh_m: float = 0.08,
    static_penalty: float = 0.75,
    stride: int = 2,
) -> Dict[str, object]:
    """Rank episodes by Stage-0 quality score and select the top active cohort (Paper 10).

    Returns a dictionary containing:
      - ``selected_indices``: indices of top-ranked episodes (highest ``quality_score`` first)
      - ``scores``: list of ``EpisodeQualityScore`` for all episodes
      - ``total_hours`` / ``selected_hours``: raw vs. curated active hours
      - ``raw_static_frac`` / ``selected_static_frac``
      - ``raw_large_frac`` / ``selected_large_frac``
    """
    scores = [
        score_episode_motion(
            ep,
            episode_idx=i,
            hz=hz,
            horizon_s=horizon_s,
            static_thresh_m=static_thresh_m,
            large_thresh_m=large_thresh_m,
            static_penalty=static_penalty,
            stride=stride,
        )
        for i, ep in enumerate(episodes)
    ]
    ranked = sorted(scores, key=lambda s: s.quality_score, reverse=True)
    k = max(1, int(round(len(ranked) * float(top_fraction)))) if ranked else 0
    selected = ranked[:k]
    return {
        "selected_indices": [s.episode_idx for s in selected],
        "scores": scores,
        "total_hours": float(sum(s.duration_s for s in scores) / 3600.0),
        "selected_hours": float(sum(s.duration_s for s in selected) / 3600.0),
        "raw_static_frac": float(np.mean([s.static_frac for s in scores])) if scores else 0.0,
        "selected_static_frac": float(np.mean([s.static_frac for s in selected])) if selected else 0.0,
        "raw_large_frac": float(np.mean([s.large_frac for s in scores])) if scores else 0.0,
        "selected_large_frac": float(np.mean([s.large_frac for s in selected])) if selected else 0.0,
    }


def audit_dataset(
    path: str | Path,
    *,
    hz: float = 10.0,
    has_physical_wrist_cam: bool = False,
    has_camera_calibration: bool = False,
) -> AuditReport:
    """Audit a directory of `.npz` episodes (keys: `ee_pos`, optional `wrench`, `finger`, `head`)."""
    p = Path(path)
    npz_files = sorted(p.glob("*.npz")) if p.is_dir() else [p]
    if not npz_files:
        raise FileNotFoundError(f"No .npz episode files found in {p}")

    ee_list, head_list, wrench_list, finger_list = [], [], [], []
    for f in npz_files:
        d = np.load(f)
        ee_key = "ee_pos" if "ee_pos" in d else ("state" if "state" in d else list(d.keys())[0])
        ee_list.append(d[ee_key])
        if "head" in d:
            head_list.append(d["head"])
        if "wrench" in d:
            wrench_list.append(d["wrench"])
        if "finger" in d:
            finger_list.append(d["finger"])

    return audit_episodes_arrays(
        ee_list,
        dataset_name=p.name,
        hz=hz,
        has_physical_wrist_cam=has_physical_wrist_cam,
        has_camera_calibration=has_camera_calibration,
        head_signals=head_list if len(head_list) == len(ee_list) else None,
        wrench_signals=wrench_list if len(wrench_list) == len(ee_list) else None,
        finger_signals=finger_list if len(finger_list) == len(ee_list) else None,
    )


def _make_demo_report() -> AuditReport:
    rng = np.random.default_rng(0)
    ee_eps, wrench_eps, finger_eps = [], [], []
    for _ in range(12):
        T = 80
        ee = np.zeros((T, 3), dtype=np.float64)
        wr = rng.normal(0.0, 0.05, size=(T, 6))
        fg = rng.normal(0.0, 0.02, size=(T, 12))
        # 45% static pause then reach
        for t in range(36, T):
            alpha = min(1.0, (t - 36) / 20.0)
            ee[t] = np.array([0.22 * alpha, 0.14 * alpha, 0.08 * np.sin(np.pi * alpha)])
        # Action-coupled contact wrench & finger pre-shaping surge around reach
        wr[31:55] += rng.normal(0.0, 0.45, size=(24, 6))
        fg[30:50] += rng.normal(0.0, 0.30, size=(20, 12))
        ee_eps.append(ee)
        wrench_eps.append(wr)
        finger_eps.append(fg)
    return audit_episodes_arrays(
        ee_eps,
        dataset_name="demo_fixed_camera_robot",
        hz=10.0,
        has_physical_wrist_cam=False,
        has_camera_calibration=True,
        wrench_signals=wrench_eps,
        finger_signals=finger_eps,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="equifuse-audit",
        description="Stage 0 Embodied Data Auditor (OpenFindings Papers 1-8 | dataclue.app)",
    )
    parser.add_argument("path", nargs="?", help="Path to directory of .npz episode files (or use --demo)")
    parser.add_argument("--demo", action="store_true", help="Run a built-in synthetic fixed-camera robot audit demo")
    parser.add_argument("--hz", type=float, default=10.0, help="Episode sampling frequency in Hz (default: 10.0)")
    parser.add_argument("--has-wrist-cam", action="store_true", help="Set if robot has physical eye-in-hand wrist cameras")
    parser.add_argument("--calibrated", action="store_true", help="Set if fixed camera intrinsics/extrinsics are calibrated")
    parser.add_argument("--json", action="store_true", help="Output raw JSON instead of Markdown")
    args = parser.parse_args(argv)

    if args.demo or not args.path:
        report = _make_demo_report()
    else:
        report = audit_dataset(
            args.path,
            hz=args.hz,
            has_physical_wrist_cam=args.has_wrist_cam,
            has_camera_calibration=args.calibrated,
        )

    if args.json:
        print(json.dumps(asdict(report), indent=2))
    else:
        print(report.to_markdown())


if __name__ == "__main__":
    main()
