"""
Stage 4 Login-Node Statistical Analysis, Systems Benchmark Aggregator, and
Publication/Presentation Figure Generator (Zero GPU Required).

Reads completed outputs from:
  - results/stage4/              (main Stage 4 arms, ablations, shuffled controls)
  - results/stage4_scaling/      (optional DDP scaling, communication & convergence runs)
  - results/personalized/        (Sanity, Arm A, Arm B from Stages 1-3)
  - results/shallowconvnet/      (4-seed ShallowConvNet baseline)
  - stage4/logs/                 (optional nvidia-smi CSV logs from SLURM runs)

Writes:
  - results/stage4/tables/*.csv
  - results/stage4/figures/*.png (240 dpi) and *.pdf (vector)
  - results/stage4/stage4_summary.txt

Usage (on Perlmutter login node):
    module load pytorch/2.8.0
    python stage4/analyze_stage4.py
"""

import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)

RES_S4 = os.environ.get("STAGE4_RESULTS_ROOT") or os.path.join(REPO_ROOT, "results", "stage4")
RES_SCALING = os.environ.get("STAGE4_SCALING_ROOT") or os.path.join(REPO_ROOT, "results", "stage4_scaling")
RES_PERS = os.path.join(REPO_ROOT, "results", "personalized")
RES_BASE = os.path.join(REPO_ROOT, "results", "shallowconvnet")
LOG_DIR = os.path.join(SCRIPT_DIR, "logs")

OUT_TBL = os.path.join(RES_S4, "tables")
OUT_FIG = os.path.join(RES_S4, "figures")

JOINT_OF = {
    "HOC": "Hand",
    "WFE": "Wrist", "WAA": "Wrist",
    "EPS": "Elbow", "EFE": "Elbow",
    "SPS": "Shoulder", "SAA": "Shoulder", "SFE": "Shoulder",
}
WINDOWS = [800, 1500, 3000, 4000]


def pair_type(pair_str):
    a, b = pair_str.split("/")
    return "within-joint" if JOINT_OF[a] == JOINT_OF[b] else "between-joint"


def wolpaw_itr_bpm(acc_pct, time_s, n_classes):
    """Wolpaw information transfer rate (bits/min) for N-class accuracy (%) and time (s)."""
    p = max(1e-6, min(1.0 - 1e-6, float(acc_pct) / 100.0))
    if p <= 1.0 / n_classes:
        return 0.0
    b = (
        math.log2(n_classes)
        + p * math.log2(p)
        + (1.0 - p) * math.log2((1.0 - p) / (n_classes - 1.0))
    )
    return max(0.0, b * (60.0 / max(float(time_s), 1e-6)))


_SIGNS_CACHE = {}


def sign_flip_p(d):
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n == 0:
        return float("nan")
    obs = abs(d.mean())
    if n not in _SIGNS_CACHE:
        if n <= 20:
            _SIGNS_CACHE[n] = (((np.arange(2 ** n, dtype=np.int32)[:, None] >> np.arange(n)) & 1) * 2 - 1).astype(np.float32)
        else:
            _SIGNS_CACHE[n] = np.random.RandomState(0).choice([-1.0, 1.0], size=(100000, n)).astype(np.float32)
    signs = _SIGNS_CACHE[n]
    means = (signs @ d.astype(np.float32)) / float(n)
    return float((np.abs(means) >= obs - 1e-6).mean())


def bootstrap_ci(d, n_boot=10000, seed=42):
    d = np.asarray(d, dtype=float)
    if len(d) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def load_4seed_baseline_pairs():
    dirs = [
        os.path.join(RES_BASE, "job-61441374", "tables"),
        os.path.join(RES_BASE, "array-62018478", "seed-100042"),
        os.path.join(RES_BASE, "array-62018478", "seed-200042"),
        os.path.join(RES_BASE, "array-62018478", "seed-300042"),
    ]
    dfs = []
    for i, d in enumerate(dirs):
        p = os.path.join(d, "all_pairs_per_subject.csv")
        if not os.path.exists(p):
            return None
        df = pd.read_csv(p)
        dfs.append(
            df.set_index(["pair", "subject", "window_ms"])[["accuracy"]].rename(
                columns={"accuracy": f"seed_{i}"}
            )
        )
    b = pd.concat(dfs, axis=1, join="inner")
    b["baseline"] = b.mean(axis=1)
    return b.reset_index()


def save_fig(fig, name):
    os.makedirs(OUT_FIG, exist_ok=True)
    fig.savefig(os.path.join(OUT_FIG, f"{name}.png"), dpi=240, bbox_inches="tight")
    fig.savefig(os.path.join(OUT_FIG, f"{name}.pdf"), bbox_inches="tight")
    plt.close(fig)


def summarize_stage4_folder(label, folder_path):
    """Extract 8-class, 4-class, and 28-pair fixed-window + cascade + ITR rows."""
    rows = []
    task_specs = [
        ("8-class", 8, "task_8class_per_subject.csv", "cascade_8class.csv"),
        ("4-joint", 4, "task_4joint_per_subject.csv", "cascade_4joint.csv"),
        ("28-pair", 2, "all_pairs_per_subject.csv", "cascade.csv"),
    ]
    for task_name, n_cls, subj_csv, casc_csv in task_specs:
        sp = os.path.join(folder_path, subj_csv)
        cp = os.path.join(folder_path, casc_csv)
        if not os.path.exists(sp):
            continue
        df_s = pd.read_csv(sp)
        for w in sorted(df_s["window_ms"].unique()):
            acc = float(df_s[df_s["window_ms"] == w]["accuracy"].mean())
            rows.append(
                dict(
                    arm=label,
                    task=task_name,
                    eval_mode=f"fixed_{int(w)}ms",
                    window_ms=float(w),
                    accuracy_pct=round(acc, 3),
                    decision_ms=float(w),
                    itr_imagery_bpm=round(wolpaw_itr_bpm(acc, w / 1000.0, n_cls), 3),
                    itr_with_2s_cue_bpm=round(wolpaw_itr_bpm(acc, w / 1000.0 + 2.0, n_cls), 3),
                )
            )
        if os.path.exists(cp):
            cdf = pd.read_csv(cp)
            acc_ee = float(100.0 * cdf["n_correct"].sum() / max(cdf["n_test"].sum(), 1))
            acc_full = float(100.0 * cdf["n_correct_no_exit"].sum() / max(cdf["n_test"].sum(), 1))
            dec_ms = float(cdf["mean_decision_ms"].mean())
            rows.append(
                dict(
                    arm=label,
                    task=task_name,
                    eval_mode="cascade_early_exit",
                    window_ms=dec_ms,
                    accuracy_pct=round(acc_ee, 3),
                    decision_ms=round(dec_ms, 1),
                    itr_imagery_bpm=round(wolpaw_itr_bpm(acc_ee, dec_ms / 1000.0, n_cls), 3),
                    itr_with_2s_cue_bpm=round(wolpaw_itr_bpm(acc_ee, dec_ms / 1000.0 + 2.0, n_cls), 3),
                )
            )
            rows.append(
                dict(
                    arm=label,
                    task=task_name,
                    eval_mode="cascade_full_4000ms",
                    window_ms=4000.0,
                    accuracy_pct=round(acc_full, 3),
                    decision_ms=4000.0,
                    itr_imagery_bpm=round(wolpaw_itr_bpm(acc_full, 4.0, n_cls), 3),
                    itr_with_2s_cue_bpm=round(wolpaw_itr_bpm(acc_full, 6.0, n_cls), 3),
                )
            )
    return rows


def compute_paired_stats(df_new, df_ref, task_name, arm_label, ref_label):
    """Paired per-subject deltas, 95% bootstrap CIs, improved counts, and sign-flip p."""
    out = []
    if task_name == "28-pair":
        s_new = df_new.groupby(["window_ms", "subject"])["accuracy"].mean().reset_index()
        s_ref = df_ref.groupby(["window_ms", "subject"])["accuracy"].mean().reset_index()
    else:
        s_new = df_new[["window_ms", "subject", "accuracy"]].copy()
        s_ref = df_ref[["window_ms", "subject", "accuracy"]].copy()

    m = s_new.merge(s_ref, on=["window_ms", "subject"], suffixes=("_new", "_ref"))
    for w, gw in m.groupby("window_ms"):
        gw = gw.sort_values("subject")
        d = (gw["accuracy_new"] - gw["accuracy_ref"]).to_numpy()
        lo, hi = bootstrap_ci(d)
        out.append(
            dict(
                task=task_name,
                comparison=f"{arm_label} vs. {ref_label}",
                window_ms=int(w),
                ref_pct=round(float(gw["accuracy_ref"].mean()), 3),
                arm_pct=round(float(gw["accuracy_new"].mean()), 3),
                mean_delta_pp=round(float(d.mean()), 3),
                ci95_low_pp=round(lo, 3),
                ci95_high_pp=round(hi, 3),
                subjects_improved=f"{int((d > 0).sum())}/{len(d)}",
                p_value=round(sign_flip_p(d), 4),
            )
        )
    return out


def parse_gpu_logs():
    """Summarize any 10-second nvidia-smi telemetry CSVs under stage4/logs/."""
    rows = []
    for path in sorted(glob.glob(os.path.join(LOG_DIR, "gpu_usage_*.csv"))):
        try:
            df = pd.read_csv(path, skipinitialspace=True)
            if df.empty:
                continue
            util_col = [c for c in df.columns if "utilization.gpu" in c][0]
            mem_col = [c for c in df.columns if "memory.used" in c][0]
            pow_col = [c for c in df.columns if "power.draw" in c][0]
            tmp_col = [c for c in df.columns if "temperature.gpu" in c][0]

            u = pd.to_numeric(df[util_col], errors="coerce").dropna()
            m = pd.to_numeric(df[mem_col], errors="coerce").dropna()
            p = pd.to_numeric(df[pow_col], errors="coerce").dropna()
            t = pd.to_numeric(df[tmp_col], errors="coerce").dropna()
            # 10s sampling interval -> energy Wh = mean_W * (n_samples * 10 / 3600)
            # Note: if multiple GPUs are logged per timestamp, sum over all rows * 10s / 3600 / 1000 = kWh
            kwh = float(p.sum() * (10.0 / 3600.0) / 1000.0)
            rows.append(
                dict(
                    log_file=os.path.basename(path),
                    samples=len(df),
                    gpu_util_mean_pct=round(float(u.mean()), 2),
                    gpu_util_max_pct=round(float(u.max()), 2),
                    vram_mean_mib=round(float(m.mean()), 1),
                    vram_peak_mib=round(float(m.max()), 1),
                    power_mean_w=round(float(p.mean()), 1),
                    power_max_w=round(float(p.max()), 1),
                    temp_mean_c=round(float(t.mean()), 1),
                    est_energy_kwh=round(kwh, 4),
                )
            )
        except Exception:
            continue
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT_TBL, exist_ok=True)
    os.makedirs(OUT_FIG, exist_ok=True)

    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    # Discover completed Stage 4 variant directories
    known_order = [
        ("Single-Subject (no EA)", "single_subject_noea"),
        ("Single-Subject (+EA)", "single_subject_ea"),
        ("Stage 4: Shared Backbone Only", "shared_only"),
        ("Stage 4: Spatial Adapter Only", "adapter_only"),
        ("Stage 4: Latency Offset Only", "offset_only"),
        ("Stage 4: FiLM Only (2 scalars)", "film_only"),
        ("Stage 4: Full (Arm A3)", "full"),
        ("Stage 4: Full (Arm A3)", "full_with_pairft"),
        ("Stage 4: Full (no EA)", "full_noea"),
        ("Stage 4: Full (no EA)", "full_noea_with_pairft"),
        ("Stage 4: Full + Sparsity", "full_sparsity"),
        ("Stage 4: Full + Theta (3 scalars)", "full_theta"),
        ("Control: Shuffled FiLM (Full)", "shuffled_film"),
        ("Control: Shuffled FiLM (FiLM-only)", "shuffled_film_only"),
        ("Control: Shuffled Theta", "shuffled_theta"),
    ]
    available = []
    seen_full = False
    seen_full_noea = False
    if os.path.isdir(RES_S4):
        for label, sub in known_order:
            p = os.path.join(RES_S4, sub)
            if os.path.exists(os.path.join(p, "task_8class_per_subject.csv")):
                if sub in ("full", "full_with_pairft"):
                    if not seen_full:
                        available.append((label, sub, p))
                        seen_full = True
                elif sub in ("full_noea", "full_noea_with_pairft"):
                    if not seen_full_noea:
                        available.append((label, sub, p))
                        seen_full_noea = True
                else:
                    available.append((label, sub, p))
                ft_p = os.path.join(p, "pair_finetuned")
                if os.path.exists(os.path.join(ft_p, "all_pairs_per_subject.csv")):
                    available.append((f"{label} [Pair-FT]", f"{sub}_pairft", ft_p))

    has_scaling = os.path.isdir(RES_SCALING) and any(
        os.path.exists(os.path.join(RES_SCALING, d, "ddp_telemetry.csv"))
        for d in os.listdir(RES_SCALING)
    )
    if not available and not has_scaling:
        print(f"No completed Stage 4 runs found under {RES_S4} or {RES_SCALING} yet.")
        print("Run `stage4/run_stage4.py` (or submit `stage4/slurm/submit_stage4_main.sh`), then re-run this script.")
        return

    # ------------------------------------------------------------------
    # 1. Main Progression & Multi-Task Summary Table
    # ------------------------------------------------------------------
    all_summary_rows = []
    base_pairs = load_4seed_baseline_pairs()
    if base_pairs is not None:
        for w in WINDOWS:
            acc = float(base_pairs[base_pairs["window_ms"] == w]["baseline"].mean())
            all_summary_rows.append(
                dict(
                    arm="Baseline 4-seed (A0)",
                    task="28-pair",
                    eval_mode=f"fixed_{w}ms",
                    window_ms=float(w),
                    accuracy_pct=round(acc, 3),
                    decision_ms=float(w),
                    itr_imagery_bpm=round(wolpaw_itr_bpm(acc, w / 1000.0, 2), 3),
                    itr_with_2s_cue_bpm=round(wolpaw_itr_bpm(acc, w / 1000.0 + 2.0, 2), 3),
                )
            )

    for prev_label, prev_dir in [
        ("Arm A (Stage 1-2 Search)", os.path.join(RES_PERS, "mi_cmp_personalized")),
        ("Arm B (Stage 1-2 + 8-class Init)", os.path.join(RES_PERS, "mi_cmp_personalized_ft8")),
    ]:
        sp = os.path.join(prev_dir, "all_pairs_per_subject.csv")
        cp = os.path.join(prev_dir, "cascade.csv")
        if os.path.exists(sp):
            dfp = pd.read_csv(sp)
            for w in WINDOWS:
                acc = float(dfp[dfp["window_ms"] == w]["accuracy"].mean())
                all_summary_rows.append(
                    dict(
                        arm=prev_label, task="28-pair", eval_mode=f"fixed_{w}ms",
                        window_ms=float(w), accuracy_pct=round(acc, 3), decision_ms=float(w),
                        itr_imagery_bpm=round(wolpaw_itr_bpm(acc, w / 1000.0, 2), 3),
                        itr_with_2s_cue_bpm=round(wolpaw_itr_bpm(acc, w / 1000.0 + 2.0, 2), 3),
                    )
                )
        if os.path.exists(cp):
            cdf = pd.read_csv(cp)
            acc_ee = float(100.0 * cdf["n_correct"].sum() / cdf["n_test"].sum())
            acc_full = float(100.0 * cdf["n_correct_no_exit"].sum() / cdf["n_test"].sum())
            dms = float(cdf["mean_decision_ms"].mean())
            all_summary_rows.append(
                dict(
                    arm=prev_label, task="28-pair", eval_mode="cascade_early_exit",
                    window_ms=dms, accuracy_pct=round(acc_ee, 3), decision_ms=round(dms, 1),
                    itr_imagery_bpm=round(wolpaw_itr_bpm(acc_ee, dms / 1000.0, 2), 3),
                    itr_with_2s_cue_bpm=round(wolpaw_itr_bpm(acc_ee, dms / 1000.0 + 2.0, 2), 3),
                )
            )
            all_summary_rows.append(
                dict(
                    arm=prev_label, task="28-pair", eval_mode="cascade_full_4000ms",
                    window_ms=4000.0, accuracy_pct=round(acc_full, 3), decision_ms=4000.0,
                    itr_imagery_bpm=round(wolpaw_itr_bpm(acc_full, 4.0, 2), 3),
                    itr_with_2s_cue_bpm=round(wolpaw_itr_bpm(acc_full, 6.0, 2), 3),
                )
            )

    for label, sub, path in available:
        if sub.endswith("_pairft"):
            # Pair-finetuned folder contains 28-pair tables only
            dfp = pd.read_csv(os.path.join(path, "all_pairs_per_subject.csv"))
            for w in sorted(dfp["window_ms"].unique()):
                acc = float(dfp[dfp["window_ms"] == w]["accuracy"].mean())
                all_summary_rows.append(
                    dict(
                        arm=label, task="28-pair", eval_mode=f"fixed_{int(w)}ms",
                        window_ms=float(w), accuracy_pct=round(acc, 3), decision_ms=float(w),
                        itr_imagery_bpm=round(wolpaw_itr_bpm(acc, w / 1000.0, 2), 3),
                        itr_with_2s_cue_bpm=round(wolpaw_itr_bpm(acc, w / 1000.0 + 2.0, 2), 3),
                    )
                )
            cp = os.path.join(path, "cascade.csv")
            if os.path.exists(cp):
                cdf = pd.read_csv(cp)
                acc_ee = float(100.0 * cdf["n_correct"].sum() / cdf["n_test"].sum())
                acc_full = float(100.0 * cdf["n_correct_no_exit"].sum() / cdf["n_test"].sum())
                dms = float(cdf["mean_decision_ms"].mean())
                all_summary_rows.append(
                    dict(
                        arm=label, task="28-pair", eval_mode="cascade_early_exit",
                        window_ms=dms, accuracy_pct=round(acc_ee, 3), decision_ms=round(dms, 1),
                        itr_imagery_bpm=round(wolpaw_itr_bpm(acc_ee, dms / 1000.0, 2), 3),
                        itr_with_2s_cue_bpm=round(wolpaw_itr_bpm(acc_ee, dms / 1000.0 + 2.0, 2), 3),
                    )
                )
                all_summary_rows.append(
                    dict(
                        arm=label, task="28-pair", eval_mode="cascade_full_4000ms",
                        window_ms=4000.0, accuracy_pct=round(acc_full, 3), decision_ms=4000.0,
                        itr_imagery_bpm=round(wolpaw_itr_bpm(acc_full, 4.0, 2), 3),
                        itr_with_2s_cue_bpm=round(wolpaw_itr_bpm(acc_full, 6.0, 2), 3),
                    )
                )
        else:
            all_summary_rows.extend(summarize_stage4_folder(label, path))

    df_t1 = pd.DataFrame(all_summary_rows)
    df_t1.to_csv(os.path.join(OUT_TBL, "table1_main_arms_all_tasks.csv"), index=False)
    log("=== 1. MULTI-TASK ACCURACY, DECISION TIME & WOLPAW ITR ===")
    log(df_t1.to_string(index=False))

    # ------------------------------------------------------------------
    # 2. Paired Deltas, 95% Bootstrap CIs & Sign-Flip Permutation Tests
    # ------------------------------------------------------------------
    path_by_sub = {sub: (label, p) for label, sub, p in available}
    stat_rows = []

    # Compare Stage 4 Full (and ablations) against Single-Subject, Shared-Only, Baseline 4-seed, and Arm B
    non_ft_subs = [sub for _, sub, _ in available if not sub.endswith("_pairft")]
    if "full" in path_by_sub:
        headline_sub = "full"
    elif "full_with_pairft" in path_by_sub:
        headline_sub = "full_with_pairft"
    elif non_ft_subs:
        headline_sub = non_ft_subs[-1]
    else:
        headline_sub = None

    if headline_sub is not None:
        h_label, h_path = path_by_sub[headline_sub]
    else:
        h_label, h_path = "Stage 4: Full (Arm A3)", ""

    if h_path and base_pairs is not None and os.path.exists(os.path.join(h_path, "all_pairs_per_subject.csv")):
        df_hp = pd.read_csv(os.path.join(h_path, "all_pairs_per_subject.csv"))
        ref_b = base_pairs.rename(columns={"baseline": "accuracy"})
        stat_rows.extend(compute_paired_stats(df_hp, ref_b, "28-pair", h_label, "Baseline 4-seed"))

    arm_b_csv = os.path.join(RES_PERS, "mi_cmp_personalized_ft8", "all_pairs_per_subject.csv")
    if h_path and os.path.exists(arm_b_csv) and os.path.exists(os.path.join(h_path, "all_pairs_per_subject.csv")):
        df_hp = pd.read_csv(os.path.join(h_path, "all_pairs_per_subject.csv"))
        stat_rows.extend(compute_paired_stats(df_hp, pd.read_csv(arm_b_csv), "28-pair", h_label, "Arm B (init 8class)"))

    # Also evaluate Pair-FT variant against Baseline 4-seed and Arm B if present
    for ft_sub in [sub for _, sub, _ in available if sub.endswith("_pairft")]:
        ft_label, ft_path = path_by_sub[ft_sub]
        df_ftp = pd.read_csv(os.path.join(ft_path, "all_pairs_per_subject.csv"))
        if base_pairs is not None:
            stat_rows.extend(compute_paired_stats(df_ftp, base_pairs.rename(columns={"baseline": "accuracy"}), "28-pair", ft_label, "Baseline 4-seed"))
        if os.path.exists(arm_b_csv):
            stat_rows.extend(compute_paired_stats(df_ftp, pd.read_csv(arm_b_csv), "28-pair", ft_label, "Arm B (init 8class)"))

    for ref_sub in ["single_subject_noea", "single_subject_ea", "shared_only"]:
        if ref_sub in path_by_sub and ref_sub != headline_sub:
            r_label, r_path = path_by_sub[ref_sub]
            for tname, fn in [
                ("8-class", "task_8class_per_subject.csv"),
                ("4-joint", "task_4joint_per_subject.csv"),
                ("28-pair", "all_pairs_per_subject.csv"),
            ]:
                p1, p2 = os.path.join(h_path, fn), os.path.join(r_path, fn)
                if os.path.exists(p1) and os.path.exists(p2):
                    stat_rows.extend(compute_paired_stats(pd.read_csv(p1), pd.read_csv(p2), tname, h_label, r_label))

    # Shuffled-scalar control checks (Proposal p. 10)
    for real_s, shuf_s in [
        ("full", "shuffled_film"),
        ("film_only", "shuffled_film_only"),
        ("full_theta", "shuffled_theta"),
    ]:
        if real_s in path_by_sub and shuf_s in path_by_sub:
            rl, rp = path_by_sub[real_s]
            sl, sp = path_by_sub[shuf_s]
            for tname, fn in [("8-class", "task_8class_per_subject.csv"), ("28-pair", "all_pairs_per_subject.csv")]:
                stat_rows.extend(
                    compute_paired_stats(
                        pd.read_csv(os.path.join(rp, fn)),
                        pd.read_csv(os.path.join(sp, fn)),
                        tname, rl, sl,
                    )
                )

    # Additional Stage 4 (no EA) & Pair-FT attribution checks
    if "full_noea" in path_by_sub:
        nl, np_dir = path_by_sub["full_noea"]
        for ref_sub in ["full", "single_subject_noea"]:
            if ref_sub in path_by_sub:
                rl, rp = path_by_sub[ref_sub]
                for tname, fn in [
                    ("8-class", "task_8class_per_subject.csv"),
                    ("4-joint", "task_4joint_per_subject.csv"),
                    ("28-pair", "all_pairs_per_subject.csv"),
                ]:
                    p1, p2 = os.path.join(np_dir, fn), os.path.join(rp, fn)
                    if os.path.exists(p1) and os.path.exists(p2):
                        stat_rows.extend(compute_paired_stats(pd.read_csv(p1), pd.read_csv(p2), tname, nl, rl))
        for ft_noea in ["full_noea_pairft", "full_noea_with_pairft_pairft"]:
            if ft_noea in path_by_sub:
                ftl, ftp = path_by_sub[ft_noea]
                p1 = os.path.join(ftp, "all_pairs_per_subject.csv")
                p2 = os.path.join(np_dir, "all_pairs_per_subject.csv")
                if os.path.exists(p1) and os.path.exists(p2):
                    stat_rows.extend(compute_paired_stats(pd.read_csv(p1), pd.read_csv(p2), "28-pair", ftl, nl))
                break

    if stat_rows:
        df_t2 = pd.DataFrame(stat_rows)
        df_t2.to_csv(os.path.join(OUT_TBL, "table2_paired_deltas_and_stats.csv"), index=False)
        log("\n=== 2. PAIRED SUBJECT DELTAS, 95% BOOTSTRAP CIs & PERMUTATION TESTS ===")
        log(df_t2.to_string(index=False))

    # ------------------------------------------------------------------
    # 3. Ablations & Controls Pivot Table (4000 ms & Cascade)
    # ------------------------------------------------------------------
    abl_rows = []
    for label, sub, p in available:
        if sub.endswith("_pairft"):
            continue
        df8 = pd.read_csv(os.path.join(p, "task_8class_per_subject.csv"))
        df4 = pd.read_csv(os.path.join(p, "task_4joint_per_subject.csv"))
        df2 = pd.read_csv(os.path.join(p, "all_pairs_per_subject.csv"))
        c8 = pd.read_csv(os.path.join(p, "cascade_8class.csv"))
        c2 = pd.read_csv(os.path.join(p, "cascade.csv"))

        w_last = int(df8["window_ms"].max())
        abl_rows.append(
            dict(
                variant=sub,
                label=label,
                acc_8class_last_win=round(float(df8[df8["window_ms"] == w_last]["accuracy"].mean()), 3),
                acc_8class_cascade_full=round(float(100.0 * c8["n_correct_no_exit"].sum() / c8["n_test"].sum()), 3),
                acc_8class_cascade_ee=round(float(100.0 * c8["n_correct"].sum() / c8["n_test"].sum()), 3),
                dec_ms_8class=round(float(c8["mean_decision_ms"].mean()), 1),
                acc_4joint_last_win=round(float(df4[df4["window_ms"] == w_last]["accuracy"].mean()), 3),
                acc_28pair_last_win=round(float(df2[df2["window_ms"] == w_last]["accuracy"].mean()), 3),
                acc_28pair_cascade_full=round(float(100.0 * c2["n_correct_no_exit"].sum() / c2["n_test"].sum()), 3),
                val_minus_test_8class_pp=round(float(df8[df8["window_ms"] == w_last]["val_minus_test_gap_pp"].mean()), 3),
            )
        )
    df_t3 = pd.DataFrame(abl_rows)
    if not df_t3.empty:
        df_t3.to_csv(os.path.join(OUT_TBL, "table3_ablations_and_shuffled_controls.csv"), index=False)
        log("\n=== 3. STAGE 4 ABLATIONS, CONTROLS & GENERALIZATION GAP ===")
        log(df_t3.to_string(index=False))

    # ------------------------------------------------------------------
    # 4. Within-Joint vs Between-Joint Breakdown on Key Stage 4 Arms
    # ------------------------------------------------------------------
    wj_candidates = []
    for cand_sub in ["full_noea_pairft", "full_noea_with_pairft_pairft", "full_noea", "full_pairft", "full_with_pairft_pairft", "full"]:
        if cand_sub in path_by_sub:
            cl, cp_dir = path_by_sub[cand_sub]
            if cl not in [x[0] for x in wj_candidates] and os.path.exists(os.path.join(cp_dir, "all_pairs_per_subject.csv")):
                wj_candidates.append((cl, cp_dir))
    if wj_candidates and base_pairs is not None:
        wj_rows = []
        for arm_lbl, arm_dir in wj_candidates:
            df_hp = pd.read_csv(os.path.join(arm_dir, "all_pairs_per_subject.csv"))
            mj = df_hp.merge(base_pairs[["pair", "subject", "window_ms", "baseline"]], on=["pair", "subject", "window_ms"])
            mj["pair_type"] = mj["pair"].map(pair_type)
            mj["delta_pp"] = mj["accuracy"] - mj["baseline"]
            for w in sorted(mj["window_ms"].unique()):
                for pt in ["within-joint", "between-joint"]:
                    sub_df = mj[(mj["window_ms"] == w) & (mj["pair_type"] == pt)]
                    if sub_df.empty:
                        continue
                    s_means = sub_df.groupby("subject")[["baseline", "accuracy", "delta_pp"]].mean()
                    d = s_means["delta_pp"].to_numpy()
                    lo, hi = bootstrap_ci(d)
                    wj_rows.append(
                        dict(
                            arm=arm_lbl,
                            window_ms=int(w),
                            pair_type=pt,
                            n_pairs=int(sub_df["pair"].nunique()),
                            baseline_pct=round(float(s_means["baseline"].mean()), 3),
                            stage4_pct=round(float(s_means["accuracy"].mean()), 3),
                            delta_pp=round(float(d.mean()), 3),
                            ci95_low_pp=round(lo, 3),
                            ci95_high_pp=round(hi, 3),
                            subjects_improved=f"{int((d > 0).sum())}/{len(d)}",
                            p_value=round(sign_flip_p(d), 4),
                        )
                    )
        df_t4 = pd.DataFrame(wj_rows)
        df_t4.to_csv(os.path.join(OUT_TBL, "table4_within_vs_between_joint.csv"), index=False)
        log("\n=== 4. WITHIN-JOINT vs. BETWEEN-JOINT BREAKDOWN (STAGE 4 vs. 4-SEED BASELINE) ===")
        log(df_t4.to_string(index=False))

    # ------------------------------------------------------------------
    # 5. Distributed Systems: Scaling, Communication Reduction & Telemetry
    # ------------------------------------------------------------------
    sys_dirs = []
    for _, sub, p in available:
        if not sub.endswith("_pairft") and os.path.exists(os.path.join(p, "ddp_telemetry.csv")):
            sys_dirs.append((f"main/{sub}", p))
    if os.path.isdir(RES_SCALING):
        for name in sorted(os.listdir(RES_SCALING)):
            p = os.path.join(RES_SCALING, name)
            if os.path.exists(os.path.join(p, "ddp_telemetry.csv")):
                sys_dirs.append((f"scaling/{name}", p))

    sys_rows = []
    for run_name, p in sys_dirs:
        tdf = pd.read_csv(os.path.join(p, "ddp_telemetry.csv"))
        df8_p = os.path.join(p, "task_8class_per_subject.csv")
        mean_acc8 = float(pd.read_csv(df8_p)["accuracy"].mean()) if os.path.exists(df8_p) else float("nan")
        sys_rows.append(
            dict(
                run=run_name,
                world_size=int(tdf["world_size"].iloc[0]),
                comm_mode=str(tdf["comm_mode"].iloc[0]),
                batching_mode=str(tdf["batching_mode"].iloc[0]),
                total_wall_sec=round(float(tdf["wall_sec"].sum()), 2),
                train_compute_comm_sec=round(float(tdf["train_compute_comm_sec"].sum()), 2),
                mean_samples_per_sec=round(float(tdf["samples_per_sec_global"].mean()), 1),
                mean_epochs_per_sec=round(float(tdf["epochs_per_sec"].mean()), 3),
                total_allreduce_calls=int(tdf["num_allreduce_calls"].sum()),
                total_allreduce_mb=round(float(tdf["total_allreduce_mb"].sum()), 3),
                full_equiv_allreduce_mb=round(float(tdf["full_model_equiv_allreduce_mb"].sum()), 3),
                saved_allreduce_mb=round(float(tdf["saved_allreduce_mb"].sum()), 3),
                comm_reduction_pct=round(float(tdf["comm_reduction_pct"].iloc[0]), 2),
                rank_locality_verified=bool(tdf["rank_locality_verified_all_ranks"].all()),
                peak_vram_mib=round(float(tdf["peak_vram_mib"].max()), 1),
                mean_8class_acc_pct=round(mean_acc8, 3),
            )
        )
    df_t5 = pd.DataFrame(sys_rows)
    existing_t5_path = os.path.join(OUT_TBL, "table5_ddp_scaling_comm_and_telemetry.csv")
    if (df_t5.empty or not df_t5["run"].str.startswith("scaling/").any()) and os.path.exists(existing_t5_path):
        prev_t5 = pd.read_csv(existing_t5_path)
        prev_sc = prev_t5[prev_t5["run"].astype(str).str.startswith("scaling/")]
        if not prev_sc.empty:
            drop_cols = [c for c in ("speedup_vs_w1", "parallel_efficiency_pct") if c in prev_sc.columns]
            df_t5 = pd.concat([df_t5, prev_sc.drop(columns=drop_cols)], ignore_index=True)
    if not df_t5.empty:
        is_sc = df_t5["run"].str.startswith("scaling/")
        df_t5 = pd.concat(
            [df_t5[~is_sc], df_t5[is_sc].sort_values(["world_size", "run"])],
            ignore_index=True,
        )
        # Compute speedup relative to W=1 scaling baseline if present
        w1_mask = (df_t5["run"].str.startswith("scaling/")) & (df_t5["world_size"] == 1)
        if w1_mask.any():
            base_sec = float(df_t5[w1_mask]["train_compute_comm_sec"].iloc[0])
            df_t5["speedup_vs_w1"] = (base_sec / df_t5["train_compute_comm_sec"].clip(lower=1e-6)).round(2)
            df_t5["parallel_efficiency_pct"] = (100.0 * df_t5["speedup_vs_w1"] / df_t5["world_size"]).round(1)
        df_t5.to_csv(os.path.join(OUT_TBL, "table5_ddp_scaling_comm_and_telemetry.csv"), index=False)
        log("\n=== 5. DISTRIBUTED DDP SCALING, COMMUNICATION & RANK-LOCALITY TELEMETRY ===")
        log(df_t5.to_string(index=False))

    gpu_df = parse_gpu_logs()
    if not gpu_df.empty:
        gpu_df.to_csv(os.path.join(OUT_TBL, "table5b_nvidia_smi_hardware_telemetry.csv"), index=False)
        log("\n=== 5b. NVIDIA-SMI HARDWARE TELEMETRY (UTILIZATION, VRAM, POWER, ENERGY) ===")
        log(gpu_df.to_string(index=False))

    # ------------------------------------------------------------------
    # 6. Per-Subject Learned Private Parameters Summary
    # ------------------------------------------------------------------
    priv_frames = []
    for p_key in ["full_noea", "full"]:
        if p_key in path_by_sub:
            plbl, pdir = path_by_sub[p_key]
            pcsv = os.path.join(pdir, "learned_private_params.csv")
            if os.path.exists(pcsv):
                pdf = pd.read_csv(pcsv)
                w_max = pdf["window_ms"].max()
                p_sub = (
                    pdf[pdf["window_ms"] == w_max]
                    .groupby("subject", as_index=False)
                    .agg(
                        latency_offset_ms_mean=("latency_offset_ms", "mean"),
                        latency_offset_ms_sd=("latency_offset_ms", "std"),
                        adapter_fro_norm_mean=("adapter_fro_norm", "mean"),
                        raw_slow_snr=("raw_slow_snr", "mean"),
                        raw_ipsi_contra=("raw_ipsi_contra", "mean"),
                    )
                    .round(4)
                )
                p_sub.insert(0, "arm", plbl)
                priv_frames.append((plbl, int(w_max), p_sub))
    if priv_frames:
        df_t6 = pd.concat([x[2] for x in priv_frames], ignore_index=True)
        df_t6.to_csv(os.path.join(OUT_TBL, "table6_learned_private_parameters.csv"), index=False)
        log(f"\n=== 6. LEARNED PRIVATE PARAMETERS PER SUBJECT (@ {priv_frames[0][1]} ms) ===")
        log(df_t6.to_string(index=False))

    # ==================================================================
    # PUBLICATION & PRESENTATION FIGURES
    # ==================================================================
    # Figure 1: Arm Progression & ITR Tradeoff (28-pair & 8-class)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.1))
    ax = axes[0]
    pair_plot_specs = [
        ("Baseline 4-seed (A0)", "--o", "#6c757d"),
        ("Arm B (Stage 1-2 + 8-class Init)", "-s", "#1f77b4"),
        ("Stage 4: Full (no EA) [Pair-FT]", "-^", "#2ca02c"),
        ("Stage 4: Full (no EA)", "-D", "#ff7f0e"),
        ("Stage 4: Full (Arm A3) [Pair-FT]", "-v", "#9467bd"),
        ("Stage 4: Full (Arm A3)", "-o", "#d62728"),
    ]
    has_ee_marker = False
    has_fu_marker = False
    for arm_name, style, color in pair_plot_specs:
        sub_f = df_t1[(df_t1["arm"] == arm_name) & (df_t1["task"] == "28-pair") & (df_t1["eval_mode"].str.startswith("fixed_"))]
        if sub_f.empty:
            continue
        sub_f = sub_f.sort_values("window_ms")
        ax.plot(sub_f["window_ms"], sub_f["accuracy_pct"], style, color=color, lw=2.0, ms=5.5, label=arm_name)
        ee = df_t1[(df_t1["arm"] == arm_name) & (df_t1["task"] == "28-pair") & (df_t1["eval_mode"] == "cascade_early_exit")]
        fu = df_t1[(df_t1["arm"] == arm_name) & (df_t1["task"] == "28-pair") & (df_t1["eval_mode"] == "cascade_full_4000ms")]
        if not ee.empty:
            ax.scatter(ee["decision_ms"], ee["accuracy_pct"], marker="*", s=175, color=color, edgecolors="black", linewidths=0.5, zorder=5)
            has_ee_marker = True
        if not fu.empty:
            ax.scatter(fu["decision_ms"], fu["accuracy_pct"], marker="P", s=125, color=color, edgecolors="black", linewidths=0.5, zorder=5)
            has_fu_marker = True
    if has_ee_marker:
        ax.scatter([], [], marker="*", s=140, color="#343a40", label="Cascade (early exit)")
    if has_fu_marker:
        ax.scatter([], [], marker="P", s=105, color="#343a40", label="Cascade (full 4000 ms)")
    ax.set_xlabel("Decision / Window Time (ms)")
    ax.set_ylabel("28-Pair Macro Test Accuracy (%)")
    ax.set_title("Pairwise Accuracy Across Fixed Windows & Cascade")
    ax.set_ylim(52.3, 65.5)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.6, ncol=2, loc="upper left", framealpha=0.92)

    ax2 = axes[1]
    t8_specs = [
        ("Single-Subject (no EA)", "-s", "#1f77b4"),
        ("Stage 4: Full (no EA)", "-^", "#2ca02c"),
        ("Single-Subject (+EA)", "-D", "#ff7f0e"),
        ("Stage 4: Full (Arm A3)", "-o", "#d62728"),
        ("Stage 4: Shared Backbone Only", "--v", "#6c757d"),
    ]
    has_ee8 = False
    has_fu8 = False
    for arm_name, style, color in t8_specs:
        g = df_t1[(df_t1["arm"] == arm_name) & (df_t1["task"] == "8-class") & (df_t1["eval_mode"].str.startswith("fixed_"))].sort_values("window_ms")
        if g.empty:
            continue
        ax2.plot(g["window_ms"], g["accuracy_pct"], style, color=color, lw=1.9, ms=5.5, label=arm_name)
        ee8 = df_t1[(df_t1["arm"] == arm_name) & (df_t1["task"] == "8-class") & (df_t1["eval_mode"] == "cascade_early_exit")]
        fu8 = df_t1[(df_t1["arm"] == arm_name) & (df_t1["task"] == "8-class") & (df_t1["eval_mode"] == "cascade_full_4000ms")]
        if not ee8.empty:
            ax2.scatter(ee8["decision_ms"], ee8["accuracy_pct"], marker="*", s=165, color=color, edgecolors="black", linewidths=0.5, zorder=5)
            has_ee8 = True
        if not fu8.empty:
            ax2.scatter(fu8["decision_ms"], fu8["accuracy_pct"], marker="P", s=120, color=color, edgecolors="black", linewidths=0.5, zorder=5)
            has_fu8 = True
    if has_ee8:
        ax2.scatter([], [], marker="*", s=135, color="#343a40", label="Cascade (early exit)")
    if has_fu8:
        ax2.scatter([], [], marker="P", s=100, color="#343a40", label="Cascade (full 4000 ms)")
    ax2.axhline(12.5, ls=":", color="gray", label="Chance (12.5%)")
    ax2.set_xlabel("Decision / Window Time (ms)")
    ax2.set_ylabel("8-Class Test Accuracy (%)")
    ax2.set_title("Primary 8-Class Decoding Across Stage 4 Variants")
    ax2.set_ylim(12.0, 26.5)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=7.6, ncol=2, loc="upper left", framealpha=0.92)
    fig.tight_layout()
    save_fig(fig, "fig1_stage4_arm_progression_and_itr")

    # Figure 2: Stage 4 Per-Mechanism Ablations & Shuffled-Scalar Control
    if len(df_t3) >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
        y_pos = np.arange(len(df_t3))
        colors = [
            "#adb5bd" if "Control:" in lb else (
                "#2ca02c" if v == "full_noea" else ("#d62728" if v == "full" else "#2b6cb0")
            )
            for v, lb in zip(df_t3["variant"], df_t3["label"])
        ]
        bars0 = axes[0].barh(y_pos, df_t3["acc_8class_cascade_full"], color=colors, edgecolor="black", height=0.66)
        for b, val in zip(bars0, df_t3["acc_8class_cascade_full"]):
            axes[0].text(val + 0.3, b.get_y() + b.get_height() / 2.0, f"{val:.2f}%", va="center", fontsize=8)
        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels(df_t3["label"], fontsize=9)
        axes[0].invert_yaxis()
        axes[0].set_xlim(0, float(df_t3["acc_8class_cascade_full"].max()) + 4.2)
        axes[0].set_xlabel("8-Class Full-Cascade Test Accuracy (%)")
        axes[0].set_title("8-Class Ablation & Shuffled Control")
        axes[0].grid(axis="x", alpha=0.3)

        bars1 = axes[1].barh(y_pos, df_t3["acc_28pair_cascade_full"], color=colors, edgecolor="black", height=0.66)
        for b, val in zip(bars1, df_t3["acc_28pair_cascade_full"]):
            axes[1].text(val + 0.6, b.get_y() + b.get_height() / 2.0, f"{val:.2f}%", va="center", fontsize=8)
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels([""] * len(df_t3))
        axes[1].invert_yaxis()
        axes[1].set_xlim(0, float(df_t3["acc_28pair_cascade_full"].max()) + 9.5)
        axes[1].set_xlabel("28-Pair Full-Cascade Test Accuracy (%)")
        axes[1].set_title("28-Pair Ablation & Shuffled Control")
        axes[1].grid(axis="x", alpha=0.3)
        fig.tight_layout()
        save_fig(fig, "fig2_stage4_ablations_and_shuffled_control")

    # Figure 3: DDP Scaling, Communication Savings & Convergence Curves
    if not df_t5.empty:
        fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.7))
        # Panel A: Scaling curve (if scaling runs exist) or throughput by run
        sc_all = df_t5[df_t5["run"].str.startswith("scaling/")].copy()
        sc_sub = sc_all[(sc_all["comm_mode"] == "private_excluded") & (sc_all["batching_mode"] == "sync_all_subjects")].sort_values("world_size")
        if len(sc_sub) >= 2:
            w_ticks = sorted(sc_all["world_size"].astype(int).unique().tolist())
            max_w = max(w_ticks)
            w0 = float(sc_sub["world_size"].iloc[0])
            s0 = float(sc_sub["mean_samples_per_sec"].iloc[0])
            w_arr = np.asarray(w_ticks, dtype=float)
            ideal_arr = s0 * (w_arr / w0)

            axes[0].plot(sc_sub["world_size"], sc_sub["mean_samples_per_sec"], "-o", color="#1f77b4", lw=2.2, ms=6, label="Federated DDP (sync, priv-excl)")
            axes[0].plot(w_arr, ideal_arr, "--", color="gray", lw=1.5, label="Ideal linear scaling")
            if max_w > 4:
                sharded_bound = s0 * (18.0 / np.ceil(18.0 / w_arr))
                axes[0].plot(w_arr, sharded_bound, ":", color="#6f42c1", lw=1.7, label="18-subj load-balance bound")
                axes[0].axvline(4.5, ls="--", lw=1.0, color="#adb5bd", zorder=1)
                axes[0].text(2.5, s0 * 0.85, "1 Node\n(NVLink)", fontsize=7.3, color="#495057", ha="center")
                axes[0].text(min(max_w, 9.5), s0 * 0.85, "Multi-Node\n(Slingshot 11)", fontsize=7.3, color="#495057", ha="center")

            for _, r in sc_sub.iterrows():
                if int(r["world_size"]) > 1 and "speedup_vs_w1" in r:
                    axes[0].annotate(
                        f"{r['speedup_vs_w1']:.2f}x",
                        (r["world_size"], r["mean_samples_per_sec"]),
                        textcoords="offset points",
                        xytext=(-8, 8),
                        fontsize=7.8,
                        color="#1f77b4",
                        fontweight="bold",
                    )
            rr_rows = sc_all[sc_all["batching_mode"] == "round_robin_shard"].sort_values("world_size")
            if not rr_rows.empty:
                rr_lbl = (
                    f"Sharded SGD (round-robin, {rr_rows['speedup_vs_w1'].iloc[0]:.2f}x)"
                    if len(rr_rows) == 1
                    else f"Sharded SGD (round-robin, max {rr_rows['speedup_vs_w1'].max():.2f}x)"
                )
                axes[0].scatter(rr_rows["world_size"], rr_rows["mean_samples_per_sec"], marker="^", s=95, color="#2ca02c", zorder=5, label=rr_lbl)
            fa_rows = sc_all[sc_all["comm_mode"] == "full_allreduce"].sort_values("world_size")
            if not fa_rows.empty:
                fa_lbl = (
                    f"Naive Full All-Reduce ({fa_rows['speedup_vs_w1'].iloc[0]:.2f}x)"
                    if len(fa_rows) == 1
                    else f"Naive Full All-Reduce (max {fa_rows['speedup_vs_w1'].max():.2f}x)"
                )
                axes[0].scatter(fa_rows["world_size"], fa_rows["mean_samples_per_sec"], marker="X", s=95, color="#d62728", zorder=5, label=fa_lbl)

            y_top = max(float(sc_all["mean_samples_per_sec"].max()), float(ideal_arr.max())) * 1.15
            axes[0].set_xticks(w_ticks)
            axes[0].set_ylim(min(950.0, s0 * 0.65), y_top)
            axes[0].set_xlabel("Number of A100 GPUs (Ranks)")
            axes[0].set_ylabel("Global Throughput (samples / sec)")
            axes[0].set_title(
                "Multi-Node DDP Strong Scaling (1–5 Nodes)" if max_w > 4 else "Multi-GPU DDP Strong Scaling (4000 ms)"
            )
            axes[0].legend(fontsize=7.3, loc="upper left")
        else:
            axes[0].bar(range(len(df_t5)), df_t5["mean_samples_per_sec"], color="#1f77b4")
            axes[0].set_xticks(range(len(df_t5)))
            axes[0].set_xticklabels(df_t5["run"], rotation=35, ha="right", fontsize=8)
            axes[0].set_ylabel("Samples / sec")
            axes[0].set_title("Measured Training Throughput")
        axes[0].grid(alpha=0.3)

        # Panel B: Communication volume comparison (Full All-Reduce vs Private-Excluded)
        pref_runs = df_t5[df_t5["run"].isin(["main/full_noea", "main/full", "scaling/w4_sync_priv_excl"]) & (df_t5["saved_allreduce_mb"] > 0)]
        ref_row = pref_runs if not pref_runs.empty else df_t5[df_t5["saved_allreduce_mb"] > 0]
        fallback_sys_path = h_path if h_path else sys_dirs[0][1]
        if not ref_row.empty:
            r0 = ref_row.iloc[0]
            bars = [float(r0["full_equiv_allreduce_mb"]), float(r0["total_allreduce_mb"])]
            b_rects = axes[1].bar(
                ["Naive Full Model\nAll-Reduce", "Federated DDP\n(Private Excluded)"],
                bars,
                color=["#adb5bd", "#2ca02c"],
                edgecolor="black",
                width=0.52,
            )
            axes[1].text(b_rects[0].get_x() + b_rects[0].get_width() / 2.0, bars[0] * 1.02, f"{bars[0]:,.1f} MB", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
            axes[1].text(b_rects[1].get_x() + b_rects[1].get_width() / 2.0, bars[1] * 1.02, f"{bars[1]:,.1f} MB\n(-{r0['saved_allreduce_mb']:,.1f} MB)", ha="center", va="bottom", fontsize=8.5, color="#1b7a1b", fontweight="bold")
            axes[1].set_ylim(0, max(bars) * 1.22)
            axes[1].set_ylabel("Total NCCL All-Reduce Volume (MB)")
            axes[1].set_title(f"Gradient Comm Reduction (-{r0['comm_reduction_pct']:.1f}%)")
        else:
            tdf0 = pd.read_csv(os.path.join(fallback_sys_path, "ddp_telemetry.csv"))
            full_kb = tdf0["allreduce_bytes_full_model"].iloc[0] / 1024.0
            priv_ex_kb = tdf0["allreduce_bytes_private_excluded"].iloc[0] / 1024.0
            red_p = tdf0["comm_reduction_pct"].iloc[0]
            axes[1].bar(
                ["Full Model\n(per step)", "Private Excluded\n(per step)"],
                [full_kb, priv_ex_kb],
                color=["#adb5bd", "#2ca02c"],
                edgecolor="black",
                width=0.55,
            )
            axes[1].set_ylabel("All-Reduce Payload per Step (KiB)")
            axes[1].set_title(f"Per-Step Payload Reduction (-{red_p:.1f}%)")
        axes[1].grid(axis="y", alpha=0.3)

        # Panel C: Convergence history across scaling / batching modes
        conv_specs = [
            ("w1_sync", "W=1 Single-GPU (sync)", "-", "#1f77b4", 2.0),
            ("w4_sync_priv_excl", "W=4 1-Node DDP (sync)", "--", "#ff7f0e", 2.0),
            ("w18_sync_priv_excl", "W=18 5-Node DDP (sync)", "-.", "#9467bd", 1.9),
            ("w4_sync_full_allreduce", "W=4 Full All-Reduce (sync)", ":", "#d62728", 1.8),
            ("w4_round_robin", "W=4 Sharded SGD (round-robin)", "-.", "#2ca02c", 1.8),
            ("w18_round_robin", "W=18 5-Node Sharded SGD", ":", "#17becf", 1.7),
        ]
        plotted_conv = False
        for c_dir, c_lbl, c_ls, c_col, c_lw in conv_specs:
            alt_h = os.path.join(RES_SCALING, c_dir, "convergence_history.csv")
            if os.path.exists(alt_h):
                ah = pd.read_csv(alt_h)
                ac = ah[ah["window_ms"] == ah["window_ms"].max()].groupby("epoch")["val_acc_8class"].mean().reset_index()
                axes[2].plot(ac["epoch"], ac["val_acc_8class"], ls=c_ls, color=c_col, lw=c_lw, label=c_lbl)
                plotted_conv = True
        if not plotted_conv:
            hist_csv = os.path.join(fallback_sys_path, "convergence_history.csv")
            if os.path.exists(hist_csv):
                hdf = pd.read_csv(hist_csv)
                w_max = hdf["window_ms"].max()
                ep_curve = hdf[hdf["window_ms"] == w_max].groupby("epoch")[["val_acc_8class"]].mean().reset_index()
                axes[2].plot(ep_curve["epoch"], ep_curve["val_acc_8class"], "-o", ms=3, color="#d62728", label=h_label)
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("8-Class Inner-Val Accuracy (%)")
        axes[2].set_title("Convergence: Single-GPU vs. Sharded DDP")
        axes[2].legend(fontsize=7.6, loc="lower right")
        axes[2].grid(alpha=0.3)
        fig.tight_layout()
        save_fig(fig, "fig3_stage4_ddp_scaling_comm_convergence")

    # Figure 4: Confusion Matrix & Learned Per-Subject Offsets (prefer Stage 4: Full (no EA))
    fig4_sub = "full_noea" if "full_noea" in path_by_sub else headline_sub
    fig4_label, fig4_path = path_by_sub[fig4_sub] if fig4_sub in path_by_sub else (h_label, h_path)
    cm_files = sorted(
        glob.glob(os.path.join(fig4_path, "confusion_matrices", "confusion_8class_*ms.csv")),
        key=lambda p: int(os.path.basename(p).split("_")[-1].replace("ms.csv", "")),
    ) if fig4_path else []
    fig4_priv_csv = os.path.join(fig4_path, "learned_private_params.csv") if fig4_path else ""
    if cm_files and fig4_priv_csv and os.path.exists(fig4_priv_csv):
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))
        cm_df = pd.read_csv(cm_files[-1], index_col=0)
        cm_norm = cm_df.div(cm_df.sum(axis=1).replace(0, 1), axis=0).to_numpy() * 100.0
        vmax_val = max(26.0, float(cm_norm.max()) + 2.0)
        im = axes[0].imshow(cm_norm, cmap="Blues", vmin=0, vmax=vmax_val)
        for r_i in range(cm_norm.shape[0]):
            for c_i in range(cm_norm.shape[1]):
                v_cell = cm_norm[r_i, c_i]
                txt_col = "white" if v_cell > 0.58 * vmax_val else "#1f2937"
                axes[0].text(c_i, r_i, f"{v_cell:.1f}", ha="center", va="center", fontsize=7.5, color=txt_col)
        axes[0].set_xticks(range(len(cm_df.columns)))
        axes[0].set_xticklabels(cm_df.columns, rotation=45, ha="right")
        axes[0].set_yticks(range(len(cm_df.index)))
        axes[0].set_yticklabels(cm_df.index)
        axes[0].set_xlabel("Predicted Movement")
        axes[0].set_ylabel("True Movement")
        cm_win_ms = int(os.path.basename(cm_files[-1]).split("_")[-1].replace("ms.csv", ""))
        axes[0].set_title(f"8-Class Confusion Matrix (%) — {fig4_label} ({cm_win_ms} ms)")
        fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

        pdf = pd.read_csv(fig4_priv_csv)
        w_max = pdf["window_ms"].max()
        ps = (
            pdf[pdf["window_ms"] == w_max]
            .groupby("subject", as_index=False)
            .agg(latency_mean=("latency_offset_ms", "mean"), latency_se=("latency_offset_ms", "sem"))
        )
        axes[1].bar(
            ps["subject"].astype(str),
            ps["latency_mean"],
            yerr=ps["latency_se"],
            capsize=2.5,
            color="#ff7f0e",
            edgecolor="black",
            error_kw=dict(lw=0.9, ecolor="#343a40"),
        )
        axes[1].axhline(0.0, color="black", lw=0.9)
        axes[1].set_xlabel("Subject ID")
        axes[1].set_ylabel("Learned Latency Offset (ms, mean ± SE)")
        axes[1].set_title(f"Per-Subject Temporal Offset (±200 ms bound, {int(w_max)} ms)")
        axes[1].grid(axis="y", alpha=0.3)
        fig.tight_layout()
        save_fig(fig, "fig4_stage4_confusion_and_subject_offsets")

    summary_path = os.path.join(RES_S4, "stage4_summary.txt")
    with open(summary_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\nSaved all Stage 4 tables to {OUT_TBL}, figures to {OUT_FIG}, and summary to {summary_path}")


if __name__ == "__main__":
    main()
