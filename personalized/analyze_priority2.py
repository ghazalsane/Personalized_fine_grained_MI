"""Priority 2 login-node analysis & publication figures (zero GPU required).

Reads only the completed CSVs under results/personalized/, results/shallowconvnet/,
and personalized/, and writes:
  - results/personalized/tables/*.csv
  - results/personalized/figures/*.png and *.pdf
  - results/personalized/priority2_summary.txt

Usage (on Perlmutter login node):
    module load pytorch/2.8.0
    python personalized/analyze_priority2.py
"""
import math
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_P = os.path.join(REPO, "results", "personalized")
RES_B = os.path.join(REPO, "results", "shallowconvnet")
PERS_DIR = os.path.join(REPO, "personalized")

OUT_TBL = os.path.join(RES_P, "tables")
OUT_FIG = os.path.join(RES_P, "figures")
os.makedirs(OUT_TBL, exist_ok=True)
os.makedirs(OUT_FIG, exist_ok=True)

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


def wolpaw_itr_bpm(acc_pct, time_s, n_classes=2):
    """Wolpaw ITR in bits/minute for accuracy in percent and decision time in s."""
    p = max(1e-6, min(1.0 - 1e-6, acc_pct / 100.0))
    if p <= 1.0 / n_classes:
        return 0.0
    b = (math.log2(n_classes)
         + p * math.log2(p)
         + (1.0 - p) * math.log2((1.0 - p) / (n_classes - 1.0)))
    return max(0.0, b * (60.0 / time_s))


def sign_flip_p(d):
    d = np.asarray(d, dtype=float)
    n = len(d)
    obs = abs(d.mean())
    signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    return float((np.abs((signs * d).mean(axis=1)) >= obs - 1e-12).mean())


def bootstrap_ci(d, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, dtype=float)
    means = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def load_4seed_baseline():
    dirs = [
        os.path.join(RES_B, "job-61441374", "tables"),
        os.path.join(RES_B, "array-62018478", "seed-100042"),
        os.path.join(RES_B, "array-62018478", "seed-200042"),
        os.path.join(RES_B, "array-62018478", "seed-300042"),
    ]
    dfs = []
    for i, d in enumerate(dirs):
        df = pd.read_csv(os.path.join(d, "all_pairs_per_subject.csv"))
        dfs.append(df.set_index(["pair", "subject", "window_ms"])[["accuracy"]].rename(columns={"accuracy": f"seed_{i}"}))
    b = pd.concat(dfs, axis=1, join="inner")
    b["baseline"] = b.mean(axis=1)
    return b.reset_index()


def save_fig(fig, name):
    fig.savefig(os.path.join(OUT_FIG, f"{name}.png"), dpi=240, bbox_inches="tight")
    fig.savefig(os.path.join(OUT_FIG, f"{name}.pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    lines = []
    def log(s=""):
        print(s)
        lines.append(s)

    base = load_4seed_baseline()
    arm_fixed = pd.read_csv(os.path.join(RES_P, "mi_cmp_fixed_noea", "all_pairs_per_subject.csv"))
    arm_a = pd.read_csv(os.path.join(RES_P, "mi_cmp_personalized", "all_pairs_per_subject.csv"))
    arm_b = pd.read_csv(os.path.join(RES_P, "mi_cmp_personalized_ft8", "all_pairs_per_subject.csv"))

    # ------------------------------------------------------------------
    # 1. ITR & Cascade Summary
    # ------------------------------------------------------------------
    itr_rows = []
    # Fixed-window 4-seed baseline
    for w in WINDOWS:
        acc = base[base["window_ms"] == w]["baseline"].mean()
        t_s = w / 1000.0
        itr_rows.append(dict(
            method=f"Baseline 4-seed (fixed {w} ms)",
            accuracy_pct=acc,
            decision_ms=float(w),
            itr_imagery_bpm=wolpaw_itr_bpm(acc, t_s),
            itr_with_2s_cue_bpm=wolpaw_itr_bpm(acc, t_s + 2.0),
        ))
    # Cascade arms
    for label, folder in [
        ("Sanity (fixed, no-ea)", "mi_cmp_fixed_noea"),
        ("Arm A (personalized)", "mi_cmp_personalized"),
        ("Arm B (init 8class)", "mi_cmp_personalized_ft8"),
    ]:
        cdf = pd.read_csv(os.path.join(RES_P, folder, "cascade.csv"))
        acc_ee = 100.0 * cdf["n_correct"].sum() / cdf["n_test"].sum()
        acc_full = 100.0 * cdf["n_correct_no_exit"].sum() / cdf["n_test"].sum()
        mean_ms = float(cdf["mean_decision_ms"].mean())
        itr_rows.append(dict(
            method=f"{label} — Cascade (early exit)",
            accuracy_pct=acc_ee,
            decision_ms=mean_ms,
            itr_imagery_bpm=wolpaw_itr_bpm(acc_ee, mean_ms / 1000.0),
            itr_with_2s_cue_bpm=wolpaw_itr_bpm(acc_ee, mean_ms / 1000.0 + 2.0),
        ))
        itr_rows.append(dict(
            method=f"{label} — Cascade (full 4000 ms)",
            accuracy_pct=acc_full,
            decision_ms=4000.0,
            itr_imagery_bpm=wolpaw_itr_bpm(acc_full, 4.0),
            itr_with_2s_cue_bpm=wolpaw_itr_bpm(acc_full, 6.0),
        ))

    df_itr = pd.DataFrame(itr_rows)
    df_itr.to_csv(os.path.join(OUT_TBL, "itr_and_cascade_summary.csv"), index=False)
    log("=== 1. ACCURACY, DECISION TIME & WOLPAW ITR ===")
    log(df_itr.round(3).to_string(index=False))

    # ------------------------------------------------------------------
    # 2. Per-subject deltas with 95% Bootstrap CIs & Subject Counts
    # ------------------------------------------------------------------
    subj_ci_rows = []
    per_subj_b = {}
    for arm_name, df_arm in [("Arm A (personalized)", arm_a), ("Arm B (init 8class)", arm_b)]:
        m = df_arm.merge(base[["pair", "subject", "window_ms", "baseline"]],
                         on=["pair", "subject", "window_ms"])
        subj = m.groupby(["window_ms", "subject"])[["accuracy", "baseline"]].mean().reset_index()
        subj["delta_pp"] = subj["accuracy"] - subj["baseline"]
        if "Arm B" in arm_name:
            for w in WINDOWS:
                per_subj_b[w] = subj[subj["window_ms"] == w].sort_values("subject")
        for w in WINDOWS:
            d = subj[subj["window_ms"] == w]["delta_pp"].to_numpy()
            lo, hi = bootstrap_ci(d)
            subj_ci_rows.append(dict(
                arm=arm_name, window_ms=w,
                baseline_pct=subj[subj["window_ms"] == w]["baseline"].mean(),
                arm_pct=subj[subj["window_ms"] == w]["accuracy"].mean(),
                mean_delta_pp=d.mean(),
                ci95_low_pp=lo, ci95_high_pp=hi,
                subjects_improved=f"{int((d > 0).sum())}/{len(d)}",
                p_value=sign_flip_p(d),
            ))
    df_ci = pd.DataFrame(subj_ci_rows)
    df_ci.to_csv(os.path.join(OUT_TBL, "subject_deltas_with_ci.csv"), index=False)
    log("\n=== 2. PER-SUBJECT PAIRED DELTAS & 95% BOOTSTRAP CIs (vs. 4-seed baseline) ===")
    log(df_ci.round(3).to_string(index=False))

    # ------------------------------------------------------------------
    # 3. Within-joint vs. Between-joint Pair Breakdown
    # ------------------------------------------------------------------
    mb = arm_b.merge(base[["pair", "subject", "window_ms", "baseline"]],
                     on=["pair", "subject", "window_ms"])
    mb["pair_type"] = mb["pair"].map(pair_type)
    mb["delta_pp"] = mb["accuracy"] - mb["baseline"]

    wj_rows = []
    for w in WINDOWS:
        for pt in ["within-joint", "between-joint"]:
            sub = mb[(mb["window_ms"] == w) & (mb["pair_type"] == pt)]
            s_means = sub.groupby("subject")[["baseline", "accuracy", "delta_pp"]].mean()
            d = s_means["delta_pp"].to_numpy()
            lo, hi = bootstrap_ci(d)
            wj_rows.append(dict(
                window_ms=w, pair_type=pt, n_pairs=sub["pair"].nunique(),
                baseline_pct=s_means["baseline"].mean(),
                arm_b_pct=s_means["accuracy"].mean(),
                delta_pp=d.mean(), ci95_low_pp=lo, ci95_high_pp=hi,
                subjects_improved=f"{int((d > 0).sum())}/{len(d)}",
                p_value=sign_flip_p(d),
            ))
    df_wj = pd.DataFrame(wj_rows)
    df_wj.to_csv(os.path.join(OUT_TBL, "within_vs_between_joint.csv"), index=False)
    log("\n=== 3. WITHIN-JOINT (5 pairs) vs. BETWEEN-JOINT (23 pairs) — ARM B vs. 4-SEED BASELINE ===")
    log(df_wj.round(3).to_string(index=False))

    # ------------------------------------------------------------------
    # 4. Winner's-Curse & Stage 1 Band-Screen Agreement (configs.csv)
    # ------------------------------------------------------------------
    cfg = pd.read_csv(os.path.join(RES_P, "mi_cmp_personalized", "configs.csv"))
    cfg["selection_gap_pp"] = cfg["inner_val_acc_8class"] - cfg["test_acc_8class"]
    wc = cfg.groupby("subject").agg(
        inner_val_8class=("inner_val_acc_8class", "mean"),
        test_8class=("test_acc_8class", "mean"),
        selection_gap_pp=("selection_gap_pp", "mean"),
        kept_baseline_folds=("kept_baseline", "sum"),
        best_alt_minus_base_pp=("best_alt_val_acc", lambda s: float((s - cfg.loc[s.index, "baseline_val_acc"]).mean())),
        screen_agree_rate=("screen_agree", "mean"),
    ).reset_index()
    wc.to_csv(os.path.join(OUT_TBL, "winners_curse_and_screen.csv"), index=False)
    log("\n=== 4. WINNER'S CURSE & STAGE 1 SCREEN AGREEMENT (per subject, 5 folds each) ===")
    log(f"Overall 8-class inner val = {cfg['inner_val_acc_8class'].mean():.2f}% | "
        f"test = {cfg['test_acc_8class'].mean():.2f}% | "
        f"mean gap = {cfg['selection_gap_pp'].mean():+.2f} pp | "
        f"kept baseline = {int(cfg['kept_baseline'].sum())}/{len(cfg)} | "
        f"MI/Fisher agree = {100*cfg['screen_agree'].mean():.1f}%")

    # ------------------------------------------------------------------
    # 5. Sanity Arm Cell-Level Audit vs. Seed-42 Baseline
    # ------------------------------------------------------------------
    sc = pd.read_csv(os.path.join(RES_P, "mi_cmp_fixed_noea", "vs_baseline_cells.csv"))
    audit_rows = []
    for w in WINDOWS:
        g = sc[sc["window_ms"] == w]
        nz = g[g["delta"].abs() > 1e-9]
        audit_rows.append(dict(
            window_ms=w,
            total_cells=len(g),
            exact_zero_cells=len(g) - len(nz),
            exact_zero_pct=100.0 * (len(g) - len(nz)) / len(g),
            nonzero_cells=len(nz),
            mean_delta_pp=g["delta"].mean(),
            max_abs_diff_pp=g["delta"].abs().max(),
        ))
    df_aud = pd.DataFrame(audit_rows)
    df_aud.to_csv(os.path.join(OUT_TBL, "sanity_cell_audit.csv"), index=False)
    log("\n=== 5. SANITY ARM CELL-LEVEL AUDIT vs. SEED-42 BASELINE ===")
    log(df_aud.round(3).to_string(index=False))

    # ------------------------------------------------------------------
    # FIGURES
    # ------------------------------------------------------------------
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # Fig 1: Accuracy & ITR tradeoff (fixed windows vs. cascade)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    b_means = [base[base["window_ms"] == w]["baseline"].mean() for w in WINDOWS]
    a_means = [arm_a[arm_a["window_ms"] == w]["accuracy"].mean() for w in WINDOWS]
    b8_means = [arm_b[arm_b["window_ms"] == w]["accuracy"].mean() for w in WINDOWS]
    ax1.plot(WINDOWS, b_means, "o-", label="Baseline (4-seed mean)", color="#4c78a8", lw=2)
    ax1.plot(WINDOWS, a_means, "s--", label="Arm A (personalized)", color="#72b7b2", lw=1.8)
    ax1.plot(WINDOWS, b8_means, "^-", label="Arm B (init 8class)", color="#e45756", lw=2.2)
    # Cascade points
    ee_row = df_itr[df_itr["method"].str.contains("Arm B.*early exit")].iloc[0]
    full_row = df_itr[df_itr["method"].str.contains("Arm B.*full")].iloc[0]
    ax1.scatter([ee_row["decision_ms"]], [ee_row["accuracy_pct"]], s=110, marker="*",
                color="#f58518", zorder=5, label=f"Arm B Cascade Early-Exit ({ee_row['decision_ms']:.0f} ms)")
    ax1.scatter([4000], [full_row["accuracy_pct"]], s=90, marker="D",
                color="#b279a2", zorder=5, label="Arm B Cascade Full (4000 ms)")
    ax1.set_xlabel("Decision / Window Time (ms)")
    ax1.set_ylabel("Mean Test Accuracy (%)")
    ax1.set_title("Accuracy vs. Window / Decision Time")
    ax1.legend(fontsize=8, frameon=False)
    ax1.grid(alpha=0.25)

    # Panel B: Wolpaw ITR (imagery time only)
    labels_itr = ["Base\n800ms", "Base\n1500ms", "Base\n3000ms", "Base\n4000ms", "Arm B\nEarly-Exit\n(1465ms)", "Arm B\nFull\n(4000ms)"]
    vals_itr = [
        df_itr.iloc[0]["itr_imagery_bpm"],
        df_itr.iloc[1]["itr_imagery_bpm"],
        df_itr.iloc[2]["itr_imagery_bpm"],
        df_itr.iloc[3]["itr_imagery_bpm"],
        ee_row["itr_imagery_bpm"],
        full_row["itr_imagery_bpm"],
    ]
    colors = ["#4c78a8"] * 4 + ["#f58518", "#b279a2"]
    bars = ax2.bar(labels_itr, vals_itr, color=colors, width=0.6)
    for bar, v in zip(bars, vals_itr):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax2.set_ylabel("Wolpaw ITR (bits / min, imagery time)")
    ax2.set_title("Information Transfer Rate (ITR)")
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "fig1_accuracy_and_itr_tradeoff")

    # Fig 2: Per-subject delta plot (Arm B vs 4-seed baseline at 3000ms & 4000ms)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    for ax, w in zip(axes, [3000, 4000]):
        s = per_subj_b[w].sort_values("delta_pp")
        cols = ["#2ca02c" if v > 0 else "#d62728" for v in s["delta_pp"]]
        ax.bar([f"S{int(x)}" for x in s["subject"]], s["delta_pp"], color=cols, width=0.7)
        ax.axhline(0, color="black", lw=0.8)
        mean_d = s["delta_pp"].mean()
        n_pos = int((s["delta_pp"] > 0).sum())
        ax.axhline(mean_d, color="#1f77b4", ls="--", lw=1.4, label=f"Mean: {mean_d:+.2f} pp ({n_pos}/18 improved)")
        ax.set_title(f"Arm B vs. 4-Seed Baseline ({w} ms)")
        ax.set_xlabel("Subject (sorted by gain)")
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        ax.legend(frameon=False, fontsize=9)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Paired Accuracy Delta (pp)")
    fig.tight_layout()
    save_fig(fig, "fig2_per_subject_gains")

    # Fig 3: Within-joint vs Between-joint breakdown
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for pt, col, mk in [("between-joint", "#4c78a8", "o"), ("within-joint", "#e45756", "s")]:
        g = df_wj[df_wj["pair_type"] == pt]
        ax1.plot(g["window_ms"], g["baseline_pct"], f"{mk}--", color=col, alpha=0.65, label=f"{pt} (baseline)")
        ax1.plot(g["window_ms"], g["arm_b_pct"], f"{mk}-", color=col, lw=2, label=f"{pt} (Arm B)")
        ax2.plot(g["window_ms"], g["delta_pp"], f"{mk}-", color=col, lw=2, label=f"{pt} ({int(g['n_pairs'].iloc[0])} pairs)")
    ax1.set_title("Within-Joint vs. Between-Joint Accuracy")
    ax1.set_xlabel("Window (ms)")
    ax1.set_ylabel("Mean Accuracy (%)")
    ax1.legend(fontsize=8, frameon=False)
    ax1.grid(alpha=0.25)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_title("Arm B Gain Over 4-Seed Baseline")
    ax2.set_xlabel("Window (ms)")
    ax2.set_ylabel("Delta (pp)")
    ax2.legend(fontsize=8.5, frameon=False)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "fig3_within_vs_between_joint")

    # Fig 4: Winner's-curse diagnostic (8-class inner val vs held-out test)
    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    x = np.arange(len(wc))
    w_bar = 0.36
    ax.bar(x - w_bar / 2, wc["inner_val_8class"], width=w_bar, label="8-class Inner Val (256 trials)", color="#4c78a8")
    ax.bar(x + w_bar / 2, wc["test_8class"], width=w_bar, label="8-class Held-Out Test (64 trials)", color="#f58518")
    ax.axhline(12.5, color="gray", ls=":", lw=1.2, label="8-class chance (12.5%)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"S{int(s)}" for s in wc["subject"]])
    ax.set_ylabel("8-Class Accuracy (%)")
    ax.set_title(f"Winner's-Curse Diagnostic (Mean Val {cfg['inner_val_acc_8class'].mean():.2f}% vs. Test {cfg['test_acc_8class'].mean():.2f}%, Gap +{cfg['selection_gap_pp'].mean():.2f} pp)")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "fig4_winners_curse_diagnostic")

    # Fig 5: Compute & GPU profile (if report CSVs exist)
    gpu_csv = os.path.join(PERS_DIR, "report_gpu_usage.csv")
    sec_csv = os.path.join(PERS_DIR, "report_section_timings.csv")
    if os.path.exists(gpu_csv) and os.path.exists(sec_csv):
        gdf = pd.read_csv(gpu_csv)
        sdf = pd.read_csv(sec_csv)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
        arms_lbl = ["Sanity\n(fixed)", "Arm A\n(personalized)", "Arm B\n(init 8class)"]
        def parse_min(col):
            return [float(str(v).split()[0]) / 60.0 for v in sdf[col]]
        s1 = np.array(parse_min("Stage1_Band_min(%)"))
        s2 = np.array(parse_min("Stage2_Search_min(%)"))
        s3_8 = np.array(parse_min("Stage3_8Class_min(%)"))
        s3_p = np.array(parse_min("Stage3_Pairs_min(%)"))
        s_rest = np.array(parse_min("Cascade_min(%)")) + np.array(parse_min("Other_Eval_min(%)"))
        ax1.bar(arms_lbl, s1, label="Stage 1 (Band Screen)", color="#72b7b2")
        ax1.bar(arms_lbl, s2, bottom=s1, label="Stage 2 (ASHA + 4-fold CV)", color="#e45756")
        ax1.bar(arms_lbl, s3_8, bottom=s1 + s2, label="Stage 3 (8-Class Init)", color="#f58518")
        ax1.bar(arms_lbl, s3_p, bottom=s1 + s2 + s3_8, label="Stage 3 (28 Pair Models)", color="#4c78a8")
        ax1.bar(arms_lbl, s_rest, bottom=s1 + s2 + s3_8 + s3_p, label="Cascade + Eval/Other", color="#b279a2")
        ax1.set_ylabel("Total Compute Time (GPU-hours, 90 units)")
        ax1.set_title("Section-by-Section Compute Breakdown")
        ax1.legend(fontsize=8, frameon=False)
        ax1.grid(axis="y", alpha=0.25)

        x = np.arange(len(arms_lbl))
        ax2.bar(x - 0.2, gdf["GPU_Util_Mean_%"], width=0.38, label="Mean GPU Util (%)", color="#4c78a8")
        ax2.bar(x + 0.2, gdf["GPU_Util_Max_%"], width=0.38, label="Peak GPU Util (%)", color="#54a24b")
        for i, (m, p, kwh) in enumerate(zip(gdf["GPU_Util_Mean_%"], gdf["GPU_Util_Max_%"], gdf["Est_Energy_kWh"])):
            ax2.text(i - 0.2, m + 1.2, f"{m:.1f}%", ha="center", fontsize=8)
            ax2.text(i + 0.2, p + 1.2, f"{p:.0f}%", ha="center", fontsize=8)
            ax2.text(i, 6, f"{kwh:.2f} kWh", ha="center", color="white", fontweight="bold", fontsize=8.5)
        ax2.set_xticks(x)
        ax2.set_xticklabels(arms_lbl)
        ax2.set_ylim(0, 112)
        ax2.set_ylabel("A100 GPU Utilization (%)")
        ax2.set_title("Perlmutter A100-40GB Utilization & Energy")
        ax2.legend(fontsize=8.5, frameon=False)
        ax2.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        save_fig(fig, "fig5_compute_and_gpu_profile")

    summary_path = os.path.join(RES_P, "priority2_summary.txt")
    with open(summary_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nWrote 5 tables -> {OUT_TBL}")
    print(f"Wrote 5 figures (PNG + PDF) -> {OUT_FIG}")
    print(f"Wrote summary -> {summary_path}")


if __name__ == "__main__":
    main()
