"""Compare a run_personalized.py arm against the multi-seed ShallowConvNet baseline.

Usage:
    python compare_to_baseline.py NEW_DIR BASELINE_DIR [BASELINE_DIR ...]

    NEW_DIR       results folder of one arm AFTER `run_personalized.py --merge`
                  (e.g. mi_cmp_personalized)
    BASELINE_DIR  one folder per baseline seed (mi_cmp_baseline,
                  mi_cmp_baseline_seed100042, ...)

Every folder must hold all_pairs_per_subject.csv. The unit of analysis is the
subject: each subject's accuracy is averaged over the 28 pairs, the baseline is
additionally averaged over its seeds, and the gain is tested across subjects
with the same exact sign-flip permutation test run_personalized.py uses.
Writes vs_baseline_seedmean.csv into NEW_DIR.
"""
import os
import sys

import numpy as np
import pandas as pd

KEYS = ["pair", "subject", "window_ms"]


def sign_flip_p(d):
    d = np.asarray(d, dtype=float)
    n = len(d)
    obs = abs(d.mean())
    if n <= 20:
        signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    else:
        signs = np.random.RandomState(0).choice([-1, 1], size=(100000, n))
    return float((np.abs((signs * d).mean(axis=1)) >= obs - 1e-12).mean())


def load(d):
    df = pd.read_csv(os.path.join(d, "all_pairs_per_subject.csv"))
    return df.set_index(KEYS)[["accuracy", "n_test"]]


if len(sys.argv) < 3:
    sys.exit(__doc__)
new_dir, base_dirs = sys.argv[1], sys.argv[2:]

new = load(new_dir)
base = pd.concat([load(d).add_suffix(f"_{i}") for i, d in enumerate(base_dirs)],
                 axis=1, join="inner")
m = new.join(base, how="inner")
print(f"cells: {len(new)} in new arm, {len(base)} in baseline, {len(m)} matched")
if not (len(m) == len(new) == len(base)):
    print("WARNING: not every cell matched; only matched cells are compared.")
nt = m.filter(like="n_test")
assert (nt.nunique(axis=1) == 1).all(), \
    "test-trial counts differ between the new arm and the baseline: folds are not the same"

seed_cols = [c for c in m.columns if c.startswith("accuracy_")]
m["baseline"] = m[seed_cols].mean(axis=1)
subj = m.groupby(level=["window_ms", "subject"])[["accuracy", "baseline"] + seed_cols].mean()

rows = []
for w, g in subj.groupby(level="window_ms"):
    d = (g["accuracy"] - g["baseline"]).to_numpy()
    per_seed = [(g["accuracy"] - g[c]).mean() for c in seed_cols]
    row = dict(window_ms=w, baseline=g["baseline"].mean(), new=g["accuracy"].mean(),
               gain_pp=d.mean(), subjects_better=f"{int((d > 0).sum())}/{len(d)}",
               p_value=sign_flip_p(d),
               gain_min_seed=min(per_seed), gain_max_seed=max(per_seed))
    if len(seed_cols) > 1:
        row["seed_sd_pp"] = g[seed_cols].std(axis=1, ddof=1).median()
    rows.append(row)
out = pd.DataFrame(rows)
out.to_csv(os.path.join(new_dir, "vs_baseline_seedmean.csv"), index=False)

print(f"\nbaseline = mean of {len(seed_cols)} seed run(s); subjects = {subj.index.get_level_values('subject').nunique()}\n")
print(out.round(3).to_string(index=False))
print("""
gain_pp        new arm minus baseline, averaged over subjects (percentage points)
p_value        exact paired sign-flip test across subjects, two-sided,
               not corrected for the four windows
gain_min/max   the same gain measured against each baseline seed separately
seed_sd_pp     how much one subject's 28-pair mean moves between baseline seeds
               (median over subjects). A gain should be clearly larger than this.""")
