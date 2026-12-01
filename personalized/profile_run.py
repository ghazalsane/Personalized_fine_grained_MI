"""Passive section-level timer wrapper for run_personalized.py.

Does NOT modify run_personalized.py, seeds, RNG state, or outputs.
Writes one CSV row per completed (subject, fold) unit to the file specified
by the MI_TIMING_CSV environment variable.
"""
import argparse
import csv
import os
import time

import run_personalized as rp

CSV_PATH = os.environ.get("MI_TIMING_CSV", "")
FIELDS = [
    "subject", "fold", "arm", "ea", "init",
    "stage1_s", "stage2_s",
    "stage3_prep_s", "stage3_8class_s", "stage3_pairs_s", "stage3_eval_s",
    "cascade_s", "other_s", "total_s",
]

_cur = None
_in_stage2 = False
_last_n_classes = 2

_orig_stage1 = rp.stage1_band_screen
_orig_stage2 = rp.stage2_search
_orig_prep = rp.prepare_window
_orig_build = rp.build_model
_orig_fit = rp.fit
_orig_eval = rp.evaluate
_orig_cascade = rp.cascade_eval
_orig_run_unit = rp.run_unit


def _wrap_stage1(*args, **kwargs):
    t0 = time.perf_counter()
    out = _orig_stage1(*args, **kwargs)
    if _cur is not None:
        _cur["stage1_s"] += time.perf_counter() - t0
    return out


def _wrap_stage2(*args, **kwargs):
    global _in_stage2
    _in_stage2 = True
    t0 = time.perf_counter()
    try:
        return _orig_stage2(*args, **kwargs)
    finally:
        _in_stage2 = False
        if _cur is not None:
            _cur["stage2_s"] += time.perf_counter() - t0


def _wrap_prep(*args, **kwargs):
    t0 = time.perf_counter()
    out = _orig_prep(*args, **kwargs)
    if _cur is not None and not _in_stage2:
        _cur["stage3_prep_s"] += time.perf_counter() - t0
    return out


def _wrap_build(cfg, n_channels, n_timepoints, n_classes):
    global _last_n_classes
    _last_n_classes = int(n_classes)
    return _orig_build(cfg, n_channels, n_timepoints, n_classes)


def _wrap_fit(*args, **kwargs):
    t0 = time.perf_counter()
    out = _orig_fit(*args, **kwargs)
    if _cur is not None and not _in_stage2:
        dt = time.perf_counter() - t0
        if _last_n_classes == rp.N_CLASSES:
            _cur["stage3_8class_s"] += dt
        else:
            _cur["stage3_pairs_s"] += dt
    return out


def _wrap_eval(*args, **kwargs):
    t0 = time.perf_counter()
    out = _orig_eval(*args, **kwargs)
    if _cur is not None and not _in_stage2:
        _cur["stage3_eval_s"] += time.perf_counter() - t0
    return out


def _wrap_cascade(*args, **kwargs):
    t0 = time.perf_counter()
    out = _orig_cascade(*args, **kwargs)
    if _cur is not None:
        _cur["cascade_s"] += time.perf_counter() - t0
    return out


def _wrap_run_unit(subject, fold, ch_sets, opts):
    global _cur
    _cur = {k: 0.0 for k in FIELDS[5:]}
    t0 = time.perf_counter()
    try:
        res = _orig_run_unit(subject, fold, ch_sets, opts)
    finally:
        total = time.perf_counter() - t0
        cur = _cur
        _cur = None

    tracked = (
        cur["stage1_s"] + cur["stage2_s"]
        + cur["stage3_prep_s"] + cur["stage3_8class_s"]
        + cur["stage3_pairs_s"] + cur["stage3_eval_s"]
        + cur["cascade_s"]
    )
    row = {
        "subject": subject,
        "fold": fold,
        "arm": opts.arm,
        "ea": bool(opts.ea),
        "init": opts.init,
        "stage1_s": round(cur["stage1_s"], 3),
        "stage2_s": round(cur["stage2_s"], 3),
        "stage3_prep_s": round(cur["stage3_prep_s"], 3),
        "stage3_8class_s": round(cur["stage3_8class_s"], 3),
        "stage3_pairs_s": round(cur["stage3_pairs_s"], 3),
        "stage3_eval_s": round(cur["stage3_eval_s"], 3),
        "cascade_s": round(cur["cascade_s"], 3),
        "other_s": round(max(0.0, total - tracked), 3),
        "total_s": round(total, 3),
    }
    if CSV_PATH:
        write_header = not os.path.exists(CSV_PATH) or os.path.getsize(CSV_PATH) == 0
        with open(CSV_PATH, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if write_header:
                w.writeheader()
            w.writerow(row)
    return res


rp.stage1_band_screen = _wrap_stage1
rp.stage2_search = _wrap_stage2
rp.prepare_window = _wrap_prep
rp.build_model = _wrap_build
rp.fit = _wrap_fit
rp.evaluate = _wrap_eval
rp.cascade_eval = _wrap_cascade
rp.run_unit = _wrap_run_unit


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["personalized", "fixed"], default="personalized")
    ap.add_argument("--no-ea", dest="ea", action="store_false")
    ap.add_argument("--init", choices=["scratch", "8class"], default="scratch")
    ap.add_argument("--no-safeguard", dest="safeguard", action="store_false")
    ap.add_argument("--margin-se", type=float, default=2.0)
    ap.add_argument("--select-folds", type=int, default=4)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    opts = ap.parse_args()
    if opts.merge:
        rp.main_merge(opts)
    else:
        rp.main_run(opts)
