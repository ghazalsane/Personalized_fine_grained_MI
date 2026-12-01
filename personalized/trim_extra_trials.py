"""Remove the extra trials of subject 1 and subject 5 from the 0.5-3 Hz and
8-30 Hz folders so they hold the same 320 trials, in the same order, as the
4-40 Hz folder that the baseline used.

    python trim_extra_trials.py /path/to/data            # dry run: checks only
    python trim_extra_trials.py /path/to/data --apply    # writes the fix

What is dropped (0-based trial indices, found by label + waveform matching):
    subject 1 : 160..199   (one extra 40-trial run)
    subject 5 : 200        (one extra trial)

Safety: nothing is written unless, after dropping, the labels equal the 4-40
labels exactly. The 4-40 folder is never touched. The original files are moved
to <band folder>/_untrimmed_originals/ and are not deleted.
"""
import glob
import os
import shutil
import sys
import zipfile

import numpy as np

REF = "datasetpaper_4_40hz_MIonly"
BANDS = ["fixationcrossbaseline_0.5_3hz_MIonly", "fixationcrossbaseline_8_30hz_MIonly"]
DROP = {1: list(range(160, 200)), 5: [200]}

args = [a for a in sys.argv[1:] if a != "--apply"]
apply = "--apply" in sys.argv
if len(args) != 1:
    sys.exit(__doc__)
root = args[0]


def one_file(folder, sid):
    c = glob.glob(os.path.join(root, folder, f"subject{sid}_eeg_epochs_*.npz"))
    assert len(c) == 1, f"subject{sid} in {folder}: expected 1 .npz, found {c}"
    return c[0]


ok = True
plan = []
for sid, drop in DROP.items():
    with np.load(one_file(REF, sid), allow_pickle=True) as z:
        ref = z["labels"].astype(np.int64)
    for band in BANDS:
        path = one_file(band, sid)
        with np.load(path, allow_pickle=True) as z:
            arrays = {k: z[k] for k in z.files}
        n = len(arrays["labels"])
        tag = f"subject{sid} [{band}]"
        if n == len(ref) and np.array_equal(arrays["labels"].astype(np.int64), ref):
            print(f"{tag}: already matches 4-40 ({n} trials), nothing to do")
            continue
        if n != len(ref) + len(drop):
            print(f"{tag}: has {n} trials, expected {len(ref) + len(drop)} -> NOT FIXING")
            ok = False
            continue
        keep = np.ones(n, dtype=bool)
        keep[drop] = False
        if not np.array_equal(arrays["labels"][keep].astype(np.int64), ref):
            print(f"{tag}: labels do NOT match 4-40 after dropping -> NOT FIXING")
            ok = False
            continue
        trimmed = [k for k, v in arrays.items() if v.ndim >= 1 and v.shape[0] == n]
        untouched = [k for k in arrays if k not in trimmed]
        print(f"{tag}: {n} -> {int(keep.sum())} trials, labels match 4-40 exactly")
        print(f"    per-trial arrays trimmed: {trimmed}")
        print(f"    left as they are:         {untouched}")
        plan.append((path, arrays, keep, trimmed))

if not ok:
    sys.exit("\nAt least one file did not pass the checks. Nothing was written.")
if not apply:
    sys.exit("\nDry run only. Re-run with --apply to write the fix.")

for path, arrays, keep, trimmed in plan:
    with zipfile.ZipFile(path) as zf:
        compressed = any(i.compress_type != zipfile.ZIP_STORED for i in zf.infolist())
    backup_dir = os.path.join(os.path.dirname(path), "_untrimmed_originals")
    os.makedirs(backup_dir, exist_ok=True)
    backup = os.path.join(backup_dir, os.path.basename(path))
    assert not os.path.exists(backup), f"backup already exists: {backup}"
    new = {k: (v[keep] if k in trimmed else v) for k, v in arrays.items()}
    tmp = path + ".tmp.npz"
    (np.savez_compressed if compressed else np.savez)(tmp, **new)
    shutil.move(path, backup)
    os.replace(tmp, path)
    print(f"wrote {path}\n   original kept at {backup}")
print("\nDone. Now re-run the smoke test.")
