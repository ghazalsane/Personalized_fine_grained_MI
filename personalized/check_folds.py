"""Fingerprint the data files and the cross-validation folds.

Run this on every machine/account that will run run_shallow_all.py or
run_personalized.py, BEFORE training:

    python check_folds.py /path/to/datasetpaper_4_40hz_MIonly

If the last line (OVERALL) is the same for two people, they have the same data
files and will train, validate and test on exactly the same trials.
Takes a few seconds. Needs only numpy and scikit-learn.
"""
import glob
import hashlib
import os
import re
import sys

import numpy as np
import sklearn
from sklearn.model_selection import StratifiedKFold, train_test_split


# Verbatim from run_shallow_all.py / run_personalized.py.
def subject_splits(y8, subj_id, n_splits=5):
    idx = np.arange(len(y8))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True,
                          random_state=int(42 + subj_id))
    out = []
    for trainval, test in skf.split(idx, y8):
        tr, va = train_test_split(trainval, test_size=0.25,
                                  random_state=int(42 + subj_id),
                                  stratify=y8[trainval])
        out.append((np.sort(tr), np.sort(va), np.sort(test)))
    return out


def short(h):
    return h.hexdigest()[:12]


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h


if len(sys.argv) != 2:
    sys.exit(__doc__)
root = sys.argv[1]
files = glob.glob(os.path.join(root, "subject*_eeg_epochs_*.npz"))
by_subject = {int(re.search(r"subject(\d+)", os.path.basename(p), re.I).group(1)): p
              for p in files}
assert by_subject, f"no subject*_eeg_epochs_*.npz files in {root}"

print(f"numpy {np.__version__} | scikit-learn {sklearn.__version__}")
print(f"{len(by_subject)} subjects in {root}\n")
print("subject  trials  data file     labels        folds")
overall_data, overall_folds = hashlib.sha256(), hashlib.sha256()
for sid in sorted(by_subject):
    with np.load(by_subject[sid], allow_pickle=True) as z:
        y = z["labels"].astype(np.int64).copy()
    fh = file_hash(by_subject[sid])
    lh = hashlib.sha256(y.tobytes())
    sh = hashlib.sha256()
    for tr, va, te in subject_splits(y, sid):
        for part in (tr, va, te):
            sh.update(part.astype(np.int64).tobytes())
            sh.update(b"|")
    print(f"S{sid:02d}      {len(y):>4}    {short(fh)}  {short(lh)}  {short(sh)}")
    overall_data.update(fh.digest())
    overall_folds.update(lh.digest())
    overall_folds.update(sh.digest())

print(f"\nOVERALL  data {short(overall_data)}  folds {short(overall_folds)}")
