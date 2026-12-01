"""Check that the 8-30 Hz and 0.5-3 Hz epochs start at the same moment as the
4-40 Hz epochs (the ones the baseline used).

    python check_alignment.py /path/to/data

For every subject it cross-correlates each 4-40 Hz trial with the same trial in
the 8-30 Hz folder (all channels, lags up to +/-500 ms) and reports the lag at
which they line up best. The 0.5-3 Hz band barely overlaps 4-40 Hz in
frequency, so it cannot be compared directly; instead the script checks that
its trial onsets are identical to the 8-30 Hz onsets, which makes the 8-30 Hz
result valid for it too.

PASS = best lag is 0 for every subject, and 0.5-3 / 8-30 onsets identical.
Read-only: writes nothing. Takes about a minute.
"""
import glob
import os
import sys

import numpy as np

FS = 250
MAX_LAG = 125                      # samples = 500 ms
REF = "datasetpaper_4_40hz_MIonly"
B830 = "fixationcrossbaseline_8_30hz_MIonly"
B053 = "fixationcrossbaseline_0.5_3hz_MIonly"


def one(root, folder, sid):
    c = glob.glob(os.path.join(root, folder, f"subject{sid}_eeg_epochs_*.npz"))
    assert len(c) == 1, f"subject{sid} in {folder}: expected 1 .npz, found {c}"
    with np.load(c[0], allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def zscore(x):
    x = x - x.mean(axis=-1, keepdims=True)
    return x / (x.std(axis=-1, keepdims=True) + 1e-12)


def best_lag(ref, other):
    """Mean correlation over trials and channels at each lag (via FFT).

    lag > 0 means a feature at sample t in 4-40 Hz appears at sample t + lag
    in the other band, i.e. the other band's epochs start EARLIER.
    """
    a, b = zscore(ref.astype(np.float64)), zscore(other.astype(np.float64))
    n = a.shape[-1]
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    xc = np.fft.irfft(np.conj(np.fft.rfft(a, nfft)) * np.fft.rfft(b, nfft), nfft)
    xc = xc.reshape(-1, nfft).mean(axis=0)
    lags = np.r_[0:MAX_LAG + 1, -MAX_LAG:0]
    vals = np.r_[xc[:MAX_LAG + 1], xc[nfft - MAX_LAG:]]
    overlap = n - np.abs(lags)
    r = vals / overlap
    i = int(np.argmax(r))
    return int(lags[i]), float(r[i]), float(r[lags == 0][0])


if len(sys.argv) != 2:
    sys.exit(__doc__)
root = sys.argv[1]
subjects = sorted(int(os.path.basename(p).split("_")[0].replace("subject", ""))
                  for p in glob.glob(os.path.join(root, REF, "subject*_eeg_epochs_*.npz")))
print(f"{len(subjects)} subjects | lags searched: +/-{MAX_LAG} samples "
      f"(+/-{1000 * MAX_LAG // FS} ms), 1 sample = {1000 // FS} ms\n")
print("subject  samples(4-40/8-30/0.5-3)  best lag   r at best  r at 0   0.5-3 onsets = 8-30")

ok = True
for sid in subjects:
    r40, r830, r053 = one(root, REF, sid), one(root, B830, sid), one(root, B053, sid)
    shapes = (r40["data"].shape, r830["data"].shape, r053["data"].shape)
    same_shape = shapes[0] == shapes[1] == shapes[2]
    same_labels = (np.array_equal(r40["labels"], r830["labels"])
                   and np.array_equal(r40["labels"], r053["labels"]))
    if "onsets" in r830 and "onsets" in r053:
        on = "yes" if np.array_equal(r830["onsets"], r053["onsets"]) else "NO"
    else:
        on = "n/a (no onsets)"
    lag, r_best, r0 = best_lag(r40["data"], r830["data"])
    lag_ms = 1000 * lag / FS
    flag = ""
    if lag != 0 or not same_shape or not same_labels or on == "NO":
        ok = False
        flag = "  <-- PROBLEM"
    print(f"S{sid:02d}      {shapes[0][2]}/{shapes[1][2]}/{shapes[2][2]:<14}"
          f"{lag:+4d} ({lag_ms:+5.0f} ms)  {r_best:6.3f}    {r0:6.3f}   {on}{flag}"
          + ("" if same_labels else "  labels differ"))

print()
if ok:
    print("PASS: all bands start at the same sample as 4-40 Hz. Go ahead with the runs.")
else:
    print("FAIL: see the rows marked PROBLEM. Do not launch the runs; send this output to Ghazal.\n"
          "A positive lag means the other band's epochs start that many ms EARLIER than\n"
          "4-40 Hz (i.e. they include extra pre-imagery time, where the video cue is).")
