"""
Data loading, leak-free per-subject alignment, Stage 2 configuration lookup,
and unlabeled physiological FiLM conditioning scalars for Stage 4.

Design invariants (matching run_shallow_all.py and personalized/run_personalized.py):
  1. Outer 5-fold and inner 25% validation splits come from the exact same
     subject_splits(y8, subj_id, n_splits=5) function, so every (subject, fold)
     uses the identical train / val / test trial indices as the baseline, Arm A,
     and Arm B.
  2. Euclidean Alignment (EA), z-score normalization, and FiLM conditioning
     scalars are computed strictly from training-fold trials (tr8) without labels.
     Test folds (te8) and validation folds (va8) never leak into any statistics.
"""

import gc
import glob
import os
import re
import numpy as np
import pandas as pd
from scipy.signal import decimate, welch
from sklearn.model_selection import StratifiedKFold, train_test_split


SAMPLING_RATE = 250
WINDOWS_MS = [800, 1500, 3000, 4000]
EARLY_EXIT_WINDOWS = [800, 1500]
N_FOLDS = 5
N_CLASSES = 8
N_JOINTS = 4

JOINT_NAMES = {
    0: "HOC", 1: "WFE", 2: "WAA", 3: "EPS",
    4: "EFE", 5: "SPS", 6: "SAA", 7: "SFE",
}
JOINT_GROUP_NAMES = {0: "Hand", 1: "Wrist", 2: "Elbow", 3: "Shoulder"}
# Maps 8 movement classes -> 4 joint-level classes (Hand / Wrist / Elbow / Shoulder)
CLASS8_TO_JOINT4 = np.array([0, 1, 1, 2, 2, 3, 3, 3], dtype=np.int64)
JOINT4_CLASS_INDICES = {
    0: [0],          # Hand: HOC
    1: [1, 2],       # Wrist: WFE, WAA
    2: [3, 4],       # Elbow: EPS, EFE
    3: [5, 6, 7],    # Shoulder: SPS, SAA, SFE
}

TEMPORAL_SCALES = {
    "fast": dict(fs=250, decim=1, kernel=25, pool=75, stride=15),   # 0.10 s kernel
    "slow": dict(fs=50,  decim=5, kernel=25, pool=25, stride=5),    # 0.50 s kernel
}
FIXED_CONFIG = dict(band="4-40", temporal="fast", channels="bilateral", n_spat=40)


def get_band_roots(drive_root):
    return {
        "0.5-3": os.path.join(drive_root, "fixationcrossbaseline_0.5_3hz_MIonly"),
        "8-30":  os.path.join(drive_root, "fixationcrossbaseline_8_30hz_MIonly"),
        "4-40":  os.path.join(drive_root, "datasetpaper_4_40hz_MIonly"),
    }


def subject_splits(y8, subj_id, n_splits=5, repeat_offset=0):
    """Exact fold split shared with run_shallow_all.py and run_personalized.py.

    When repeat_offset == 0 (default), reproduces the exact 90 (subject, fold)
    splits used in all prior baseline, Arm A, and Arm B runs. Non-zero
    repeat_offset (e.g. 1000, 2000) supports 3-repeat nested outer CV.
    """
    idx = np.arange(len(y8))
    rs = int(42 + subj_id + repeat_offset)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=rs)
    out = []
    for trainval, test in skf.split(idx, y8):
        tr, va = train_test_split(
            trainval, test_size=0.25, random_state=rs, stratify=y8[trainval]
        )
        out.append((np.sort(tr), np.sort(va), np.sort(test)))
    return out


def subject_number(path):
    m = re.search(r"subject(\d+)", os.path.basename(path), re.IGNORECASE)
    return int(m.group(1)) if m else 0


def list_subjects(band_root):
    return sorted({
        subject_number(p)
        for p in glob.glob(os.path.join(band_root, "subject*_eeg_epochs_*.npz"))
    })


def read_band_npz(band_roots, subject, band):
    root = band_roots[band]
    cands = glob.glob(os.path.join(root, f"subject{subject}_eeg_epochs_*.npz"))
    if len(cands) != 1:
        raise FileNotFoundError(
            f"subject{subject} in {band} ({root}): expected 1 .npz, found {cands}"
        )
    with np.load(cands[0], allow_pickle=True) as z:
        X = z["data"].astype(np.float32).copy()
        y = z["labels"].astype(np.int64).copy()
        ch = None
        for k in ("ch_names", "channels", "channel_names", "chanlocs"):
            if k in z.files:
                ch = [str(c).strip() for c in z[k]]
                break
    return X, y, ch


def verify_and_get_channel_names(band_roots, subjects, bands_needed):
    """Verify trial/label alignment across bands and return canonical ch_names."""
    ref_band = "4-40"
    _, _, ch_names = read_band_npz(band_roots, subjects[0], ref_band)
    problems = []
    for s in subjects:
        with np.load(
            glob.glob(os.path.join(band_roots[ref_band], f"subject{s}_eeg_epochs_*.npz"))[0],
            allow_pickle=True,
        ) as z:
            ref_y = z["labels"].astype(np.int64)
        for band in bands_needed:
            if band == ref_band:
                continue
            cands = glob.glob(os.path.join(band_roots[band], f"subject{s}_eeg_epochs_*.npz"))
            if len(cands) != 1:
                problems.append(f"subject{s}: missing file in {band}")
                continue
            with np.load(cands[0], allow_pickle=True) as z:
                yb = z["labels"].astype(np.int64)
            if len(yb) != len(ref_y) or not np.array_equal(yb, ref_y):
                problems.append(
                    f"subject{s}: label mismatch between {band} (n={len(yb)}) and {ref_band} (n={len(ref_y)})"
                )
    if problems:
        raise RuntimeError(
            "Band folders are not trial-aligned:\n  " + "\n  ".join(problems)
        )
    return ch_names


def contralateral_mask(ch_names, n_channels):
    """Left-hemisphere (odd) + midline (z) electrodes for right-arm MI."""
    if ch_names is None or len(ch_names) != n_channels:
        return None
    keep = []
    for i, name in enumerate(ch_names):
        s = name.strip()
        m = re.search(r"(\d+)$", s)
        if s.lower().endswith("z"):
            keep.append(i)
        elif m and int(m.group(1)) % 2 == 1:
            keep.append(i)
    return np.array(keep, dtype=int) if len(keep) >= 8 else None


def hemisphere_motor_masks(ch_names):
    """Return (contra_idx, ipsi_idx, noise_ref_idx, fm_theta_idx) from 10-20 names."""
    contra, ipsi, noise_ref, fm_theta = [], [], [], []
    motor_prefixes = ("FC", "C", "CP")
    noise_prefixes = ("FP", "O", "CB")
    for i, raw in enumerate(ch_names):
        s = raw.strip().upper()
        if s in ("FZ", "FCZ"):
            fm_theta.append(i)
        if any(s.startswith(p) for p in noise_prefixes):
            noise_ref.append(i)
        # Check motor strip (exclude FT/TP temporal edges, match FC/C/CP + digit)
        m = re.match(r"^(FC|C|CP)(\d+)$", s)
        if m:
            num = int(m.group(2))
            if num % 2 == 1:
                contra.append(i)
            else:
                ipsi.append(i)
    # Sensible fallbacks for synthetic tests without standard 10-20 labels
    n = len(ch_names)
    if not contra or not ipsi:
        half = max(1, n // 2)
        contra = list(range(0, half))
        ipsi = list(range(half, min(n, 2 * half)))
    if not noise_ref:
        noise_ref = [0, max(0, n - 1)]
    if not fm_theta:
        fm_theta = [0]
    return (
        np.array(contra, dtype=int),
        np.array(ipsi, dtype=int),
        np.array(noise_ref, dtype=int),
        np.array(fm_theta, dtype=int),
    )


def euclidean_alignment_matrix(X_fit):
    """Symmetric inverse square-root of training-fold mean covariance (unlabeled)."""
    covs = np.matmul(X_fit, X_fit.transpose(0, 2, 1)) / X_fit.shape[2]
    R = covs.mean(axis=0).astype(np.float64)
    R = 0.5 * (R + R.T)
    w, V = np.linalg.eigh(R)
    w = np.maximum(w, w.max() * 1e-6)
    return ((V * (w ** -0.5)) @ V.T).astype(np.float32)


def z_score_normalize(X_train, X_val, X_test):
    """Per-channel z-score normalization fitted on training trials only."""
    means = np.mean(X_train, axis=(0, 2), keepdims=True)
    stds = np.std(X_train, axis=(0, 2), keepdims=True)
    stds = np.where(stds == 0, 1.0, stds)
    return (
        ((X_train - means) / stds).astype(np.float32),
        ((X_val - means) / stds).astype(np.float32),
        ((X_test - means) / stds).astype(np.float32),
    )


def add_gaussian_noise_augmentation(X, noise_level=0.15, random_seed=None):
    """Exact baseline augmentation recipe: X + noise_level * std * N(0, 1)."""
    rng = np.random.RandomState(int(random_seed)) if random_seed is not None else np.random
    # Note: run_shallow_all.py / run_personalized.py use global np.random.seed(int(random_seed))
    if random_seed is not None:
        np.random.seed(int(random_seed))
        channel_stds = np.std(X, axis=(0, 2), keepdims=True)
        noise = np.random.normal(loc=0.0, scale=noise_level * channel_stds, size=X.shape)
    else:
        channel_stds = np.std(X, axis=(0, 2), keepdims=True)
        noise = rng.normal(loc=0.0, scale=noise_level * channel_stds, size=X.shape)
    return (X + noise).astype(np.float32)


def random_time_shift_trials(X, max_shift_samples, seed):
    """Optional +-200 ms random time-shift augmentation with edge replication."""
    if max_shift_samples <= 0:
        return X
    rng = np.random.RandomState(int(seed))
    n, c, t = X.shape
    out = np.empty_like(X)
    shifts = rng.randint(-max_shift_samples, max_shift_samples + 1, size=n)
    for i, sh in enumerate(shifts):
        if sh == 0:
            out[i] = X[i]
        elif sh > 0:
            out[i, :, :sh] = X[i, :, :1]
            out[i, :, sh:] = X[i, :, : t - sh]
        else:
            k = -sh
            out[i, :, : t - k] = X[i, :, k:]
            out[i, :, t - k :] = X[i, :, -1:]
    return out


def load_stage2_configs(configs_csv_path=None):
    """Load frozen Stage 2 configurations per (subject, fold), or default FIXED_CONFIG.

    In Stage 4, all 18 subjects share one ShallowConvNet backbone, so temporal
    scale and n_spat must be compatible with the shared backbone; per-subject band
    and contra/bilateral masking (zeroing excluded channels in 62-ch space) are
    honored per subject. Note that in the completed Stage 2 run, all 90/90 units
    selected FIXED_CONFIG (4-40 Hz, fast, bilateral, n_spat=40).
    """
    table = {}
    if configs_csv_path and os.path.exists(configs_csv_path):
        df = pd.read_csv(configs_csv_path)
        for _, row in df.iterrows():
            s = int(row["subject"])
            f = int(row["fold"]) - 1
            table[(s, f)] = dict(
                band=str(row["band"]),
                temporal=str(row["temporal"]),
                channels=str(row["channels"]),
                n_spat=int(row["n_spat"]),
            )
    return table


def prepare_subject_fold_window(
    X_band, ch_names, cfg, window_ms, tr_idx, va_idx, te_idx,
    use_ea=True, shared_temporal="fast"
):
    """Crop window, apply channel mask (preserving 62-ch layout for shared backbone),
    decimate if needed, align on tr_idx only, and z-score on tr_idx only.
    """
    ts = TEMPORAL_SCALES[shared_temporal]
    n_samp = min(int(window_ms * SAMPLING_RATE / 1000), X_band.shape[2])
    Xw = X_band[:, :, :n_samp].copy()

    if ts["decim"] > 1:
        Xw = decimate(Xw, ts["decim"], axis=-1, zero_phase=True).astype(np.float32)

    if use_ea:
        P = euclidean_alignment_matrix(Xw[tr_idx])
        Xw = np.matmul(P, Xw).astype(np.float32)

    Xtr, Xva, Xte = z_score_normalize(Xw[tr_idx], Xw[va_idx], Xw[te_idx])

    if cfg.get("channels") == "contra":
        keep = contralateral_mask(ch_names, Xw.shape[1])
        if keep is not None:
            mask = np.zeros((1, Xw.shape[1], 1), dtype=np.float32)
            mask[:, keep, :] = 1.0
            Xtr = Xtr * mask
            Xva = Xva * mask
            Xte = Xte * mask

    return np.ascontiguousarray(Xtr), np.ascontiguousarray(Xva), np.ascontiguousarray(Xte)


def compute_subject_raw_film_scalars(
    X_slow_tr, X_broad_tr, ch_names, include_theta=False
):
    """Compute unlabeled physiological scalars from ONE subject's training trials (tr8).

    Zero class labels are touched; validation and test trials are never passed in.

    Scalars:
      1. slow_snr:
         Log amplitude-over-noise of slow cortical potentials (0.5-3 Hz) during
         early motor imagery (0-1500 ms, where MRCP peaks) over sensorimotor
         channels (FC/C/CP) relative to non-motor reference channels (FP/O/CB).
      2. ipsi_contra_ratio:
         Ratio of ipsilateral (right-hemisphere) to contralateral (left-hemisphere)
         slow-band (0.5-3 Hz) RMS amplitude over homologous sensorimotor channels.
      3. fm_theta (optional exploratory arm):
         Relative frontal-midline theta power (4-8 Hz / 4-40 Hz Welch PSD) at
         FZ and FCZ during imagery, proxy for imagery compliance.
    """
    contra_idx, ipsi_idx, noise_idx, fm_idx = hemisphere_motor_masks(ch_names)
    motor_idx = np.unique(np.concatenate([contra_idx, ipsi_idx]))

    n_early = min(int(1.5 * SAMPLING_RATE), X_slow_tr.shape[2])
    motor_rms = float(np.sqrt(np.mean(X_slow_tr[:, motor_idx, :n_early] ** 2) + 1e-12))
    noise_rms = float(np.sqrt(np.mean(X_slow_tr[:, noise_idx, :n_early] ** 2) + 1e-12))
    slow_snr = float(np.log((motor_rms + 1e-8) / (noise_rms + 1e-8)))

    ipsi_rms = float(np.sqrt(np.mean(X_slow_tr[:, ipsi_idx, :] ** 2) + 1e-12))
    contra_rms = float(np.sqrt(np.mean(X_slow_tr[:, contra_idx, :] ** 2) + 1e-12))
    ipsi_contra_ratio = float(ipsi_rms / (contra_rms + 1e-8))

    if not include_theta:
        return np.array([slow_snr, ipsi_contra_ratio], dtype=np.float32)

    # Frontal-midline theta (4-8 Hz relative to 4-40 Hz) on FZ/FCZ in broadband tr8
    xfm = X_broad_tr[:, fm_idx, :]
    nperseg = min(250, xfm.shape[-1])
    freqs, psd = welch(xfm, fs=SAMPLING_RATE, nperseg=nperseg, axis=-1)
    theta_mask = (freqs >= 4.0) & (freqs <= 8.0)
    total_mask = (freqs >= 4.0) & (freqs <= 40.0)
    theta_pow = float(np.mean(psd[..., theta_mask])) if np.any(theta_mask) else 0.0
    total_pow = float(np.mean(psd[..., total_mask])) + 1e-12
    fm_theta = float(np.log((theta_pow + 1e-12) / total_pow))
    return np.array([slow_snr, ipsi_contra_ratio, fm_theta], dtype=np.float32)


def zscore_film_across_subjects(raw_dict):
    """Z-score per-subject raw FiLM vectors across all 18 subjects in the fold."""
    subjs = sorted(raw_dict.keys())
    mat = np.stack([raw_dict[s] for s in subjs], axis=0)   # (S, d)
    mu = mat.mean(axis=0, keepdims=True)
    sd = mat.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    zmat = ((mat - mu) / sd).astype(np.float32)
    return {s: zmat[i] for i, s in enumerate(subjs)}, mu.squeeze(0), sd.squeeze(0)


def derangement_permutation(subjects, seed):
    """Deterministic derangement of subjects so NO subject keeps its own FiLM scalar."""
    subjs = list(sorted(subjects))
    n = len(subjs)
    if n <= 1:
        return {s: s for s in subjs}
    rng = np.random.RandomState(int(seed))
    for _ in range(10000):
        perm = rng.permutation(n)
        if not np.any(perm == np.arange(n)):
            return {subjs[i]: subjs[int(perm[i])] for i in range(n)}
    # Cyclic shift fallback (guaranteed derangement)
    return {subjs[i]: subjs[(i + 1) % n] for i in range(n)}


def cleanup_memory():
    gc.collect()
