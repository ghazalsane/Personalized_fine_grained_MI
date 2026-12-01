# Personalized Fine-Grained Motor Imagery — Perlmutter Arrays 62318864, 62318873, 62318875

This package reports three completed experimental arms of the repository's
unchanged [`run_personalized.py`](../../personalized/run_personalized.py),
source commit `ff1584bb74bf3e95ad56f8c0597a0a19301b565a` (SHA-256
`ff9feb27d397b7e8663f0e56b22af7ce7cb96bf02e89f5d58d20cd6a4f623f7d`). All 18
subjects, 28 binary joint pairs, four EEG windows, and five folds completed
successfully across every arm (90 `(subject, fold)` units per arm; 2,016
subject/pair/window accuracy values and 10,080 fold results per arm).

| Arm | Folder | CLI flags | Perlmutter array | Shards | Status |
| --- | --- | --- | --- | ---: | --- |
| **Sanity check** | `mi_cmp_fixed_noea/` | `--arm fixed --no-ea` | `62318864` | 10 (`0-9`) | 90/90 units, COMPLETED (`0:0`) |
| **Arm A (personalized)** | `mi_cmp_personalized/` | *(default)* | `62318873` | 10 (`0-9`) | 90/90 units, COMPLETED (`0:0`) |
| **Arm B (personalized + 8-class init)** | `mi_cmp_personalized_ft8/` | `--init 8class` | `62318875` | 10 (`0-9`) | 90/90 units, COMPLETED (`0:0`) |

---

## Results

### Mean test accuracy across windows

| EEG window | Samples at 250 Hz | Baseline (Seed 42) | Baseline (4-Seed Mean) | Sanity (`fixed, no-ea`) | Arm A (`personalized`) | Arm B (`init 8class`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 800 ms | 200 | 57.92% | 57.78% | 57.92% | 57.92% | 57.72% |
| 1,500 ms | 375 | 58.69% | 58.81% | 58.72% | 58.72% | 58.57% |
| 3,000 ms | 750 | 59.50% | 59.27% | 59.55% | 59.55% | **59.89%** |
| 4,000 ms | 1,000 | 58.71% | 58.86% | 58.74% | 58.74% | **59.34%** |

Values are macro averages over all 18 subjects and 28 pairs, rounded only for
display. Full-precision values remain in each arm's `all_pairs_per_subject.csv`.
All windows, subjects, pairs, and folds are retained.

### Early-exit cascade summary (over the four windows)

| Arm | Accuracy with early exit | Accuracy, no early exit | Mean decision time (full = 4,000 ms) |
| --- | ---: | ---: | ---: |
| Sanity (`fixed, no-ea`) | 59.66% | 61.41% | 1,411 ms |
| Arm A (`personalized`) | 59.66% | 61.41% | 1,411 ms |
| Arm B (`init 8class`) | **59.81%** | **62.02%** | 1,465 ms |

### Comparison against the four-seed ShallowConvNet baseline

Evaluated with [`compare_to_baseline.py`](../../personalized/compare_to_baseline.py)
against the mean of `mi_cmp_baseline` (seed 42) and `mi_cmp_baseline_seed{100042,200042,300042}`
(all 2,016 cells matched). The unit of analysis is the subject (each subject's
mean across 28 pairs). `p_value` is the exact two-sided paired sign-flip
permutation test across the 18 subjects, uncorrected across the four windows.
`seed_sd_pp` is the median across subjects of the between-seed SD of the four
baseline runs.

#### Arm A (`mi_cmp_personalized`) vs. 4-seed baseline mean

| Window | Baseline | Arm A | Gain (pp) | Subjects better | `p_value` | Gain vs. min/max seed (pp) | `seed_sd_pp` |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: |
| 800 ms | 57.781 | 57.919 | +0.138 | 11/18 | 0.479 | -0.002 / +0.320 | 0.628 |
| 1,500 ms | 58.812 | 58.720 | -0.092 | 6/18 | 0.672 | -0.384 / +0.144 | 1.027 |
| 3,000 ms | 59.270 | 59.546 | +0.276 | 11/18 | 0.098 | +0.050 / +0.538 | 0.733 |
| 4,000 ms | 58.860 | 58.735 | -0.125 | 8/18 | 0.516 | -0.317 / +0.064 | 0.643 |

#### Arm B (`mi_cmp_personalized_ft8`) vs. 4-seed baseline mean

| Window | Baseline | Arm B | Gain (pp) | Subjects better | `p_value` | Gain vs. min/max seed (pp) | `seed_sd_pp` |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: |
| 800 ms | 57.781 | 57.723 | -0.058 | 9/18 | 0.845 | -0.198 / +0.124 | 0.628 |
| 1,500 ms | 58.812 | 58.569 | -0.243 | 9/18 | 0.413 | -0.536 / -0.007 | 1.027 |
| 3,000 ms | 59.270 | 59.888 | **+0.618** | 12/18 | **0.043** | +0.392 / +0.880 | 0.733 |
| 4,000 ms | 58.860 | 59.343 | **+0.482** | 14/18 | 0.150 | +0.290 / +0.672 | 0.643 |

### Personalization search and safeguard behavior

In both Arm A and Arm B, the 2-SE baseline safeguard kept the default baseline
configuration (`band=4-40`, `temporal=fast`, `channels=bilateral`, `n_spat=40`,
`ea=False`) in **90/90 units** (`0/18` subjects left the baseline configuration
in ≥ 4 of 5 folds):

- **Factor stability (≥ 4/5 folds):** 18/18 subjects on all four factors
  (`4-40`, `fast`, `bilateral`, `40`).
- **8-class accuracy of chosen config:** inner validation `24.24%`, held-out
  test `20.16%` (chance `12.5%`); selection gap `+4.08 pp` (val minus test).
- **Stage 1 band screen:** MI and Fisher criteria agreed in `68%` of units.
- **Implication for analysis:** Because the safeguard retained the baseline
  configuration in all 90 units, Arm A matches the sanity arm exactly, and the
  accuracy differences in Arm B (`+0.618 pp` at 3,000 ms, `+0.482 pp` at
  4,000 ms vs. the 4-seed baseline; `+0.392 pp` and `+0.632 pp` vs. seed 42)
  isolate the effect of **8-class backbone initialization** (`--init 8class`).

### Sanity arm vs. seed-42 baseline verification

| Window | Baseline (Seed 42) | Sanity (`fixed, no-ea`) | `delta_pp` | Subjects better | Pairs better | `p_value` | `max_abs_cell_diff` |
| --- | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| 800 ms | 57.922 | 57.919 | -0.002 | 6/18 | 13/28 | 1.000 | 3.75 |
| 1,500 ms | 58.690 | 58.720 | +0.030 | 10/18 | 20/28 | 0.349 | 3.75 |
| 3,000 ms | 59.497 | 59.546 | +0.050 | 11/18 | 18/28 | 0.047 | 6.25 |
| 4,000 ms | 58.710 | 58.735 | +0.025 | 6/18 | 14/28 | 0.377 | 3.75 |

> **Flag for analysis:** Macro window means agree with the seed-42 baseline
> within `-0.002` to `+0.050 pp`, **however** `max_abs_cell_diff` is `3.75` to
> `6.25 pp` rather than `0.0`. Both runs used Perlmutter A100-SXM4-40GB GPUs and
> `pytorch/2.8.0`; this cell-level difference should be inspected when comparing
> `run_personalized.py` against `run_shallow_all.py`.

---

## Tables and stored files

Each arm directory (`mi_cmp_fixed_noea/`, `mi_cmp_personalized/`,
`mi_cmp_personalized_ft8/`) contains:

| File / subfolder | Contents |
| --- | --- |
| `all_pairs_per_subject.csv` | 2,016 rows: `pair, subject, window_ms, accuracy, n_test` |
| `per_fold.csv` | 10,080 rows: per-fold test and validation accuracies across all 18 × 28 × 4 × 5 fits |
| `pair_x_window_mean.csv` | 28 pairs × 4 windows macro accuracy matrix |
| `configs.csv` | Per-unit selected config, Stage 1/2 diagnostics, and 8-class val/test accuracy |
| `cascade.csv` | Early-exit cascade accuracy and mean decision time per subject/pair |
| `stability.csv` | Factor stability across folds per subject (Arms A & B) |
| `vs_baseline_cells.csv` | Cell-by-cell delta against the seed-42 baseline (2,016 rows) |
| `vs_baseline_summary.csv` | Window-level paired sign-flip summary against seed-42 baseline |
| `vs_baseline_seedmean.csv` | Window-level comparison against the 4-seed baseline mean (Arms A & B) |
| `units/S01_F0.json` … `S18_F4.json` | Raw per-unit JSON outputs (90 files per arm) |

Additional run logs and compute reports are stored in [`personalized/`](../../personalized/):
- [`step6_results.txt`](../../personalized/step6_results.txt): verbatim stdout from `--merge` and `compare_to_baseline.py`
- [`compute_report.txt`](../../personalized/compute_report.txt), [`report_gpu_usage.csv`](../../personalized/report_gpu_usage.csv), [`report_section_timings.csv`](../../personalized/report_section_timings.csv): aggregated GPU telemetry and section-level runtime tables
- [`SLRUM_accounting.out`](../../personalized/SLRUM_accounting.out): raw `sacct` output for all 30 array tasks (`62318864`, `62318873`, `62318875`)

---

## Data alignment and methodology

### Multi-band trial alignment (Subjects 1 and 5)
The `datasetpaper_4_40hz_MIonly` folder (18 subjects × 320 trials × 62 channels ×
1,000 samples at 250 Hz; 40 trials per class) served as the untouched reference.
Pre-run verification detected extra trials in `fixationcrossbaseline_0.5_3hz_MIonly`
and `fixationcrossbaseline_8_30hz_MIonly` for two subjects:
- **Subject 1:** 360 trials (one extra 40-trial run at 0-based indices `160..199`)
- **Subject 5:** 321 trials (one extra class-7 trial at index `200`)

Dropping those indices via [`trim_extra_trials.py`](../../personalized/trim_extra_trials.py)
yielded an exact 320/320 label match with `4-40` Hz and strong trial-by-trial
EEG waveform correlation (`4-40` vs. `8-30` Hz mean `r = 0.64–0.70`, `min r = 0.44`
on S1 and `r = 0.65`, `min r = 0.53` on S5, vs. `r ≈ 0.00` shifted by 1 trial).
Original untrimmed files were archived under `_untrimmed_originals/` inside each
band folder, and `4-40` Hz was never modified.

### Pipeline summary
- **Splits (no leakage):** Identical 5-fold stratified outer splits (`random_state = 42 + subject_id`) and 25% stratified validation split as `run_shallow_all.py`. Test trials are never touched during Stage 1 or Stage 2.
- **Stage 1 (Band screen):** Ranks `0.5-3`, `8-30`, and `4-40` Hz using MI and Fisher separability on the fold's 8-class training pool; keeps top 2 bands.
- **Stage 2 (Config search + safeguard):** ASHA (`rungs=[8, 16, 32, 50]`, `eta=2`) over `2 bands × 2 temporal scales (fast/slow) × 2 channel sets (contra/bilateral) × 3 spatial filter counts (20/40/80) = 24` configs on the 8-class task. Finalists are evaluated with 4-fold inner cross-validation on the 256 training/validation trials alongside the baseline configuration, which is replaced only if a finalist beats it by more than `2.0` standard errors (`--margin-se 2.0`).
- **Stage 3 (Pair models + cascade):** Freezes the selected config and trains 28 binary ShallowConvNet models at 4 windows (`800, 1500, 3000, 4000 ms`, 50 epochs, Adam `lr=1e-3`, `weight_decay=1e-4`, noise `0.15`). Arm B initializes each pair model's convolutional backbone (`conv_time`, `conv_spat`, `bn`) from an 8-class model trained on the same fold and window. Early-exit cascade thresholds are calibrated on validation logits and applied to test logits.
- **Determinism:** `PYTHONHASHSEED=42`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `pytorch/2.8.0`, and unmodified `run_personalized.py`. Passive section timing was recorded externally via [`profile_run.py`](../../personalized/profile_run.py) without modifying `run_personalized.py`, RNG state, or model outputs.

---

## GPU configuration, runtime, and telemetry

### Perlmutter SLURM configuration

| Setting | Observed value |
| --- | --- |
| System | NERSC Perlmutter |
| GPU per array task | 1 × NVIDIA A100-SXM4-40GB (`gpu&hbm40g`) |
| Parallelism per arm | 10 independent array tasks (`--array=0-9`, `NUM_SHARDS=10`, 9 units/GPU) |
| Account and queue | `m4431_g`; `--qos=shared` (`shared_gpu`) |
| CPU per task | 1 node, 1 task, 32 logical CPUs (16 physical cores) |
| Requested walltime limit | `03:00:00` per task |
| Environment module | `pytorch/2.8.0` (Python 3.12.11, PyTorch 2.8.0+cu129, CUDA 12.9) |
| Per-shard elapsed range (`sacct`) | Sanity: `34m45s–36m42s` · Arm A: `1h31m18s–1h47m02s` · Arm B: `1h35m59s–1h51m21s` |
| Peak host RAM (`MaxRSS`, `sacct`) | Sanity: `3.40 GiB` · Arm A: `6.50 GiB` · Arm B: `6.63 GiB` |

### GPU telemetry summary (10-second `nvidia-smi` polling across all 10 shards)

| Arm | JobID | Total GPU-hrs | GPU Util Mean / Max | VRAM Mean / Peak | Power Mean / Max | Mean Temp | Est. Energy |
| --- | --- | ---: | :---: | :---: | :---: | ---: | ---: |
| Sanity (`fixed, no-ea`) | `62318864` | 5.83 | 88.4% / 97% | 1,521 / 1,887 MiB | 253.9 / 292.1 W | 49.2 °C | 1.481 kWh |
| Arm A (`personalized`) | `62318873` | 16.47 | 89.6% / 100% | 1,637 / 3,101 MiB | 248.6 / 314.4 W | 48.9 °C | 4.095 kWh |
| Arm B (`init 8class`) | `62318875` | 17.24 | 89.3% / 100% | 1,633 / 3,101 MiB | 246.0 / 312.9 W | 51.1 °C | 4.242 kWh |
| **Total (all 3 arms)** | — | **39.54** | — | — | — | — | **9.818 kWh** |

### Section-by-section timing breakdown (sum across all 90 units per arm)

| Arm | Total Compute | Mean / Unit | Stage 1 (Band) | Stage 2 (Search) | Stage 3 (8-Class) | Stage 3 (Pairs) | Cascade | Other / Eval |
| --- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Sanity (`fixed, no-ea`) | 5.76 hrs | 3.84 min | 0.0 min (0.0%) | 0.0 min (0.0%) | 0.0 min (0.0%) | 322.5 min (93.3%) | 9.0 min (2.6%) | 14.2 min (4.1%) |
| Arm A (`personalized`) | 16.40 hrs | 10.93 min | 24.8 min (2.5%) | **615.6 min (62.6%)** | 0.0 min (0.0%) | 320.6 min (32.6%) | 9.0 min (0.9%) | 13.7 min (1.4%) |
| Arm B (`init 8class`) | 17.17 hrs | 11.45 min | 24.5 min (2.4%) | **615.6 min (59.8%)** | 45.1 min (4.4%) | 320.7 min (31.1%) | 8.7 min (0.8%) | 15.5 min (1.5%) |

---

## Regeneration and verification

To re-run the merge and four-seed baseline comparisons on a login node (no GPU
or raw EEG files required, only NumPy and pandas):

```bash
export MI_DRIVE_ROOT=/path/to/results_parent_containing_baselines_and_arms

python personalized/run_personalized.py --arm fixed --no-ea --merge
python personalized/run_personalized.py --merge
python personalized/run_personalized.py --init 8class --merge

python personalized/compare_to_baseline.py \
  results/personalized/mi_cmp_personalized \
  results/shallowconvnet/job-61441374/tables \
  results/shallowconvnet/array-62018478/seed-100042 \
  results/shallowconvnet/array-62018478/seed-200042 \
  results/shallowconvnet/array-62018478/seed-300042

python personalized/compare_to_baseline.py \
  results/personalized/mi_cmp_personalized_ft8 \
  results/shallowconvnet/job-61441374/tables \
  results/shallowconvnet/array-62018478/seed-100042 \
  results/shallowconvnet/array-62018478/seed-200042 \
  results/shallowconvnet/array-62018478/seed-300042
```

## Retention and scope

This package contains only lightweight accuracy tables, per-unit JSON summaries,
compute telemetry CSVs, and documentation (~9 MB total). Raw EEG `.npz` arrays
(7.2 GB), untrimmed dataset backups, and SLURM `.out` stdout logs remain excluded
from Git via [`.gitignore`](../../.gitignore).
