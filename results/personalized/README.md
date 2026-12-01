# Personalized fine-grained MI — Perlmutter arrays 62318864, 62318873, 62318875

This package holds the completed outputs of three arms run with the unchanged
[`run_personalized.py`](../../personalized/run_personalized.py), source commit
`ff1584bb74bf3e95ad56f8c0597a0a19301b565a` (SHA-256
`ff9feb27d397b7e8663f0e56b22af7ce7cb96bf02e89f5d58d20cd6a4f623f7d`). All 18
subjects, 28 binary joint pairs, four EEG windows, and five folds completed in
every arm (90 `(subject, fold)` units, 2,016 subject/pair/window cells, and
10,080 fold results per arm).

| Arm | Directory | CLI flags | Perlmutter array | Shards | Status |
| --- | --- | --- | --- | ---: | --- |
| Sanity check | `mi_cmp_fixed_noea/` | `--arm fixed --no-ea` | `62318864` | 10 (`0-9`) | 90/90 units, COMPLETED (`0:0`) |
| Arm A (personalized) | `mi_cmp_personalized/` | *(default)* | `62318873` | 10 (`0-9`) | 90/90 units, COMPLETED (`0:0`) |
| Arm B (personalized + 8-class init) | `mi_cmp_personalized_ft8/` | `--init 8class` | `62318875` | 10 (`0-9`) | 90/90 units, COMPLETED (`0:0`) |

## Results

### Mean test accuracy across windows

| EEG window | Samples at 250 Hz | Baseline (Seed 42) | Baseline (4-seed mean) | Sanity (`fixed, no-ea`) | Arm A (`personalized`) | Arm B (`init 8class`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 800 ms | 200 | 57.92% | 57.78% | 57.92% | 57.92% | 57.72% |
| 1,500 ms | 375 | 58.69% | 58.81% | 58.72% | 58.72% | 58.57% |
| 3,000 ms | 750 | 59.50% | 59.27% | 59.55% | 59.55% | 59.89% |
| 4,000 ms | 1,000 | 58.71% | 58.86% | 58.74% | 58.74% | 59.34% |

Values are macro averages over all 18 subjects and 28 pairs, rounded for
display. Full-precision values are in each arm's `all_pairs_per_subject.csv`. No
window, subject, pair, or fold was dropped.

### Comparison against the four-seed ShallowConvNet baseline

Comparisons were run with
[`compare_to_baseline.py`](../../personalized/compare_to_baseline.py) and
[`analyze_priority2.py`](../../personalized/analyze_priority2.py) against the
four-seed baseline mean (`mi_cmp_baseline` plus seeds `100042`, `200042`,
`300042`, all 2,016 cells matched). The unit of analysis is the subject (mean
over 28 pairs). Confidence intervals are 95% percentile bootstrap intervals
(10,000 resamples across the 18 subjects); `p_value` is the exact two-sided
paired sign-flip permutation test across subjects, uncorrected for four windows.

| Arm | Window | Baseline | Arm | Delta (pp) | 95% CI (pp) | Subjects better | `p_value` |
| --- | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| Arm A | 800 ms | 57.781 | 57.919 | +0.138 | [-0.217, +0.502] | 11/18 | 0.479 |
| Arm A | 1,500 ms | 58.812 | 58.720 | -0.092 | [-0.478, +0.322] | 6/18 | 0.672 |
| Arm A | 3,000 ms | 59.270 | 59.546 | +0.276 | [-0.008, +0.592] | 11/18 | 0.098 |
| Arm A | 4,000 ms | 58.860 | 58.735 | -0.125 | [-0.492, +0.232] | 8/18 | 0.516 |
| Arm B | 800 ms | 57.781 | 57.723 | -0.058 | [-0.595, +0.505] | 9/18 | 0.845 |
| Arm B | 1,500 ms | 58.812 | 58.569 | -0.243 | [-0.806, +0.275] | 9/18 | 0.413 |
| Arm B | 3,000 ms | 59.270 | 59.888 | +0.618 | [+0.091, +1.170] | 12/18 | 0.043 |
| Arm B | 4,000 ms | 58.860 | 59.343 | +0.482 | [-0.135, +1.076] | 14/18 | 0.150 |

### Sanity arm audit against the seed-42 baseline

| Window | Total cells | Exact zero cells | Nonzero cells | Mean delta (pp) | `max_abs_cell_diff` (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 800 ms | 504 | 465 (92.3%) | 39 | -0.002 | 3.75 |
| 1,500 ms | 504 | 461 (91.5%) | 43 | +0.030 | 3.75 |
| 3,000 ms | 504 | 451 (89.5%) | 53 | +0.050 | 6.25 |
| 4,000 ms | 504 | 452 (89.7%) | 52 | +0.025 | 3.75 |

Across all four windows, 1,829 of 2,016 cells (90.7%) match the seed-42 baseline
to 0.000%. The remaining 187 cells differ mostly by 1 to 3 test trials out of 80
(1.25–3.75 pp, max 6.25 pp), while the window means stay within 0.05 pp of the
baseline. Both runs used Perlmutter A100-SXM4-40GB GPUs and `pytorch/2.8.0`.
The small cell-level discrepancies are worth checking if strict bitwise parity
with `run_shallow_all.py` is needed; they look consistent with tie-breaking on
16-trial validation folds rather than a split or data mismatch.

## Figures and discussion

All figures are saved in `figures/` as 240 dpi PNG and vector PDF, generated
from the CSVs in this directory by
[`analyze_priority2.py`](../../personalized/analyze_priority2.py).

![Accuracy and ITR tradeoff across fixed windows and cascade](figures/fig1_accuracy_and_itr_tradeoff.png)

**Figure 1.** Left: macro test accuracy across the four fixed windows for the
four-seed baseline, Arm A, and Arm B, alongside the Arm B accumulating cascade
with early exit (star, mean decision time 1,465 ms) and full accumulation
(diamond, 4,000 ms). Right: Wolpaw information transfer rate (bits/min) computed
from imagery time alone.

The accumulating cascade gives the clearest gain in this batch of runs. With
early exit enabled, Arm B reaches 59.81% accuracy at a mean decision time of
1,465 ms, which is both higher than the fixed 4,000 ms baseline (58.86%) and
more than twice as fast. In ITR terms, that moves from 0.342 bits/min at fixed
4,000 ms to 1.146 bits/min (or from 0.228 to 0.484 bits/min when the 2 s video
cue is included in the trial duration; full table in
`tables/itr_and_cascade_summary.csv`). Waiting for full four-window accumulation
without early exit pushes Arm B to 62.02% (+3.16 pp over fixed 4,000 ms) at
0.631 bits/min. Note that the sanity/Arm A cascade already reaches 59.66% at
1,411 ms (61.41% full), so most of the ensemble jump comes from combining the
four windows, with 8-class initialization adding another ~0.6 pp on top of full
accumulation.

![Per-subject paired accuracy deltas for Arm B vs four-seed baseline](figures/fig2_per_subject_gains.png)

**Figure 2.** Per-subject paired deltas (Arm B minus four-seed baseline mean,
averaged over 28 pairs) sorted from lowest to highest at 3,000 ms (left) and
4,000 ms (right). Dashed lines mark the 18-subject mean delta.

At 3,000 ms, 12 of 18 subjects improve (+0.618 pp mean, 95% CI [+0.091, +1.170],
`p = 0.043`), and every individual baseline seed is beaten (+0.392 to +0.880 pp
across the four seeds). At 4,000 ms, 14 of 18 subjects improve (+0.482 pp mean,
95% CI [-0.135, +1.076], `p = 0.150`), though a few negative subjects pull the
interval across zero. At 800 ms and 1,500 ms, 8-class initialization shows no
benefit (-0.058 pp and -0.243 pp, 9/18 improved in both), which makes sense if
the shared 8-class convolutional features need longer imagery segments to
separate fine-grained movements reliably. Note also that the median between-seed
SD of the baseline is 0.64–0.73 pp at 3,000–4,000 ms, so the Arm B mean gain is
on the same order as single-subject seed variance.

![Within-joint vs between-joint accuracy and Arm B gain](figures/fig3_within_vs_between_joint.png)

**Figure 3.** Left: mean accuracy of the four-seed baseline (dashed) and Arm B
(solid) separated into within-joint pairs (5 pairs: `WFE/WAA`, `EPS/EFE`,
`SPS/SAA`, `SPS/SFE`, `SAA/SFE`) and between-joint pairs (23 pairs). Right:
paired Arm B gain over the baseline for each pair group.

Between-joint pairs are consistently ~1.2–2.2 pp easier than within-joint pairs
across all windows, matching the structure of the dataset. At 3,000 ms, Arm B's
gain shows up in both groups and is largest on the harder within-joint pairs
(+1.038 pp, 95% CI [+0.274, +1.799], 13/18 subjects improved, `p = 0.020`),
compared to +0.527 pp on between-joint pairs (`p = 0.105`). At 4,000 ms, the
within-joint gain disappears (-0.191 pp, `p = 0.702`) while between-joint pairs
stay positive (+0.629 pp, 13/18 improved, `p = 0.080`). Full breakdown is in
`tables/within_vs_between_joint.csv`.

![Winner's-curse diagnostic on 8-class validation vs held-out test accuracy](figures/fig4_winners_curse_diagnostic.png)

**Figure 4.** Per-subject 8-class accuracy of the selected configuration on the
256-trial inner cross-validation split (blue) versus the 64-trial held-out test
fold (orange), averaged over five folds. Dotted line marks 8-class chance
(12.5%).

This is the main negative finding of the search stage. With the 2-SE safeguard
and 4-fold inner CV active, the baseline configuration (`4-40` Hz, `fast`,
`bilateral`, 40 spatial filters, no EA) was retained in **90 of 90 units** (0/18
subjects left the baseline in ≥ 4 of 5 folds). Because of that fallback, Arm A
reduces to the sanity arm, and Arm B isolates the effect of 8-class backbone
initialization alone. Even after averaging inner validation over 256 trials,
mean 8-class validation accuracy is 24.24% against 20.16% on held-out test
trials — a +4.08 pp selection gap (positive for almost every subject). In Stage
1, mutual information and Fisher ratio agreed on the top-2 bands in 67.8% of
units. At 320 trials per subject, discrete per-subject grid search is limited by
selection noise, which leaves multi-subject learned adaptation (Stage 4) as the
cleaner path for per-subject gains.

![Section-by-section compute breakdown and A100 GPU utilization](figures/fig5_compute_and_gpu_profile.png)

**Figure 5.** Left: cumulative compute time across all 90 units per arm, broken
down by pipeline stage using passive wall-clock timing (`profile_run.py`).
Right: mean and peak A100-SXM4-40GB GPU utilization from 10-second `nvidia-smi`
polling, with estimated energy consumption per arm labeled inside the bars.

Stage 2 config search dominates the compute budget, taking 615.6 GPU-minutes
(62.6% of Arm A and 59.8% of Arm B), whereas training all 28 × 4 binary pair
models takes ~321 GPU-minutes per arm (~31–33%). Adding 8-class backbone
initialization in Arm B costs 45.1 GPU-minutes (4.4% of Arm B) — about 30 s per
unit — and is the part that actually moved test accuracy. GPU utilization stayed
high across all three runs (88.4%–89.6% mean, 97%–100% peak, ~1.5–3.1 GiB VRAM),
so small-model under-utilization was not a bottleneck on the A100 cards.

## Tables and stored files

Derived Priority 2 tables in `tables/`:

| File in `tables/` | Contents |
| --- | --- |
| `itr_and_cascade_summary.csv` | Accuracy, mean decision time, and Wolpaw ITR (imagery-only and with 2 s cue) for fixed windows and cascades |
| `subject_deltas_with_ci.csv` | Paired deltas, 95% bootstrap CIs, subject-improved counts, and sign-flip `p_value` vs. 4-seed baseline |
| `within_vs_between_joint.csv` | Within-joint (5 pairs) vs. between-joint (23 pairs) accuracy and Arm B gains across all four windows |
| `winners_curse_and_screen.csv` | Per-subject 8-class inner-val vs. test accuracy, selection gap, fallback counts, and MI/Fisher agreement |
| `sanity_cell_audit.csv` | Exact-zero vs. nonzero cell counts per window for the sanity arm vs. seed-42 baseline |

Each arm directory (`mi_cmp_fixed_noea/`, `mi_cmp_personalized/`,
`mi_cmp_personalized_ft8/`) contains `all_pairs_per_subject.csv` (2,016 rows),
`per_fold.csv` (10,080 rows), `pair_x_window_mean.csv`, `configs.csv`,
`cascade.csv`, `vs_baseline_cells.csv`, `vs_baseline_summary.csv`, `units/` (90
per-unit JSONs), plus `stability.csv` and `vs_baseline_seedmean.csv` for Arms A
and B. Verbatim logs and SLURM accounting sit in [`personalized/`](../../personalized/):
`step6_results.txt`, `compute_report.txt`, `report_gpu_usage.csv`,
`report_section_timings.csv`, and `SLRUM_accounting.out`.

## Data alignment and methodology

The `datasetpaper_4_40hz_MIonly` folder (18 subjects × 320 trials × 62 channels
× 1,000 samples at 250 Hz; 40 trials per class) was left untouched as the
reference. Pre-run checks found extra trials in `fixationcrossbaseline_0.5_3hz_MIonly`
and `fixationcrossbaseline_8_30hz_MIonly` for two subjects:
- Subject 1: 360 trials (extra 40-trial run at 0-based indices `160..199`)
- Subject 5: 321 trials (extra class-7 trial at index `200`)

Dropping those indices with [`trim_extra_trials.py`](../../personalized/trim_extra_trials.py)
gave an exact 320/320 label match with `4-40` Hz and trial-by-trial EEG waveform
correlations of `r = 0.64–0.70` (`min r = 0.44`) on S1 and `r = 0.65` (`min r =
0.53`) on S5, versus `r ≈ 0.00` when shifted by one trial. Untrimmed originals
were moved to `_untrimmed_originals/` inside each band folder.

Splits follow `run_shallow_all.py` (5-fold stratified outer CV with
`random_state = 42 + subject_id`, 25% stratified validation split; test trials
never seen during selection). Stage 1 screens `0.5-3`, `8-30`, and `4-40` Hz
down to 2 bands on the training fold. Stage 2 runs ASHA (`rungs=[8, 16, 32, 50]`,
`eta=2`) over 24 configs (`2 bands × 2 temporal scales × 2 channel sets × 3
spatial filter counts`) and scores finalists with 4-fold inner CV against the
baseline config, replacing the baseline only if a finalist beats it by > 2.0 SE.
Stage 3 freezes the selected config and fits 28 binary ShallowConvNet models at
four windows (50 epochs, Adam `lr=1e-3`, `weight_decay=1e-4`, Gaussian noise
0.15). Arm B initializes each pair model's `conv_time`, `conv_spat`, and `bn`
weights from an 8-class model trained on the same fold and window. Passive
section timing was collected via [`profile_run.py`](../../personalized/profile_run.py)
without altering `run_personalized.py` or RNG state.

## GPU configuration, runtime, and telemetry

| Setting | Observed value |
| --- | --- |
| System | NERSC Perlmutter |
| GPU per array task | 1 × NVIDIA A100-SXM4-40GB (`gpu&hbm40g`) |
| Parallelism per arm | 10 array tasks (`--array=0-9`, `NUM_SHARDS=10`, 9 units/GPU) |
| Account and queue | `m4431_g`; `--qos=shared` (`shared_gpu`) |
| CPU per task | 1 node, 1 task, 32 logical CPUs (16 physical cores) |
| Requested walltime limit | `03:00:00` per task |
| Environment module | `pytorch/2.8.0` (Python 3.12.11, PyTorch 2.8.0+cu129, CUDA 12.9) |
| Per-shard elapsed (`sacct`) | Sanity: `34m45s–36m42s` · Arm A: `1h31m18s–1h47m02s` · Arm B: `1h35m59s–1h51m21s` |
| Peak host RAM (`MaxRSS`) | Sanity: `3.40 GiB` · Arm A: `6.50 GiB` · Arm B: `6.63 GiB` |

### GPU telemetry (10-second `nvidia-smi` polling across all 10 shards)

| Arm | JobID | Total GPU-hrs | GPU util mean / max | VRAM mean / peak | Power mean / max | Mean temp | Est. energy |
| --- | --- | ---: | :---: | :---: | :---: | ---: | ---: |
| Sanity (`fixed, no-ea`) | `62318864` | 5.83 | 88.4% / 97% | 1,521 / 1,887 MiB | 253.9 / 292.1 W | 49.2 °C | 1.481 kWh |
| Arm A (`personalized`) | `62318873` | 16.47 | 89.6% / 100% | 1,637 / 3,101 MiB | 248.6 / 314.4 W | 48.9 °C | 4.095 kWh |
| Arm B (`init 8class`) | `62318875` | 17.24 | 89.3% / 100% | 1,633 / 3,101 MiB | 246.0 / 312.9 W | 51.1 °C | 4.242 kWh |
| Total | — | 39.54 | — | — | — | — | 9.818 kWh |

### Section-by-section timing breakdown (sum across 90 units per arm)

| Arm | Total compute | Mean / unit | Stage 1 (band) | Stage 2 (search) | Stage 3 (8-class) | Stage 3 (pairs) | Cascade | Other / eval |
| --- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Sanity (`fixed, no-ea`) | 5.76 hrs | 3.84 min | 0.0 min (0.0%) | 0.0 min (0.0%) | 0.0 min (0.0%) | 322.5 min (93.3%) | 9.0 min (2.6%) | 14.2 min (4.1%) |
| Arm A (`personalized`) | 16.40 hrs | 10.93 min | 24.8 min (2.5%) | 615.6 min (62.6%) | 0.0 min (0.0%) | 320.6 min (32.6%) | 9.0 min (0.9%) | 13.7 min (1.4%) |
| Arm B (`init 8class`) | 17.17 hrs | 11.45 min | 24.5 min (2.4%) | 615.6 min (59.8%) | 45.1 min (4.4%) | 320.7 min (31.1%) | 8.7 min (0.8%) | 15.5 min (1.5%) |

## Regeneration and scope

All derived tables and figures can be regenerated on a login node (NumPy,
pandas, Matplotlib only; no raw EEG or GPU needed):

```bash
python personalized/analyze_priority2.py
```

Raw EEG `.npz` arrays (7.2 GB), untrimmed backups, and SLURM `.out` stdout logs
are excluded from Git via [`.gitignore`](../../.gitignore).
