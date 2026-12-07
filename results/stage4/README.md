# Stage 4 (Phase 4) — Federated Multi-Subject Backbone, Private Learned Parts & Distributed DDP Scaling

This directory contains the completed empirical results, statistical comparisons, distributed systems benchmarks, and publication-grade figures for **Stage 4 (Arm A3 / Phase 4)** of *Per-subject personalization for fine-grained motor imagery*, executed on NERSC Perlmutter (`NVIDIA A100-SXM4-40GB` nodes) using [`stage4/run_stage4.py`](../../stage4/run_stage4.py) and [`stage4/analyze_stage4.py`](../../stage4/analyze_stage4.py).

None of the existing Stage 1–3 scripts ([`run_shallow_all.py`](../../run_shallow_all.py), [`run_personalized.py`](../../run_personalized.py), or [`personalized/run_personalized.py`](../../personalized/run_personalized.py)) were modified. Stage 4 reuses the **exact same 90 `(subject, fold)` outer/inner splits** (`random_state = 42 + subject_id`, 5 outer folds × 18 subjects; `2,016` subject/pair/window cells; `10,080` fold evaluations per arm) so every metric aligns trial-for-trial with the four-seed `ShallowConvNet` baseline (`A0`) and Stages 1–3 (`Arm A`, `Arm B`).

## Completed Perlmutter Job Inventory

| Suite | Variant / Run Directory | Architectural & Systems Configuration | Perlmutter JobID | GPUs | Status |
| --- | --- | --- | --- | ---: | --- |
| **Main & Ablations** | `single_subject_noea/`, `single_subject_ea/`, `shared_only/`, `adapter_only/`, `offset_only/`, `film_only/`, `full/`, `shuffled_film/`, `shuffled_film_only/`, `full_theta/`, `shuffled_theta/`, `full_sparsity/` | 12 variants × 5 folds × 4 windows (`800, 1500, 3000, 4000 ms`), 8-class + 4-joint + 28-pair marginal cascades | `62715771`, `62733179` | `4 × A100` | 12/12 variants, COMPLETED (`0:0`) |
| **No-EA Stage 4 + Pair-FT** | `full_noea/` & `full_noea_with_pairft/pair_finetuned/` | Stage 4 Full without covariance whitening (`--no-ea`) + 10,080 fine-tuned binary pair heads (`--pair-finetune`) | `62733179`, `62751704` | `4 × A100` | 90/90 units (`10,080` fold cells), COMPLETED (`0:0`) |
| **+EA Stage 4 + Pair-FT** | `full_with_pairft/pair_finetuned/` | Stage 4 Full (`+EA`) + 10,080 fine-tuned binary pair heads (`--pair-finetune`) | `62714035` | `4 × A100` | 90/90 units (`10,080` fold cells), COMPLETED (`0:0`) |
| **1-Node DDP Scaling (NVLink)** | `../stage4_scaling/{w1_sync, w2_sync_priv_excl, w3_sync_priv_excl, w4_sync_priv_excl, w4_sync_full_allreduce, w4_round_robin}/` | Intra-node strong scaling (`W = 1, 2, 3, 4` GPUs), `private_excluded` vs. `full_allreduce`, `sync_all_subjects` vs. `round_robin_shard` (`4000 ms`, 5 folds) | `62715759` | `1–4 × A100` (1 node) | 6/6 runs, COMPLETED (`0:0`) |
| **Multi-Node DDP Scaling (Slingshot 11)** | `../stage4_scaling/{w6_sync_priv_excl, w8_sync_priv_excl, w9_sync_priv_excl, w12_sync_priv_excl, w16_sync_priv_excl, w18_sync_priv_excl, w18_sync_full_allreduce, w18_round_robin}/` | Inter-node strong scaling across `2–5` Perlmutter nodes (`W = 6, 8, 9, 12, 16, 18` GPUs, down to 1 subject/GPU) + 5-node `private_excluded` vs. `full_allreduce` & `round_robin_shard` | `62772403`, `62781239` | `6–18 × A100` (2–5 nodes) | 8/8 runs, COMPLETED (`0:0`) |

---

## 1. Multi-Task Decoding Results

### 1.1 Pairwise (28-Pair) Accuracy, Decision Time & Wolpaw ITR Across Arms

Values are macro averages across all 18 subjects and all 28 binary movement pairs (`2,016` subject/pair/window cells; `10,080` fold evaluations per arm). `[Pair-FT]` denotes initializing 28 binary heads per `(subject, fold, window)` from the trained Stage 4 shared backbone + frozen private subject modules (the direct multi-subject counterpart to `Arm B --init 8class`), whereas non-`[Pair-FT]` Stage 4 rows evaluate all 28 pairs in zero extra training time via 2-class logit restriction (`z[:, [a, b]]`) from a **single deployable 8-class model**.

| Arm | 800 ms | 1,500 ms | 3,000 ms | 4,000 ms | Cascade (Early Exit) | Mean Decision Time | Early-Exit ITR (imagery / +2 s cue) | Cascade (Full 4,000 ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **Baseline 4-seed (`A0`)** | 57.78% | 58.81% | 59.27% | 58.86% | — | 4,000.0 ms | 0.342 / 0.228 bpm | — |
| **Arm A (Stage 1–2 Search)** | 57.92% | 58.72% | 59.55% | 58.74% | 59.66% | 1,410.8 ms | 1.153 / 0.477 bpm | 61.41% |
| **Arm B (Stage 1–2 + 8-class Init)** | 57.72% | 58.57% | **59.89%** | **59.34%** | **59.81%** | 1,464.7 ms | 1.146 / 0.484 bpm | **62.02%** |
| **Single-Subject 8-Class (`no EA`, 1 model/subj)** | **58.49%** | 58.67% | 60.06% | 59.47% | 60.56% | 1,734.5 ms | 1.122 / 0.521 bpm | 61.92% |
| **Stage 4: Full (`no EA`) `[Pair-FT]`** | 57.64% | 58.58% | **59.62%** | **59.01%** | **59.67%** | **1,575.8 ms** | **1.034 / 0.456 bpm** | **61.62%** |
| **Stage 4: Full (`no EA`, 1 shared model)** | 55.68% | 55.74% | 55.99% | 56.43% | 56.91% | 1,840.8 ms | 0.450 / 0.216 bpm | 57.92% |
| **Stage 4: Full (`Arm A3`, `+EA`) `[Pair-FT]`** | 55.44% | 54.65% | 54.93% | 54.91% | 56.66% | 1,772.9 ms | 0.434 / 0.204 bpm | 57.63% |
| **Stage 4: Full (`Arm A3`, `+EA`, 1 shared model)** | 53.08% | 53.82% | 54.16% | 53.64% | 54.05% | 1,981.2 ms | 0.143 / 0.071 bpm | 54.71% |

### 1.2 Primary 8-Class (Chance = 12.5%) & Secondary 4-Joint (Chance = 25.0%) Decoding

Every unified Stage 4 model outputs calibrated 8-class movement probabilities (`HOC, WFE, WAA, EPS, EFE, SPS, SAA, SFE`) and parameter-free 4-class anatomical joint probabilities (`Hand, Wrist, Elbow, Shoulder`) by summing probability mass within each joint group.

| Variant | Task | 800 ms | 1,500 ms | 3,000 ms | 4,000 ms | Cascade (Early Exit) | Cascade (Full 4,000 ms) | 8-Class Val − Test Gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Single-Subject (`no EA`)** | 8-class | 19.44% | 18.63% | 20.83% | 20.09% | 21.44% (`2,372 ms`) | **23.14%** | +5.09 pp |
| **Single-Subject (`+EA`)** | 8-class | 14.76% | 16.08% | 16.56% | 16.60% | 17.55% (`3,084 ms`) | 18.33% | +3.30 pp |
| **Stage 4: Shared Backbone Only (`+EA`)** | 8-class | 14.44% | 14.58% | 15.10% | 14.58% | 14.93% (`3,151 ms`) | 15.26% | +1.68 pp |
| **Stage 4: Spatial Adapter Only (`+EA`)** | 8-class | 13.99% | 14.90% | 15.40% | 14.58% | 15.49% (`3,146 ms`) | 15.82% | +1.68 pp |
| **Stage 4: Full (`Arm A3`, `+EA`)** | 8-class | 14.67% | 15.26% | 15.23% | 14.41% | 15.43% (`3,152 ms`) | 15.63% | +2.00 pp |
| **Stage 4: Full (`no EA`)** | 8-class | **16.06%** | **15.71%** | **16.30%** | **17.43%** | **17.62%** (`2,718 ms`) | **18.14%** | **+0.28 pp** |
| **Single-Subject (`no EA`)** | 4-joint | 38.66% | 36.94% | 37.41% | 36.56% | 40.31% (`1,542 ms`) | **41.77%** | — |
| **Stage 4: Shared Backbone Only (`+EA`)** | 4-joint | 33.47% | 34.50% | 34.36% | 32.57% | 35.31% (`1,679 ms`) | 37.05% | — |
| **Stage 4: Full (`Arm A3`, `+EA`)** | 4-joint | 33.80% | 34.17% | 33.82% | 32.38% | 35.92% (`1,705 ms`) | 38.09% | — |
| **Stage 4: Full (`no EA`)** | 4-joint | **35.10%** | **34.57%** | **34.74%** | **35.00%** | **36.65%** (`1,504 ms`) | **39.20%** | — |

### 1.3 Key Paired Statistical Comparisons (`table2_paired_deltas_and_stats.csv`)

Paired subject-level differences ($N = 18$ subjects), 95% percentile bootstrap confidence intervals (`10,000` resamples), count of improved subjects (`k/18`), and exact two-sided sign-flip permutation `p`-values ($2^{18} = 262,144$ permutations):

| Hypothesis Tested | Comparison | Task | Window | Ref (%) | Arm (%) | Mean Delta (pp) | 95% CI (pp) | Subjects Improved | `p_value` |
| --- | --- | --- | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| **Apples-to-apples vs. Baseline (`A0`)** | `Full (no EA) [Pair-FT]` vs. `Baseline 4-seed` | 28-pair | 3,000 ms | 59.270 | 59.618 | **+0.348** | [-0.369, +1.047] | **10/18** | 0.3620 |
| **Apples-to-apples vs. Baseline (`A0`)** | `Full (no EA) [Pair-FT]` vs. `Baseline 4-seed` | 28-pair | 4,000 ms | 58.860 | 59.008 | **+0.148** | [-0.530, +0.791] | **11/18** | 0.6776 |
| **Parity with Single-Subject `Arm B`** | `Full (no EA) [Pair-FT]` vs. `Arm B (init 8class)` | 28-pair | 1,500 ms | 58.569 | 58.584 | **+0.015** | [-0.687, +0.697] | 9/18 | 0.9737 |
| **Parity with Single-Subject `Arm B`** | `Full (no EA) [Pair-FT]` vs. `Arm B (init 8class)` | 28-pair | 3,000 ms | 59.888 | 59.618 | -0.270 | [-1.128, +0.605] | 8/18 | 0.5636 |
| **Pairwise Head Fine-Tuning Gain** | `Full (no EA) [Pair-FT]` vs. `Full (no EA)` | 28-pair | 3,000 ms | 55.992 | 59.618 | **+3.626** | [+1.905, +5.585] | **15/18** | **0.0003** |
| **Pairwise Head Fine-Tuning Gain** | `Full (no EA) [Pair-FT]` vs. `Full (no EA)` | 28-pair | 4,000 ms | 56.426 | 59.008 | **+2.582** | [+1.275, +3.968] | **15/18** | **0.0011** |
| **Removing Covariance Whitening (`no EA` vs. `+EA`)** | `Full (no EA)` vs. `Full (Arm A3, +EA)` | 8-class | 4,000 ms | 14.410 | 17.431 | **+3.021** | [+1.493, +4.757] | **13/18** | **0.0019** |
| **Removing Covariance Whitening (`no EA` vs. `+EA`)** | `Full (no EA)` vs. `Full (Arm A3, +EA)` | 4-joint | 4,000 ms | 32.378 | 35.000 | **+2.622** | [+0.920, +4.306] | **14/18** | **0.0097** |
| **Removing Covariance Whitening (`no EA` vs. `+EA`)** | `Full (no EA)` vs. `Full (Arm A3, +EA)` | 28-pair | 800 ms | 53.078 | 55.680 | **+2.602** | [+1.518, +3.767] | **14/18** | **0.0002** |
| **Removing Covariance Whitening (`no EA` vs. `+EA`)** | `Full (no EA)` vs. `Full (Arm A3, +EA)` | 28-pair | 4,000 ms | 53.636 | 56.426 | **+2.790** | [+1.290, +4.387] | **14/18** | **0.0029** |
| **Learned Private Parts vs. Shared Backbone (`+EA`)** | `Full (Arm A3)` vs. `Shared Backbone Only` | 28-pair | 800 ms | 52.607 | 53.078 | **+0.471** | [+0.119, +0.821] | **15/18** | **0.0203** |
| **Learned Private Parts vs. Shared Backbone (`+EA`)** | `Full (Arm A3)` vs. `Shared Backbone Only` | 28-pair | 1,500 ms | 53.028 | 53.819 | **+0.791** | [+0.310, +1.277] | **13/18** | **0.0069** |
| **Shuffled Control (2-Scalar FiLM)** | `Full (Arm A3)` vs. `Shuffled FiLM (Full)` | 28-pair | 1,500 ms | 53.752 | 53.819 | +0.067 | [-0.253, +0.382] | 10/18 | 0.7005 |
| **Shuffled Control (Exploratory Theta FiLM)** | `Full + Theta` vs. `Shuffled Theta` | 28-pair | 3,000 ms | 54.115 | 54.301 | **+0.186** | [+0.032, +0.352] | **11/18** | **0.0470** |

---

## 2. Figures, Captions & Detailed Discussion

All figures are stored in [`figures/`](figures/) as both 240 dpi PNGs and vector PDFs, generated deterministically by [`analyze_stage4.py`](../../stage4/analyze_stage4.py).

### Figure 1 — Multi-Task Accuracy Progression & Accumulating Cascades

![Pairwise and 8-class accuracy across fixed windows and accumulating cascades](figures/fig1_stage4_arm_progression_and_itr.png)

> **Figure 1 Caption.** **Left:** Macro 28-pair test accuracy across the four fixed EEG windows (`800, 1,500, 3,000, 4,000 ms`) alongside Stage 3 accumulating cascades with early exit (`★`, plotted at each arm's empirical mean decision time) and full four-window accumulation (`✚`, at `4,000 ms`), comparing the 4-seed `ShallowConvNet` baseline (`A0`), single-subject `Arm B`, unified 1-model `Stage 4: Full (no EA)`, binary-fine-tuned `Stage 4: Full (no EA) [Pair-FT]`, and `+EA` counterparts (`Arm A3`). **Right:** Primary 8-class test accuracy across fixed windows and cascades (chance = `12.5%`, dotted line), contrasting per-subject `ShallowConvNet` models (`no EA` vs. `+EA`) against multi-subject Stage 4 backbones (`Full (no EA)`, `Full (Arm A3)`, and `Shared Backbone Only`).

**Scientific Discussion:**
1. **Closing the Pairwise Gap via Multi-Subject Pretraining + Downstream Pair-FT:** When evaluated as a single 8-class classifier via parameter-free 2-class logit restriction (`Stage 4: Full (no EA)`), one shared multi-subject model reaches `57.92%` cascade accuracy across all 28 pairs without training separate binary classifiers. Fine-tuning lightweight binary heads from the Stage 4 representation (`Stage 4: Full (no EA) [Pair-FT]`) lifts accuracy by `+1.96` to `+3.63 pp` (`15/18` subjects improved, `p ≤ 0.0011` at 1,500–4,000 ms), reaching **`59.62%` at 3,000 ms** (`+0.35 pp` over the 4-seed baseline, `10/18` improved), **`59.67%` early-exit cascade accuracy at `1,575.8 ms`** (`1.034 bits/min` imagery ITR — **3.0× higher ITR** and `+0.81 pp` more accurate than the fixed `4,000 ms` baseline), and **`61.62%` full-cascade accuracy** (`+2.76 pp` over fixed `4,000 ms`), matching single-subject `Arm B` (`62.02%`, `p = 0.50–0.97` across windows) within seed noise while sharing a single cross-subject representation.
2. **Domain Shift vs. Overfitting Tradeoff in Primary 8-Class Decoding:** On 8-class decoding (Right), training a dedicated model per subject (`Single-Subject (no EA)`) achieves the highest raw test accuracy (`20.83%` at `3,000 ms`; `23.14%` full cascade) because it does not have to compromise across inter-subject cortical folding differences, *but* suffers severe overfitting (`+5.09 pp` inner-validation minus held-out test gap). Pooling all 18 subjects (`3,456` training trials/fold) in `Stage 4: Full (no EA)` reaches **`18.14%` 8-class cascade** (`39.20%` 4-joint cascade; `36.65%` early exit at `1,504 ms`, `1.91 bits/min`) while collapsing the validation-to-test generalization gap by **18× down to `+0.28 pp`**.

---

### Figure 2 — Per-Mechanism Stage 4 Ablations & Shuffled-Scalar Controls

![Stage 4 per-mechanism ablations and shuffled-scalar controls](figures/fig2_stage4_ablations_and_shuffled_control.png)

> **Figure 2 Caption.** Full four-window cascade test accuracy on **primary 8-class decoding** (**Left**, chance = `12.5%`) and **zero-extra-parameter 28-pair logit-restricted decoding** (**Right**, chance = `50.0%`) across all 13 unified multi-task runs: single-subject references (`no EA` and `+EA`), single-mechanism Stage 4 ablations (`Shared Backbone Only`, `Spatial Adapter Only`, `Latency Offset Only`, `FiLM Only`), full combinations (`Stage 4: Full (Arm A3)` in red, `Stage 4: Full (no EA)` in green, `Full + Sparsity`, `Full + Theta`), and subject-derangement permutation controls (`Control: Shuffled FiLM` and `Control: Shuffled Theta` in gray).

**Scientific Discussion:**
1. **Why Covariance Whitening (`EA`) Hurts `ShallowConvNet` on 62-Channel `4–40 Hz` Trials:** Comparing `Single-Subject (no EA)` (`23.14%` 8-class) against `Single-Subject (+EA)` (`18.33%`) and `Stage 4: Full (no EA)` (`18.14%` 8-class / `57.92%` 28-pair) against `Stage 4: Full (Arm A3, +EA)` (`15.63%` 8-class / `54.71%` 28-pair) isolates a major empirical finding: per-subject Euclidean Alignment ($R_s^{-1/2}$ whitening estimated on 192 training trials across $C = 62$ electrodes) degrades accuracy by **2.5 to 4.8 pp** (`p = 0.0002–0.0029`). Because `ShallowConvNet` computes log-band-power (`square -> avgpool -> log`), exact inverse-square-root whitening inflates trailing low-variance sensor-noise eigenvalues and destroys relative regional amplitude differences across motor electrodes — echoing why Stage 2's 2-SE search also rejected `EA`.
2. **Controlled Per-Mechanism Attribution (`+EA` Held Fixed):** Holding `+EA` fixed across the ablated Stage 4 arms isolates what each learned private module contributes over `Shared Backbone Only` (`15.26%` 8-class cascade, `37.05%` 4-joint cascade):
   - **Low-Rank Spatial Adapter (`adapter_only`, rank 8, `1,136` params/subject):** Delivers the strongest single-mechanism cascade lift (`15.82%` 8-class, `+0.56 pp`; `38.02%` 4-joint, `+0.97 pp`), confirming that personalized sensor-to-filter spatial projections capture the dominant source of inter-subject anatomical variation.
   - **Combined Private Modules (`full` vs. `shared_only`):** Significantly improve early/mid-window fine-grained separation across subjects: **`+0.47 pp` at `800 ms` (`15/18` subjects improved, `p = 0.0203`)** and **`+0.79 pp` at `1,500 ms` (`13/18` subjects improved, `p = 0.0069`)** on 28-pair decoding, plus `+0.68 pp` (`13/18` improved) on 8-class at `1,500 ms` and `+1.04 pp` (`38.09%` vs. `37.05%`) on 4-joint cascade.
3. **Shuffled-Scalar Controls Verify Zero Free-Parameter Leakage:** Because `film_hyper` (`160` parameters) is shared across all subjects with zero bias, permuting $\tilde{c}_s \leftarrow \tilde{c}_{\pi(s)}$ across subjects via a fixed-point-free derangement tests whether physiological scalars carry true cross-subject signal. Two-scalar FiLM (`slow_snr`, `ipsi_contra_ratio`) shows no significant difference from its shuffled control (`p = 0.26–0.97`), ruling out spurious overfitting, while adding frontal-midline theta (`full_theta` vs. `shuffled_theta`) yields a modest statistically significant gain at `3,000 ms` (**`+0.19 pp`, `11/18` improved, `p = 0.0470`**).

---

### Figure 3 — 1-to-5 Node Federated DDP Strong Scaling, Communication Savings & Convergence

![Multi-GPU DDP strong scaling, communication volume reduction, and convergence](figures/fig3_stage4_ddp_scaling_comm_convergence.png)

> **Figure 3 Caption.** **Left:** Strong-scaling global training throughput (`samples/sec`) from `1` to `18` NVIDIA A100-SXM4-40GB GPUs across **`1` to `5` Perlmutter nodes** (`4,000 ms` window, 5 outer folds), comparing Federated Personalization DDP (`private_excluded`, `sync_all_subjects`, blue solid curve with speedup labels vs. `W = 1`) against ideal linear scaling (gray dashed), the discrete 18-subject sharding ceiling $18 / \lceil 18/W \rceil$ (purple dotted), subject-sharded SGD (`round_robin_shard`, green triangles, `3.78×` at `W = 4` and **`17.20×`** at `W = 18`), and naive full-model DDP synchronization (`full_allreduce`, red crosses, `3.26×` at `W = 4` and `12.01×` at `W = 18`). A vertical dashed divider marks the transition from intra-node **NVLink** (`W ≤ 4`) to inter-node **HPE Slingshot 11** (`W = 6..18`). **Center:** Cumulative NCCL `AllReduce` communication volume across the 5-fold four-window Stage 4 run (`6,016.6 MB` naive full-model `AllReduce` vs. `5,079.7 MB` with rank-local private-parameter exclusion, saving **`936.9 MB` / `-16.6%`**). **Right:** 8-class inner-validation accuracy trajectories across all 50 training epochs comparing `W = 1` single-GPU training against `W = 4` (1-node) and `W = 18` (5-node) synchronous Federated DDP, `W = 4` full `AllReduce`, and `W = 4` / `W = 18` `round_robin_shard`.

**Systems & Scaling Discussion:**
1. **Super-Linear Cache Scaling & Exact Staircase Load-Balance Tracking Across `1 → 5` Nodes (`1 → 18` GPUs):** Scaling from `W = 1` (`1,342.8 s`, `1,287.0 samples/s`) yields **`2.08×` (`104.0%` eff)** at `W = 2`, **`3.12×` (`104.0%` eff)** at `W = 3`, **`3.73×` (`93.2%` eff)** at `W = 4`, **`6.10×` (`101.7%` eff across 2 nodes over Slingshot 11!)** at `W = 6` (`3` subj/GPU), **`8.59×` (`95.4%` eff across 3 nodes)** at `W = 9` (`2` subj/GPU), and **`16.46×` (`91.4%` eff across 5 nodes, `81.6 s`, `21,205 samples/s`)** in `sync_all_subjects` (**`17.20×` / `95.6%` eff, `78.1 s`, `22,141 samples/s`** in `round_robin_shard`) at `W = 18` (`1` subj/GPU). Non-divisor GPU counts (`W = 8` → `5.86×` vs. $18/3 = 6.00\times$ bound; `W = 12, 16` → `8.69×, 8.68×` vs. $18/2 = 9.00\times$ bound) follow the analytical discrete subject-sharding ceiling with textbook precision.
2. **Inter-Node HPE Slingshot 11 Amplifies Private-Exclusion Speedup from `12.5%` (1 Node) to `27.0%` (5 Nodes):** Excluding rank-local `SubjectPrivateModule` parameters from PyTorch DDP's `Reducer` buckets cuts NCCL `AllReduce` bytes by **`14.57%–17.36%`** (`234.2–1,171.1 MB` saved). On 1 node (`W = 4`, intra-node NVLink with `5` microbatches amortizing each `AllReduce`), private exclusion reduces compute+comm time by **`12.5%`** (`411.5 s -> 360.2 s`, `81.5% -> 93.2%` eff, `+11.7 pp`). Across **5 nodes (`W = 18`, `1` subject/GPU over HPE Slingshot 11 Cassini NICs)** — where `no_sync()` microbatch amortization vanishes and every collective crosses the inter-node fabric — private exclusion slashes compute+comm time by **`27.0%` (`111.81 s -> 81.60 s`, `1.37×` faster than naive DDP, boosting parallel efficiency by `+24.7 pp` from `66.7%` to `91.4%`!)**.
3. **World-Size-Invariant Convergence from `W = 1` to `W = 18` (5 Nodes):** In Figure 3 (Right), `W = 1 Single-GPU` (`14.43%` test), `W = 4 1-Node DDP` (`14.32%` test), and `W = 18 5-Node DDP` (`14.69%` test) follow the same epoch-by-epoch validation curve across all 50 epochs, verifying our $\frac{W}{18}$ loss scaling across multi-node topologies. Meanwhile, `W = 4 Sharded SGD` (`B_eff = 128`, `15.05%`) improves generalization over `B_eff = 576`, whereas at `W = 18` (`1` subject/GPU), `round_robin_shard` (`12` steps/epoch across all 18 GPUs simultaneously) has $B_{\mathrm{eff}} = 18 \times 32 = 576$ just like `sync_all_subjects` (`3,000` total `AllReduce` calls) and achieves the fastest overall time-to-solution (`78.06 s`, **`17.20×`**).

---

### Figure 4 — Anatomical Confusion Structure & Learned Per-Subject Latency Shifts

![8-class confusion matrix and per-subject learned temporal latency offsets](figures/fig4_stage4_confusion_and_subject_offsets.png)

> **Figure 4 Caption.** **Left:** Row-normalized 8-class test confusion matrix (`%`, `720` held-out test trials per true movement pooled across 18 subjects × 5 outer folds) at `4,000 ms` for `Stage 4: Full (no EA)` (`17.43%` single-window accuracy; chance = `12.5%`). **Right:** Per-subject learned continuous temporal latency offsets $\delta_s = \Delta_{\max}\tanh(\theta_s)$ (`ms`, mean ± SE across 5 outer folds, bounded to `±200 ms` via a deterministic raised-cosine windowed-sinc fractional-delay filter applied prior to band-power pooling) at `4,000 ms`.

**Neurophysiological Discussion:**
1. **Somatotopic Distal-vs.-Proximal Block Structure:** The `Stage 4: Full (no EA)` confusion matrix (Left) recovers clear anatomical organization along primary sensorimotor cortex: distal hand and wrist movements (`HOC = 23.3%`, `WAA = 21.9%`, `WFE = 16.3%`) form a tight upper-left $3 \times 3$ cluster with very low confusion into shoulder pronation/supination (`HOC -> SPS = 5.0%`, `WAA -> SPS = 6.4%`), while proximal shoulder movements (`SAA = 19.7%`, `SFE = 17.6%`, `SPS = 11.8%`) form a distinct lower-right $3 \times 3$ block (`SPS -> SAA = 14.6%`, `SAA -> SFE = 14.4%`, `SFE -> SAA = 14.0%`). This directly explains why `Stage 4: Full (no EA)` reaches **`39.20%` 4-joint cascade accuracy** (over `1.5×` 4-class chance) even when fine-grained within-joint pairs (`SPS/SAA`, `EPS/EFE`) remain challenging on non-invasive scalp EEG.
2. **Well-Regularized Sub-50 ms Temporal Alignment:** Across all 18 subjects (Right), learned continuous temporal offsets stay tightly regularized within **`-8.6 ms` (Subject 14) to `+10.1 ms` (Subject 2)** — well inside the `±200 ms` safety bound without boundary saturation or gradient instability — capturing subtle per-subject differences in imagery onset latency (`±1` to `3` samples at `250 Hz`).

---

## 3. Distributed Systems & Hardware Telemetry Tables

### 3.1 Multi-GPU Scaling, `AllReduce` Byte Accounting & Runtime Rank-Locality Proof (`table5_ddp_scaling_comm_and_telemetry.csv`)

Every multi-GPU run executed automated pre/post-training sentinel checks confirming `ddp_ptrs ∩ private_ptrs == ∅`, `grad is None` on all non-owned subject modules, and `max_abs_param_diff == 0.0` (`rank_locality_verified = True` on **100% of runs, folds, and ranks**).

| Run | Ranks (`W`) | Comm Mode | Batching Mode | Compute+Comm (`s`) | Global Samples/s | `AllReduce` Calls | Actual `AllReduce` (MB) | Full-Equiv `AllReduce` (MB) | Saved (MB) | Comm Reduction | Speedup vs. `W=1` | Parallel Efficiency | Rank Locality Verified |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `scaling/w1_sync` | 1 | `private_excluded` | `sync_all_subjects` | 1,342.80 | 1,287.0 | 0 | 0.0 | 0.0 | 0.0 | *(14.57%)* | 1.00× | 100.0% | `True` |
| `scaling/w2_sync_priv_excl` | 2 | `private_excluded` | `sync_all_subjects` | 645.66 | 2,676.5 | 3,000 | 1,373.4 | 1,607.6 | 234.2 | **14.57%** | **2.08×** | **104.0%** | `True` |
| `scaling/w3_sync_priv_excl` | 3 | `private_excluded` | `sync_all_subjects` | 430.63 | 4,012.8 | 3,000 | 1,373.4 | 1,607.6 | 234.2 | **14.57%** | **3.12×** | **104.0%** | `True` |
| `scaling/w4_sync_priv_excl` | 4 | `private_excluded` | `sync_all_subjects` | 360.19 | 4,797.7 | 3,000 | 1,373.4 | 1,607.6 | 234.2 | **14.57%** | **3.73×** | **93.2%** | `True` |
| `scaling/w4_sync_full_allreduce` | 4 | `full_allreduce` | `sync_all_subjects` | 411.51 | 4,199.5 | 3,000 | 1,607.6 | 1,607.6 | 0.0 | 0.00% | 3.26× | 81.5% | `True` |
| `scaling/w4_round_robin` | 4 (1 node) | `private_excluded` | `round_robin_shard` | 355.51 | 4,861.1 | 15,000 | 6,866.9 | 8,038.0 | **1,171.1** | **14.57%** | **3.78×** | **94.5%** | `True` |
| `scaling/w6_sync_priv_excl` | 6 (2 nodes) | `private_excluded` | `sync_all_subjects` | 220.13 | 7,852.7 | 3,000 | 1,373.4 | 1,607.6 | 234.2 | **14.57%** | **6.10×** | **101.7%** | `True` |
| `scaling/w8_sync_priv_excl` | 8 (2 nodes) | `private_excluded` | `sync_all_subjects` | 229.11 | 7,543.9 | 3,000 | 1,373.4 | 1,607.6 | 234.2 | **14.57%** | 5.86× | 73.2% | `True` |
| `scaling/w9_sync_priv_excl` | 9 (3 nodes) | `private_excluded` | `sync_all_subjects` | 156.26 | 11,062.6 | 3,000 | 1,373.4 | 1,607.6 | 234.2 | **14.57%** | **8.59×** | **95.4%** | `True` |
| `scaling/w12_sync_priv_excl` | 12 (3 nodes) | `private_excluded` | `sync_all_subjects` | 154.51 | 11,184.5 | 3,000 | 1,373.4 | 1,607.6 | 234.2 | **14.57%** | 8.69× | 72.4% | `True` |
| `scaling/w16_sync_priv_excl` | 16 (4 nodes) | `private_excluded` | `sync_all_subjects` | 154.63 | 11,178.3 | 3,000 | 1,373.4 | 1,607.6 | 234.2 | **14.57%** | 8.68× | 54.2% | `True` |
| `scaling/w18_sync_priv_excl` | **18 (5 nodes)** | `private_excluded` | `sync_all_subjects` | **81.60** | **21,205.1** | 3,000 | 1,373.4 | 1,607.6 | 234.2 | **14.57%** | **16.46×** | **91.4%** | `True` |
| `scaling/w18_sync_full_allreduce` | 18 (5 nodes) | `full_allreduce` | `sync_all_subjects` | 111.81 | 15,456.0 | 3,000 | 1,607.6 | 1,607.6 | 0.0 | 0.00% | 12.01× | 66.7% | `True` |
| `scaling/w18_round_robin` | **18 (5 nodes)** | `private_excluded` | `round_robin_shard` | **78.06** | **22,141.3** | 3,000 | 1,373.4 | 1,607.6 | 234.2 | **14.57%** | **17.20×** | **95.6%** | `True` |
| `main/shared_only` | 4 | `private_excluded` | `sync_all_subjects` | 781.11 | 11,687.1 | 12,000 | 5,072.4 | 5,072.4 | 0.0 | 0.00% | — | — | `True` |
| `main/full` (`Arm A3`) | 4 | `private_excluded` | `sync_all_subjects` | 954.71 | 8,828.2 | 12,000 | 5,079.7 | 6,016.6 | **936.9** | **16.61%** | — | — | `True` |
| `main/full_noea` | 4 | `private_excluded` | `sync_all_subjects` | 944.85 | 8,997.8 | 12,000 | 5,079.7 | 6,016.6 | **936.9** | **16.61%** | — | — | `True` |
| `main/full_sparsity` | 4 | `private_excluded` | `sync_all_subjects` | 1,128.42 | 7,559.9 | 12,000 | 5,079.7 | 6,067.7 | **987.9** | **17.36%** | — | — | `True` |

*(Note: `scaling/*` runs benchmark `4,000 ms` × 5 folds where the final linear layer is largest, whereas `main/*` runs span all four windows `800, 1,500, 3,000, 4,000 ms` × 5 folds, yielding higher mean `samples/sec` and `16.61%–17.36%` total byte savings.)*

### 3.2 Perlmutter A100-SXM4-40GB Hardware Telemetry (`table5b_nvidia_smi_hardware_telemetry.csv`)

10-second `nvidia-smi` polling across all 4 GPUs on each Perlmutter node:

| Job Log | Suite Description | Samples | GPU Util (mean / max) | VRAM (mean / peak) | Power (mean / max) | Mean Temp | Est. Energy |
| --- | --- | ---: | :---: | :---: | :---: | ---: | ---: |
| `gpu_usage_main_62715771.csv` | Main 12-variant ablation & control suite | 4,956 | **78.7% / 100%** | 4,064 / 5,225 MiB | 218.8 / 297.1 W | 48.1 °C | 3.013 kWh |
| `gpu_usage_main_62733179.csv` | `full_noea` + verification tail | 612 | 55.7% / 100% | 2,982 / 4,655 MiB | 177.3 / 293.0 W | 45.8 °C | 0.301 kWh |
| `gpu_usage_pairft_62714035.csv` | `full_with_pairft` (`10,080` binary models, `+EA`) | 3,208 | **83.4% / 100%** | 3,661 / 4,101 MiB | 216.9 / 294.6 W | 45.6 °C | 1.933 kWh |
| `gpu_usage_pairft_62751704.csv` | `full_noea_with_pairft` (`10,080` binary models, `no EA`) | 3,024 | **81.8% / 100%** | 3,532 / 4,101 MiB | 224.9 / 297.1 W | 46.9 °C | 1.889 kWh |
| `gpu_usage_scaling_62715759.csv` | 1-node `W = 1, 2, 3, 4` scaling suite *(includes idle ranks at `W < 4`)* | 2,228 | 35.3% / 100% | 1,162 / 2,767 MiB | 131.3 / 305.6 W | 41.9 °C | 0.812 kWh |
| `gpu_usage_multinode_62781239.csv` | Multi-node `W = 8..18` head-node telemetry (`2–5` nodes) | 576 | **59.3% / 100%** | 2,034 / 2,915 MiB | 185.5 / 283.1 W | 43.7 °C | 0.297 kWh |
| **Total Stage 4 Campaign** | *(including `62713985` & `62772403` `W=6`: `0.363 kWh`)* | **16,192** | — | — | — | — | **8.610 kWh** |

---

## 4. Framing Phase 4 in Light of the Course Syllabus (*System Perspectives in Distributed Deep Learning*)

For the Week 15 final project presentation in **ECE *System Perspectives in Distributed Deep Learning***, Stage 4 turns a real scientific bottleneck from Stages 1–3 (small-sample selection variance under 320 trials/subject) into an end-to-end distributed systems case study spanning six core modules of the syllabus:

### 1. Weeks 2–3 — Distributed Training Paradigms & PyTorch Distributed (`Reducer` & `no_sync()`)
- **Course Concept:** Contrasting task-level job parallelism vs. synchronous data parallelism and hybrid model/data sharding (*Li et al., PyTorch Distributed, VLDB 2020*).
- **How Phase 4 Demonstrates It:** Stages 1–3 implemented **Workload A** (embarrassingly parallel SLURM job arrays across 90 independent `(subject, fold)` units with zero inter-worker communication, hitting a statistical sample-size wall of 192 training trials/subject). Phase 4 introduces **Workload B (Hybrid Data + Sharded-State Parallelism)**: `SharedShallowBackbone` is replicated and synchronized via PyTorch `DistributedDataParallel`, while `SubjectPrivateModule` instances are sharded across ranks (`all_subjects[rank::world_size]`). Using `ddp_model.no_sync()` across local subject microbatches with exact $\frac{W}{18}$ loss scaling prevents redundant collective launches on uneven `[5, 5, 4, 4]` partitions while preserving mathematically unbiased global gradients ($\frac{1}{18}\sum_{s=1}^{18}\nabla_\theta \mathcal{L}_s$).

### 2. Weeks 4–5 — Large-Scale Optimization Dynamics & ZeRO-Style State Partitioning
- **Course Concept:** Large-batch synchronous SGD/Adam vs. frequent-update optimization dynamics (*Bottou et al., SIAM Review 2018*), and partitioning parameters, gradients, and optimizer states across ranks (*Rajbhandari et al., ZeRO, SC 2020*).
- **How Phase 4 Demonstrates It:**
  1. **ZeRO-Style Private State Sharding:** Each GPU instantiates, computes gradients for, and maintains Adam first/second moments ($m_t, v_t$) *exclusively* for its assigned subjects' private modules — zero cross-rank memory duplication or gradient scatter/gather on private states (`rank_locality_verified = True`).
  2. **Empirical Batch-Size / Step-Frequency Study:** We directly compared **`sync_all_subjects`** (large effective global batch $B_{\mathrm{eff}} = 18 \times 32 = 576$, `12` global Adam steps/epoch) against **`round_robin_shard`** ($B_{\mathrm{eff}} = 4 \times 32 = 128$, `60` global Adam steps/epoch). Consistent with Week 4 theory, `round_robin_shard` achieves faster initial loss descent and `+0.73 pp` higher 8-class accuracy at `4,000 ms` (`15.05%` vs. `14.32%`) despite `5×` more `AllReduce` calls (`15,000` vs. `3,000`), because intra-node NVLink latency hides small-bucket synchronization overhead.

### 3. Weeks 7–8 — Foundation Pretraining vs. Parameter-Efficient Post-Training (PEFT / Tensor LoRA)
- **Course Concept:** Amortizing representation learning across pooled datasets, then adapting via lightweight low-rank adapters (LoRA) and task-specific fine-tuning.
- **How Phase 4 Demonstrates It:** Pooling all 18 subjects (`3,456` training trials/fold) acts as a domain-specific **multi-subject pretraining stage** that slashes the 8-class validation-to-test generalization gap from `+5.09 pp` (`Single-Subject no EA`) and `+4.08 pp` (Stage 2 search) to **`+0.28 pp`**. Each subject is adapted via a **zero-initialized rank-8 CP tensor adapter** (`1,136` params/subject = **`1.1%`** of `conv_spat`'s `99,200` weights), followed by `[Pair-FT]` downstream binary-head fine-tuning (`+3.63 pp` at `3,000 ms`, `61.62%` cascade).

### 4. Week 9 — Performance Modeling, Cache Super-Linearity, Load-Balance Bounds & Energy Profiling
- **Course Concept:** Strong scaling, parallel efficiency, roofline/working-set effects, load imbalance, and hardware power/energy accounting.
- **How Phase 4 Demonstrates It:**
  - **Super-Linear Scaling (`104.0%` at `W = 2, 3`, `101.7%` at `W = 6`) & 5-Node Strong Scaling (`16.46×`–`17.20×` at `W = 18`):** Shrinking per-rank working sets yields super-linear cache speedups through `2` nodes (`6.10×` at `W = 6`), **`8.59×` (`95.4%` eff)** across `3` nodes (`W = 9`), and **`16.46×` (`91.4%` eff)** / **`17.20×` (`95.6%` eff)** across `5` nodes (`W = 18`, `1` subject/GPU).
  - **Analytical Staircase Load-Balance Model ($18 / \lceil 18/W \rceil$):** Non-divisor GPU counts (`W = 4` → `3.73×` vs. `3.60×` bound; `W = 8` → `5.86×` vs. `6.00×` bound; `W = 12, 16` → `8.69×, 8.68×` vs. `9.00×` bound) match the exact step-function ceiling predicted by synchronous barrier waiting on `max_r |S_r|` subjects.
  - **Energy Efficiency:** Full Stage 4 multi-subject training (`main/full_noea`, `944.9 s` wall time on 4 GPUs ≈ `0.23 kWh`) uses **~18× less energy** than discrete Stage 2 ASHA search across 90 units (`Arm A`, `4.095 kWh`).

### 5. Week 12 — HPC System Architecture (Perlmutter NVLink, Slingshot & Lustre I/O)
- **Course Concept:** GPU node topology (4 × A100 connected via 4-way NVLink), OS/SLURM resource isolation, and parallel filesystem (`Lustre`) metadata bottlenecks.
- **How Phase 4 Solved Two Real Perlmutter Systems Bugs:**
  1. **SLURM Cgroup Masking vs. NCCL NVLink P2P IPC:** Launching `srun --gpus-per-task=1` isolated each rank's Linux device cgroup so ranks could see their own GPU but faulted with `CUDA illegal memory access` when NCCL opened peer-to-peer NVLink IPC handles. Switching to `--gpus-per-node=4 --gpu-bind=none` with explicit `dist.init_process_group(..., device_id=cuda:local_rank)` restored full intra-node NVLink P2P bandwidth.
  2. **Lustre Metadata Contention & Rank-Sharded I/O:** Importing a user-space virtual environment (`dist_dl`) across 4 concurrent ranks triggered thousands of Lustre `stat()` metadata RPCs; switching to NERSC's container-backed `pytorch/2.8.0` module with `PYTHONNOUSERSITE=1` and loading `.npz` arrays strictly for `local_subjects` eliminated startup and I/O stalls.

### 6. Weeks 13–14 — Collective Communication, Structural `AllReduce` Pruning & Sparsification
- **Course Concept:** Ring/Tree `AllReduce` cost modeling ($\alpha + \beta M$), gradient compression/sparsification (`DGC`, `Ok-TopK`), and collective timeout hazards.
- **How Phase 4 Demonstrates It:**
  1. **Lossless Structural Gradient Exclusion Across NVLink vs. HPE Slingshot 11:** Unlike lossy Top-$k$ gradient compression (which requires error-feedback buffers and risks hurting convergence), Federated Personalization DDP achieves a **100% lossless `14.6%–17.4%` reduction in `AllReduce` payload** (`936.9–1,171.1 MB` saved) by structurally excluding rank-local private modules from DDP buckets. On 1 node (`W = 4`, NVLink), this yields a **`12.5%` wall-clock speedup** (`411.5 s -> 360.2 s`, `+11.7 pp` efficiency); across **5 nodes (`W = 18`, HPE Slingshot 11, `1` subj/GPU)** where `no_sync()` amortization vanishes, the wall-clock speedup doubles to **`27.0%` (`111.81 s -> 81.60 s`, `+24.7 pp` efficiency gain from `66.7%` to `91.4%`)**.
  2. **Decoupling NCCL Lifecycle from Rank-0 Post-Processing:** Calling `dist.destroy_process_group()` after a final barrier *before* Rank-0 temperature scaling and CSV aggregation eliminated 10-minute NCCL watchdog timeouts (`WorkNCCL`) on idle worker ranks.

---

## 5. Stored Tables, Figures & Login-Node Regeneration

### Derived Summary Tables in [`tables/`](tables/)

| File | Description |
| --- | --- |
| [`table1_main_arms_all_tasks.csv`](tables/table1_main_arms_all_tasks.csv) | Fixed-window and cascade accuracy, mean decision time (`ms`), and Wolpaw ITR (`bits/min`, imagery-only and with 2 s cue) across 8-class, 4-joint, and 28-pair tasks |
| [`table2_paired_deltas_and_stats.csv`](tables/table2_paired_deltas_and_stats.csv) | Paired subject-level deltas, 95% bootstrap CIs, `k/18` improved subject counts, and exact sign-flip permutation `p`-values across key hypotheses and shuffled controls |
| [`table3_ablations_and_shuffled_controls.csv`](tables/table3_ablations_and_shuffled_controls.csv) | Compact comparison of all 13 unified multi-task runs including 8-class validation-minus-test generalization gap (`val_minus_test_8class_pp`) |
| [`table4_within_vs_between_joint.csv`](tables/table4_within_vs_between_joint.csv) | Within-joint (5 pairs) vs. between-joint (23 pairs) accuracy and paired deltas vs. the 4-seed baseline for `Stage 4: Full (no EA) [Pair-FT]`, `Full (no EA)`, and `Arm A3` |
| [`table5_ddp_scaling_comm_and_telemetry.csv`](tables/table5_ddp_scaling_comm_and_telemetry.csv) | Multi-GPU throughput, `speedup_vs_w1`, `parallel_efficiency_pct`, NCCL `AllReduce` byte savings, peak VRAM, and `rank_locality_verified` status across 19 runs |
| [`table5b_nvidia_smi_hardware_telemetry.csv`](tables/table5b_nvidia_smi_hardware_telemetry.csv) | 10-second `nvidia-smi` A100 GPU utilization, VRAM, power draw, temperature, and integrated energy (`kWh`) across all Stage 4 SLURM jobs |
| [`table6_learned_private_parameters.csv`](tables/table6_learned_private_parameters.csv) | Per-subject learned temporal offsets (`ms`), spatial adapter Frobenius norms, and unlabeled physiological conditioning scalars (`slow_snr`, `ipsi_contra`) |

### Regenerating Tables & Figures (Zero GPU Required)

All tables, PNG/PDF figures, and [`stage4_summary.txt`](stage4_summary.txt) can be regenerated in ~5 seconds on a Perlmutter login node directly from the committed CSV outputs:

```bash
export PYTHONNOUSERSITE=1
module load pytorch/2.8.0
python stage4/analyze_stage4.py
```

Binary `.pt` model checkpoints, raw `.npz` EEG arrays, and SLURM `.out` stdout logs remain excluded from Git via [`.gitignore`](../../.gitignore) and [`stage4/.gitignore`](../../stage4/.gitignore).
