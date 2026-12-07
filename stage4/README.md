# Stage 4 — Shared Backbone with Per-Subject Learned Parts & Federated DDP

This folder contains the self-contained implementation, SLURM job scripts, verification suite, and post-processing pipeline for **Stage 4 (Arm A3)** of *Per-subject personalization for fine-grained motor imagery*.

None of the existing root scripts (`run_shallow_all.py`, `run_personalized.py`, or `personalized/`) are modified. Stage 4 reuses the **exact same 90 `(subject, fold)` outer/inner splits**, data folders, model hyperparameters, and baseline comparison schemas so every result aligns trial-for-trial with the 4-seed `ShallowConvNet` baseline, `Arm A`, and `Arm B`.

---

## 1. What Stage 4 Does (Scientific & Architectural Role)

Stages 1–2 personalize by **discrete search** over frequency band, temporal scale, channel set, and spatial filter count; at 320 trials per subject, selection noise ($\text{SE} \approx \pm 3\text{ pp}$) caused the 2-SE safeguard to retain the baseline configuration in 90/90 units. Stage 3 adapts **per trial** via the accumulating window cascade (`800, 1500, 3000, 4000 ms`).

**Stage 4 personalizes by *learning* rather than gridding**, training one shared `ShallowConvNet` backbone jointly across all 18 subjects (`18 × 192 = 3,456` unique training trials per fold) while keeping lightweight subject-specific modules private to each subject:

### Shared Across All 18 Subjects (All-Reduced in DDP)
- **`conv_time`**, **`conv_spat`**, **`bn`**, and **`classifier`**: Identical layer structure to `ShallowConvNet` (`40` temporal/spatial filters, `kernel=25`, `pool=75`, `stride=15`, `dropout=0.5`), holding the architecture family fixed so gains isolate personalization.
- **`film_hyper` (`160` parameters when enabled)**: A zero-initialized, bias-free linear conditioning generator mapping each subject's z-scored unlabeled physiological vector $\tilde{c}_s \in \mathbb{R}^d$ to bounded BatchNorm feature modulations $(\gamma_s, \beta_s) \in (-0.5, +0.5)^{2F}$:
  $$y = (1 + \gamma_s) \odot \mathrm{BN}(x) + \beta_s.$$
  Keeping this small hypernetwork shared across subjects (with zero bias) guarantees that in the **shuffled-scalar control** ($\tilde{c}_s \leftarrow \tilde{c}_{\pi(s)}$), FiLM cannot degenerate into unconstrained per-subject free parameters.

### Private Per Subject (Held Rank-Local, Never All-Reduced)
1. **Low-Rank Spatial Adapter (`LowRankSpatialAdapter`)**:
   A rank-$r$ ($r \in \{1,\dots,16\}$, default $r=8$) CP-factored additive weight tensor on `conv_spat`:
   $$\Delta W_s[o, i, c, 0] = \sum_{k=1}^{r} U_s[o, k]\, V_s[k, i]\, P_s[k, c], \qquad W_{\mathrm{eff}}^{(s)} = W_{\mathrm{spat}} + \Delta W_s.$$
   $U_s$ is initialized to zero so $\Delta W_s = 0$ at step 0 (`1,136` params/subject at $r=8$, vs. `99,200` params in `conv_spat`).
2. **Bounded Latency Offset (`BoundedLatencyOffset`)**:
   A continuous per-subject temporal shift $\delta_s = \Delta_{\max}\tanh(\theta_s)$ bounded strictly to $\pm 200\text{ ms}$ ($\pm 50$ samples at 250 Hz), applied **before amplitude pooling** (`square -> avgpool`) via a raised-cosine windowed-sinc fractional-delay convolution:
   - Exact identity filter at $\theta_s = 0$ ($\mathrm{sinc}(0)=1$, $\mathrm{sinc}(m)=0$ for $m \neq 0$).
   - Smooth, non-zero exact discrete-time derivative at $\theta_s = 0$.
   - 100% deterministic on CUDA and CPU under `torch.use_deterministic_algorithms(True)` (avoids non-deterministic `grid_sample` backward kernels).
3. **Unlabeled Physiological FiLM Scalars (`compute_subject_raw_film_scalars`)**:
   Computed strictly from each subject's **training-fold trials (`tr8`) with zero class labels**, then z-scored across the 18 subjects inside each fold:
   - `slow_snr`: Log ratio of early-imagery (`0–1500 ms`) `0.5–3 Hz` RMS amplitude over sensorimotor channels (`FC/C/CP`) vs. non-motor reference channels (`FP/O/CB`).
   - `ipsi_contra_ratio`: Ratio of ipsilateral (right-hemisphere) to contralateral (left-hemisphere) `0.5–3 Hz` sensorimotor RMS amplitude.
   - `fm_theta` *(optional exploratory arm `full_theta`)*: Log relative frontal-midline theta power (`4–8 Hz` / `4–40 Hz` Welch PSD on `FZ` and `FCZ`).
4. **Channel Sparsity (`SubjectChannelSparsity`, optional `full_sparsity`)**:
   Per-subject non-negative channel gates $g_s = \mathrm{ReLU}(w_s)$ initialized to `1.0` with an L1 penalty (`--sparsity-l1 1e-3`) for soft channel selection without discrete search.

---

## 2. How Federated Personalization DDP Works (Systems Design)

Stage 4 implements **Workload B (Federated Personalization DDP)** from the proposal and slides:

1. **Subject Sharding Across Ranks (`all_subjects[rank::world_size]`)**:
   - Supports any GPU count $W \le 18$, including both exact divisors ($W \in \{1, 2, 3, 6, 9, 18\}$) and **uneven sharding on Perlmutter's 4-GPU A100 nodes** ($W=4 \implies [5, 5, 4, 4]$ subjects per GPU) without deadlocks.
   - Every forward pass processes a single-subject batch (`batch_size=32`), so each batch uses that subject's exact private adapter, latency offset, and FiLM conditioning.
2. **Private Parameter Exclusion (`--comm-mode private_excluded`) vs. Full All-Reduce (`--comm-mode full_allreduce`)**:
   - In `private_excluded` mode (default), only `SharedShallowBackbone` is wrapped in PyTorch `DistributedDataParallel`. All `SubjectPrivateModule` instances live outside DDP, so their gradients stay strictly on their owning GPU and are **never packed into NCCL buckets or all-reduced** (~`14.6%–16.6%` per-step gradient byte reduction at `rank=8`, and ~`25.4%–28.5%` at `rank=16`).
   - In `full_allreduce` mode (for the systems benchmark), both shared and private parameters are wrapped in DDP and all-reduced every step, enabling direct measurement of communication overhead.
3. **Unbiased Multi-GPU Gradient Aggregation (`--batching-mode`)**:
   - `sync_all_subjects` *(default)*: Uses `ddp_model.no_sync()` across local subject microbatches and scales each subject's loss by $W / 18$, syncing once per batch index (`12` global steps/epoch). After DDP's $1/W$ average across ranks, the shared gradient is **mathematically identical** ($\frac{1}{18}\sum_{s=1}^{18}\nabla_\theta \mathcal{L}_s$) across $W = 1, 2, 3, 4, 6, 9, 18$.
   - `round_robin_shard`: Steps and all-reduces on every local subject-batch (`216/W` steps/epoch), testing whether frequent subject-sharded updates alter convergence relative to `W=1` and `sync_all_subjects`.
4. **Runtime Rank-Locality Proof**:
   - Before training, every rank snapshots non-owned sentinel modules; after 50 epochs, `run_stage4.py` asserts `ddp_ptrs ∩ private_ptrs == ∅`, `grad is None` on all non-owned parameters, and `max_abs_param_diff == 0.0`, logging `rank_locality_verified_all_ranks` in `ddp_telemetry.csv`.

---

## 3. Folder Contents

| File | Purpose |
| --- | --- |
| `data_stage4.py` | Leak-free splits (`subject_splits`), band verification, Euclidean Alignment on `tr8`, Stage 2 config loader, unlabeled FiLM scalar extraction, and derangement permutations |
| `model_stage4.py` | `SharedShallowBackbone`, `LowRankSpatialAdapter`, `BoundedLatencyOffset`, `SubjectChannelSparsity`, and exact DDP byte/parameter accounting |
| `run_stage4.py` | Main multi-GPU DDP (`srun` / `torchrun`) and single-GPU training & multi-task evaluation runner (8-class, 4-class joint-level, 28 pairwise + Stage 3 cascades) |
| `verify_stage4.py` | Fast self-contained verification test (zero-init identity, deterministic Step-1 gradients, leak-free FiLM scalars, and 4-rank uneven DDP isolation & `W=1` vs `W=4` equivalence) |
| `analyze_stage4.py` | Login-node statistical aggregator & figure generator (bootstrap 95% CIs, exact sign-flip permutation tests, Wolpaw ITR, ablations, shuffled controls, and DDP scaling plots) |
| `slurm/submit_stage4_main.sh` | SLURM job (`1 node × 4 A100 GPUs`) running all baselines, Stage 4 ablations, headline Arm A3 (`full`), `full_noea`, and shuffled-scalar controls |
| `slurm/submit_stage4_scaling.sh` | SLURM job (`1 node × 4 A100 GPUs`) running the intra-node `1 -> 2 -> 3 -> 4` GPU NVLink scaling curve, `private_excluded` vs. `full_allreduce`, and `sync_all_subjects` vs. `round_robin_shard` |
| `slurm/submit_stage4_multinode_scaling.sh` | SLURM job (`5 nodes × 4 A100 GPUs`) extending strong scaling across **HPE Slingshot 11** (`W = 6, 8, 9, 12, 16, 18` GPUs, down to 1 subject/GPU) + inter-node `private_excluded` vs. `full_allreduce` |
| `slurm/submit_stage4_pair_finetune.sh` | SLURM job fine-tuning 28 binary pair heads per `(subject, fold, window)` (`10,080` fold models) from Stage 4 checkpoints (`--no-ea` default; direct counterpart to Arm B `--init 8class`) |

> **Full empirical tables, SLURM job provenance (`62714035`, `62715759`, `62715771`, `62733179`, `62751704`, `62772403`, `62781239`), and hardware telemetry are documented in [`../results/stage4/README.md`](../results/stage4/README.md).**

---

## 4. Completed Stage 4 Plots, Captions & Key Findings

All Perlmutter GPU experiments (13 multi-task variants, 6 multi-GPU scaling/communication/convergence runs, and both `+EA` and `no EA` `10,080`-model `[Pair-FT]` suites) are **100% complete**. Figures below are generated by `analyze_stage4.py` into [`../results/stage4/figures/`](../results/stage4/figures/) (`240 dpi` PNG + vector PDF).

### Figure 1 — Multi-Task Accuracy Progression & Accumulating Cascades

![Pairwise and 8-class accuracy across fixed windows and accumulating cascades](../results/stage4/figures/fig1_stage4_arm_progression_and_itr.png)

> **Figure 1 Caption.** **Left:** Macro 28-pair test accuracy across the four fixed EEG windows (`800, 1,500, 3,000, 4,000 ms`) alongside Stage 3 accumulating cascades with early exit (`★`, plotted at each arm's empirical mean decision time) and full four-window accumulation (`✚`, at `4,000 ms`), comparing the 4-seed `ShallowConvNet` baseline (`A0`), single-subject `Arm B`, unified 1-model `Stage 4: Full (no EA)`, binary-fine-tuned `Stage 4: Full (no EA) [Pair-FT]`, and `+EA` counterparts (`Arm A3`). **Right:** Primary 8-class test accuracy across fixed windows and cascades (chance = `12.5%`, dotted line), contrasting per-subject `ShallowConvNet` models (`no EA` vs. `+EA`) against multi-subject Stage 4 backbones (`Full (no EA)`, `Full (Arm A3)`, and `Shared Backbone Only`).

- **Description & Takeaways:** Evaluating a single shared `Stage 4: Full (no EA)` 8-class model via zero-extra-parameter 2-class logit restriction reaches `57.92%` 28-pair cascade accuracy (`18.14%` 8-class cascade; `39.20%` 4-joint cascade) while shrinking the 8-class validation-to-test generalization gap from `+5.09 pp` (`Single-Subject no EA`) and `+4.08 pp` (Stage 2 search) down to **`+0.28 pp`**. Adding downstream pairwise head fine-tuning (`Stage 4: Full (no EA) [Pair-FT]`) lifts 28-pair accuracy by `+1.96` to `+3.63 pp` (`15/18` subjects improved, `p ≤ 0.0011` at 1,500–4,000 ms), achieving **`59.62%` at `3,000 ms`** (`+0.35 pp` over 4-seed baseline, `10/18` improved), **`59.67%` early-exit cascade at `1,575.8 ms`** (`1.034 bits/min` imagery ITR — **3.0× higher ITR** and `+0.81 pp` more accurate than fixed `4,000 ms` baseline), and **`61.62%` full `4,000 ms` cascade** (`+2.76 pp` over fixed `4,000 ms` baseline, matching single-subject `Arm B`'s `62.02%` within seed variance).

---

### Figure 2 — Per-Mechanism Stage 4 Ablations & Shuffled-Scalar Controls

![Stage 4 per-mechanism ablations and shuffled-scalar controls](../results/stage4/figures/fig2_stage4_ablations_and_shuffled_control.png)

> **Figure 2 Caption.** Full four-window cascade test accuracy on **primary 8-class decoding** (**Left**, chance = `12.5%`) and **zero-extra-parameter 28-pair logit-restricted decoding** (**Right**, chance = `50.0%`) across all 13 unified multi-task runs: single-subject references (`no EA` and `+EA`), single-mechanism Stage 4 ablations (`Shared Backbone Only`, `Spatial Adapter Only`, `Latency Offset Only`, `FiLM Only`), full combinations (`Stage 4: Full (Arm A3)` in red, `Stage 4: Full (no EA)` in green, `Full + Sparsity`, `Full + Theta`), and subject-derangement permutation controls (`Control: Shuffled FiLM` and `Control: Shuffled Theta` in gray).

- **Description & Takeaways:**
  1. **Covariance Whitening (`EA`) Interaction:** Removing `tr8` Euclidean Alignment (`Stage 4: Full (no EA)` vs. `Stage 4: Full (Arm A3, +EA)`) improves 8-class accuracy at `4,000 ms` by **`+3.02 pp`** (`17.43%` vs. `14.41%`, `13/18` improved, `p = 0.0019`) and 28-pair accuracy by **`+2.79 pp`** (`56.43%` vs. `53.64%`, `14/18` improved, `p = 0.0029`), because whitening a $62 \times 62$ sample covariance on 192 `4–40 Hz` trials amplifies trailing low-eigenvalue sensor noise prior to `ShallowConvNet`'s log-band-power operator (`square -> avgpool -> log`).
  2. **Controlled `+EA` Mechanism Attribution:** Holding `+EA` fixed, `Spatial Adapter Only` (`15.82%` 8-class, `38.02%` 4-joint) contributes the largest single-mechanism cascade lift over `Shared Backbone Only` (`15.26%` 8-class, `37.05%` 4-joint), and `Stage 4: Full` significantly beats `Shared Backbone Only` on early/mid windows (`+0.47 pp`, `15/18` improved, `p = 0.0203` at `800 ms`; `+0.79 pp`, `13/18` improved, `p = 0.0069` at `1,500 ms`).
  3. **Shuffled-Scalar Controls:** Permuting 2-scalar FiLM vectors across subjects yields `p = 0.26–0.97` (confirming zero unconstrained free-parameter leakage), whereas adding frontal-midline theta (`Full + Theta` vs. `Shuffled Theta`) yields a modest `+0.19 pp` gain at `3,000 ms` (`11/18` improved, `p = 0.0470`).

---

### Figure 3 — 1-to-5 Node Federated DDP Strong Scaling, Communication Savings & Convergence

![Multi-GPU DDP strong scaling, communication volume reduction, and convergence](../results/stage4/figures/fig3_stage4_ddp_scaling_comm_convergence.png)

> **Figure 3 Caption.** **Left:** Strong-scaling global training throughput (`samples/sec`) from `1` to `18` NVIDIA A100-SXM4-40GB GPUs across **`1` to `5` Perlmutter nodes** (`4,000 ms` window, 5 outer folds), comparing Federated Personalization DDP (`private_excluded`, `sync_all_subjects`, blue solid curve with speedup labels vs. `W = 1`) against ideal linear scaling (gray dashed), the discrete 18-subject sharding ceiling $18 / \lceil 18/W \rceil$ (purple dotted), subject-sharded SGD (`round_robin_shard`, green triangles, `3.78×` at `W = 4` and **`17.20×`** at `W = 18`), and naive full-model DDP synchronization (`full_allreduce`, red crosses, `3.26×` at `W = 4` and `12.01×` at `W = 18`). **Center:** Cumulative NCCL `AllReduce` communication volume across the 5-fold four-window Stage 4 run (`6,016.6 MB` naive full-model `AllReduce` vs. `5,079.7 MB` with rank-local private-parameter exclusion, saving **`936.9 MB` / `-16.6%`**). **Right:** 8-class inner-validation accuracy trajectories across all 50 training epochs comparing `W = 1` single-GPU training against `W = 4` (1-node) and `W = 18` (5-node) synchronous Federated DDP, `W = 4` full `AllReduce`, and `W = 4` / `W = 18` `round_robin_shard`.

- **Description & Takeaways:** Strong scaling across `1 -> 2 -> 3 -> 4 -> 6 -> 8 -> 9 -> 12 -> 16 -> 18` A100 GPUs (`1 -> 5` Perlmutter nodes) cuts compute+communication time from `1,342.8 s` (`W = 1`) down to `360.2 s` (`3.73×`, 1 node), `220.1 s` (**`6.10×`, `101.7%` efficiency** across 2 nodes), `156.3 s` (**`8.59×`, `95.4%` efficiency** across 3 nodes), and **`81.6 s` (`16.46×`, `91.4%` efficiency across 5 nodes)** in `sync_all_subjects` (**`78.1 s`, `17.20×`, `95.6%` efficiency** in `round_robin_shard`), while non-divisors (`W = 8, 12, 16`) track the exact $18 / \lceil 18/W \rceil$ load-balance staircase. Excluding rank-local private modules speeds up 1-node (`W = 4`, NVLink) training by **`12.5%`** (`411.5 s -> 360.2 s`, `+11.7 pp` efficiency) and **5-node (`W = 18`, HPE Slingshot 11) training by `27.0%` (`111.8 s -> 81.6 s`, `+24.7 pp` efficiency gain over `full_allreduce`!)**, with `rank_locality_verified = True` on 100% of runs.

---

### Figure 4 — Anatomical Confusion Structure & Learned Per-Subject Latency Shifts

![8-class confusion matrix and per-subject learned temporal latency offsets](../results/stage4/figures/fig4_stage4_confusion_and_subject_offsets.png)

> **Figure 4 Caption.** **Left:** Row-normalized 8-class test confusion matrix (`%`, `720` held-out test trials per true movement pooled across 18 subjects × 5 outer folds) at `4,000 ms` for `Stage 4: Full (no EA)` (`17.43%` single-window accuracy; chance = `12.5%`). **Right:** Per-subject learned continuous temporal latency offsets $\delta_s = \Delta_{\max}\tanh(\theta_s)$ (`ms`, mean ± SE across 5 outer folds, bounded to `±200 ms` via a deterministic raised-cosine windowed-sinc fractional-delay filter applied prior to band-power pooling) at `4,000 ms`.

- **Description & Takeaways:** The 8-class confusion matrix recovers somatotopic distal-vs.-proximal block structure on sensorimotor cortex — separating distal hand/wrist classes (`HOC = 23.3%`, `WAA = 21.9%`, `WFE = 16.2%`) from proximal shoulder classes (`SAA = 19.7%`, `SFE = 17.6%`, `SPS = 11.8%`), explaining why 4-joint cascade accuracy reaches `39.20%`. Learned per-subject temporal shifts remain well regularized within **`-8.6 ms` to `+10.1 ms`** (`±1` to `3` samples at `250 Hz`), avoiding `±200 ms` boundary collapse.

---

## 5. Course Syllabus Relevance (*System Perspectives in Distributed Deep Learning*)

When presenting Phase 4 in Week 15, frame each design choice directly around the course syllabus modules (full write-up in [`../results/stage4/README.md#4-framing-phase-4-in-light-of-the-course-syllabus-system-perspectives-in-distributed-deep-learning`](../results/stage4/README.md)):

| Syllabus Module | Course Topic | Phase 4 Implementation & Empirical Result |
| --- | --- | --- |
| **Weeks 2–3** | Distributed Paradigms & PyTorch DDP (`Reducer`, `no_sync`) | Transitioned from embarrassingly parallel SLURM arrays (**Workload A**, Stages 1–3) to **Hybrid Data + Sharded-State DDP (Workload B)** using `no_sync()` microbatch accumulation with exact $\frac{W}{18}$ loss scaling across uneven `[5, 5, 4, 4]` subject shards. |
| **Weeks 4–5** | Large-Batch Optimization & ZeRO State Partitioning | Partitioned per-subject parameters, gradients, and Adam moments ($m_t, v_t$) strictly rank-locally (`rank_locality_verified = True`); compared synchronous large-batch updates (`sync_all_subjects`, $B_{\mathrm{eff}}=576$, `14.32%`) vs. frequent sharded SGD (`round_robin_shard`, $B_{\mathrm{eff}}=128$, `15.05%`). |
| **Weeks 7–8** | Foundation Pretraining & PEFT / Low-Rank Adapters | Pooled `3,456`-trial multi-subject pretraining slashed the 8-class val–test gap from `+5.09 pp` to **`+0.28 pp`**; adapted subjects via rank-8 CP tensor adapters (`1,136` params/subj = `1.1%` of `conv_spat`) + `[Pair-FT]` (`61.62%` cascade). |
| **Week 9** | Scaling Efficiency, Load-Balance Roofline & Energy | Measured **`104.0%`–`101.7%` cache super-linearity** through 2 nodes (`W = 2, 3, 6`), tracked the exact $18 / \lceil 18/W \rceil$ load-balance staircase at `W = 4, 8, 12, 16`, and reached **`16.46×` (`91.4%` eff)** / **`17.20×` (`95.6%` eff)** across **5 nodes (`W = 18`, 1 subj/GPU)**. |
| **Week 12** | HPC Topology (Perlmutter NVLink, Slingshot 11, Lustre) | Resolved SLURM `--gpus-per-task=1` NVLink P2P cgroup masking, pinned multi-step `--nodelist` topology across HPE Slingshot 11, and eliminated Lustre metadata contention via Rank-0 `.npz` verification broadcast + container `pytorch/2.8.0`. |
| **Weeks 13–14** | Collective Communication & Sparsification | Lossless `-14.6%` to `-17.4%` `AllReduce` byte exclusion sped up 1-node (`W = 4`, NVLink) training by **`12.5%`** (`+11.7 pp` eff) and **5-node (`W = 18`, Slingshot 11) training by `27.0%` (`111.8 s -> 81.6 s`, `+24.7 pp` eff over `full_allreduce`!)**. |

---

## 6. How to Run on NERSC Perlmutter GPUs

### Step 0: Run the Pre-Flight Verification & Smoke Test
On a Perlmutter login node (takes ~1–2 minutes, zero GPU allocation used):

```bash
cd /pscratch/sd/s/s_ahmed/Personalized_fine_grained_MI
export PYTHONNOUSERSITE=1
module load pytorch/2.8.0

# 1. Verify math, autograd determinism, and 4-rank DDP isolation
python stage4/verify_stage4.py

# 2. Optional 2-epoch smoke test on real 18-subject EEG data (fold 0, 800 & 4000 ms)
MI_SMOKE=1 python stage4/run_stage4.py --variant full --folds 0 --windows 800,4000
rm -rf results/stage4/full_SMOKE
```

### Step 1: Submit the Main Stage 4 Study, Ablations & Controls
Submits a single 4-GPU A100 node (`--account=m4431_g`, `--qos=regular`, `--constraint="gpu&hbm40g"`). Runs all 12 variants (`single_subject_noea`, `single_subject_ea`, `shared_only`, `adapter_only`, `offset_only`, `film_only`, `full`, `shuffled_film`, `shuffled_film_only`, `full_theta`, `shuffled_theta`, `full_sparsity`) across all 5 outer folds and all 4 windows (`800, 1500, 3000, 4000 ms`), then automatically invokes `analyze_stage4.py`:

```bash
sbatch /pscratch/sd/s/s_ahmed/Personalized_fine_grained_MI/stage4/slurm/submit_stage4_main.sh
```

Monitor progress:
```bash
squeue -u $USER
tail -f /pscratch/sd/s/s_ahmed/Personalized_fine_grained_MI/stage4/logs/stage4_main_*.out
```
*(Safe to resubmit if preempted or timed out: completed `fold_*.pt` checkpoints are skipped automatically.)*

### Step 2: Submit the Distributed Systems Scaling & Communication Benchmark
Measures `1, 2, 3, 4` GPU throughput scaling, `private_excluded` vs. `full_allreduce` communication volume, and `sync_all_subjects` vs. `round_robin_shard` convergence on 1 full 4-GPU A100 node:

```bash
sbatch /pscratch/sd/s/s_ahmed/Personalized_fine_grained_MI/stage4/slurm/submit_stage4_scaling.sh
```

**Step 2b: Multi-Node Strong Scaling Across HPE Slingshot 11 (`2 -> 5` Nodes, `6 -> 18` A100 GPUs):**
To extend the 1-node NVLink curve (`W = 1..4`) across `2, 3, 4, 5` Perlmutter nodes (`W = 6, 8, 9, 12, 16, 18` GPUs, reaching 1 subject per GPU + inter-node `private_excluded` vs. `full_allreduce`), submit the dedicated multi-node job (~20 min runtime; automatically updates `table5` and `fig3` when finished):
```bash
# Full 5-node curve up to W=18 (1 subject/GPU) in regular QOS:
sbatch /pscratch/sd/s/s_ahmed/Personalized_fine_grained_MI/stage4/slurm/submit_stage4_multinode_scaling.sh

# Or fast-turnaround 4-node alternative (up to W=16) in Perlmutter debug QOS (<=30 min):
sbatch --qos=debug --nodes=4 --time=00:30:00 \
  /pscratch/sd/s/s_ahmed/Personalized_fine_grained_MI/stage4/slurm/submit_stage4_multinode_scaling.sh
```

### Step 3 *(Optional)*: Binary Pairwise Head Fine-Tuning
Every Stage 4 variant already produces deployable 28-pair accuracies and cascades via 2-class logit restriction (`z[:, [a, b]]`) from the joint 8-class model in <1 second. If you also want 28 separately fine-tuned binary pair heads initialized from the Stage 4 backbone + frozen private modules (matching Arm B's `--init 8class` protocol):

```bash
sbatch /pscratch/sd/s/s_ahmed/Personalized_fine_grained_MI/stage4/slurm/submit_stage4_pair_finetune.sh
```

### Step 4: Regenerate All Tables & Figures on Login Node (No GPU Needed)
Whenever new runs finish, run:

```bash
export PYTHONNOUSERSITE=1
module load pytorch/2.8.0
python /pscratch/sd/s/s_ahmed/Personalized_fine_grained_MI/stage4/analyze_stage4.py
```

---

## 7. Mapping Outputs to Every Promised Quantity in the Presentation & Proposal

All generated tables are written to `results/stage4/tables/`, publication-ready PNG/PDF figures to `results/stage4/figures/`, and a plain-text digest to `results/stage4/stage4_summary.txt`.

| Promised Quantity (Proposal & Presentation Slides) | Where to Read It (`results/stage4/`) | Figure to Drop into Slides |
| --- | --- | --- |
| **Nested Arm Progression (`A0 -> A1 -> A2 -> A3`)** across **8-class** (primary), **4-class joint-level** (secondary), and **28 pairwise** | `tables/table1_main_arms_all_tasks.csv` (`accuracy_pct`, `decision_ms`, `itr_imagery_bpm`, `itr_with_2s_cue_bpm`) | `figures/fig1_stage4_arm_progression_and_itr.pdf` |
| **Paired Subject Deltas, 95% Bootstrap CIs, Count of Subjects Improved (`k/18`), & Sign-Flip `p`-values** (`A3` vs. `A0`, vs. `Arm B`, and vs. `Shared-Only`) | `tables/table2_paired_deltas_and_stats.csv` (present `subjects_improved` alongside `mean_delta_pp` and `[ci95_low_pp, ci95_high_pp]`) | `figures/fig1_stage4_arm_progression_and_itr.pdf` |
| **Per-Mechanism Stage 4 Attribution** (`shared_only` vs. `adapter_only`, `offset_only`, `film_only`, `full`, `full_noea`, `full_theta`, `full_sparsity`) | `tables/table3_ablations_and_shuffled_controls.csv` | `figures/fig2_stage4_ablations_and_shuffled_control.pdf` |
| **Shuffled-Scalar Control** (verifying FiLM gain vanishes when conditioning scalars are permuted across subjects) | `tables/table2_paired_deltas_and_stats.csv` (`Full vs. Shuffled FiLM`, `FiLM-only vs. Shuffled FiLM-only`) & `tables/table3_ablations_and_shuffled_controls.csv` | `figures/fig2_stage4_ablations_and_shuffled_control.pdf` |
| **Winner's-Curse / Validation-to-Test Gap** (comparing Stage 4 joint regularization `+0.28 pp` against Stage 2's `+4.08 pp` search gap) | `tables/table3_ablations_and_shuffled_controls.csv` (`val_minus_test_8class_pp`) | — |
| **Within-Joint (5 pairs) vs. Between-Joint (23 pairs) Gains & Confusion Structure** | `tables/table4_within_vs_between_joint.csv` + `full_noea/confusion_matrices/confusion_8class_4000ms.csv` & `confusion_4joint_4000ms.csv` | `figures/fig4_stage4_confusion_and_subject_offsets.pdf` |
| **DDP Communication Volume Savings** (Federated private-parameter exclusion vs. naive full-model all-reduce) | `tables/table5_ddp_scaling_comm_and_telemetry.csv` (`total_allreduce_mb`, `full_equiv_allreduce_mb`, `saved_allreduce_mb`, `comm_reduction_pct`) | `figures/fig3_stage4_ddp_scaling_comm_convergence.pdf` (Center panel) |
| **Multi-GPU Throughput & Scaling Curve (`1 -> N` GPUs) + GPU Utilization / Energy** | `tables/table5_ddp_scaling_comm_and_telemetry.csv` (`mean_samples_per_sec`, `speedup_vs_w1`, `parallel_efficiency_pct`) & `tables/table5b_nvidia_smi_hardware_telemetry.csv` | `figures/fig3_stage4_ddp_scaling_comm_convergence.pdf` (Left panel) |
| **Convergence Check (Single-GPU vs. Subject-Sharded DDP)** & **Rank-Locality Correctness Proof** | `tables/table5_ddp_scaling_comm_and_telemetry.csv` (`rank_locality_verified == True`, `mean_8class_acc_pct` for `w1_sync` vs. `w4_sync_priv_excl` vs. `w4_round_robin`) | `figures/fig3_stage4_ddp_scaling_comm_convergence.pdf` (Right panel) |
| **Physiological & Anatomical Interpretability** (learned per-subject latency shifts in ms, spatial adapter norms, slow-band SNR, ipsi/contra ratio) | `tables/table6_learned_private_parameters.csv` | `figures/fig4_stage4_confusion_and_subject_offsets.pdf` (Right panel) |
