"""
Stage 4 — Distributed Multi-Subject Joint Training (Federated Personalization DDP)
and Multi-Task Evaluation (8-class, 4-class joint-level, and 28 pairwise + Cascade).

Supports:
  - Perlmutter native SLURM (`srun`) and PyTorch `torchrun` multi-GPU / multi-node DDP
  - Single-GPU sequential execution (`world_size == 1`)
  - Exact rank-local private parameter isolation (`--comm-mode private_excluded`)
    vs. full-model all-reduce baseline (`--comm-mode full_allreduce`)
  - World-size-invariant microbatch gradient aggregation (`--batching-mode sync_all_subjects`)
    vs. per-rank subject-sharded updates (`--batching-mode round_robin_shard`)
  - Main arms, Stage 4 per-mechanism ablations, and shuffled-scalar controls
  - Automatic checkpoint resumption per (fold, window)
"""

# ===========================================================================
# DETERMINISM BOOTSTRAP — must execute before importing torch
# ===========================================================================
import os

SEED = int(os.environ.get("MI_SEED", "42"))
os.environ.setdefault("PYTHONHASHSEED", str(SEED))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import contextlib
import copy
import glob
import inspect
import itertools
import json
import math
import random
import socket
import subprocess
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

# Allow running either as `python stage4/run_stage4.py` or `cd stage4 && python run_stage4.py`
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from data_stage4 import (
    CLASS8_TO_JOINT4,
    EARLY_EXIT_WINDOWS,
    FIXED_CONFIG,
    JOINT4_CLASS_INDICES,
    JOINT_GROUP_NAMES,
    JOINT_NAMES,
    N_CLASSES,
    N_FOLDS,
    N_JOINTS,
    SAMPLING_RATE,
    TEMPORAL_SCALES,
    WINDOWS_MS,
    add_gaussian_noise_augmentation,
    cleanup_memory,
    compute_subject_raw_film_scalars,
    derangement_permutation,
    get_band_roots,
    list_subjects,
    load_stage2_configs,
    prepare_subject_fold_window,
    random_time_shift_trials,
    read_band_npz,
    subject_splits,
    verify_and_get_channel_names,
    zscore_film_across_subjects,
)
from model_stage4 import (
    SharedShallowBackbone,
    SubjectPrivateModule,
    count_parameters,
    parameter_communication_breakdown,
)


torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=False)

ALL_PAIRS = list(itertools.combinations(range(N_CLASSES), 2))

BATCH_SIZE = 32
MAX_EPOCHS = 50
LR_SHARED = 1e-3
LR_ADAPTER = 1e-3
LR_OFFSET = 1e-2
LR_SPARSITY = 1e-3
WEIGHT_DECAY_SHARED = 1e-4
WEIGHT_DECAY_ADAPTER = 1e-3
NOISE_LEVEL = 0.15

SMOKE = os.environ.get("MI_SMOKE") == "1"
if SMOKE:
    MAX_EPOCHS = 2


VARIANT_PRESETS = {
    # Single-subject references (trained independently per subject, no cross-subject sharing)
    "single_subject_noea": dict(
        mode="single", ea=False, adapter=False, offset=False, film=False,
        theta=False, sparsity=False, shuffle_film=False,
    ),
    "single_subject_ea": dict(
        mode="single", ea=True, adapter=False, offset=False, film=False,
        theta=False, sparsity=False, shuffle_film=False,
    ),
    # Pooled 18-subject shared ShallowConvNet without private parts
    "shared_only": dict(
        mode="joint", ea=True, adapter=False, offset=False, film=False,
        theta=False, sparsity=False, shuffle_film=False,
    ),
    # Stage 4 per-mechanism ablations
    "adapter_only": dict(
        mode="joint", ea=True, adapter=True, offset=False, film=False,
        theta=False, sparsity=False, shuffle_film=False,
    ),
    "offset_only": dict(
        mode="joint", ea=True, adapter=False, offset=True, film=False,
        theta=False, sparsity=False, shuffle_film=False,
    ),
    "film_only": dict(
        mode="joint", ea=True, adapter=False, offset=False, film=True,
        theta=False, sparsity=False, shuffle_film=False,
    ),
    # Stage 4 headline model (Arm A3)
    "full": dict(
        mode="joint", ea=True, adapter=True, offset=True, film=True,
        theta=False, sparsity=False, shuffle_film=False,
    ),
    "full_noea": dict(
        mode="joint", ea=False, adapter=True, offset=True, film=True,
        theta=False, sparsity=False, shuffle_film=False,
    ),
    # Optional Stage 4 extensions
    "full_sparsity": dict(
        mode="joint", ea=True, adapter=True, offset=True, film=True,
        theta=False, sparsity=True, shuffle_film=False,
    ),
    "full_theta": dict(
        mode="joint", ea=True, adapter=True, offset=True, film=True,
        theta=True, sparsity=False, shuffle_film=False,
    ),
    # Pre-registered shuffled-scalar controls
    "shuffled_film": dict(
        mode="joint", ea=True, adapter=True, offset=True, film=True,
        theta=False, sparsity=False, shuffle_film=True,
    ),
    "shuffled_film_only": dict(
        mode="joint", ea=True, adapter=False, offset=False, film=True,
        theta=False, sparsity=False, shuffle_film=True,
    ),
    "shuffled_theta": dict(
        mode="joint", ea=True, adapter=True, offset=True, film=True,
        theta=True, sparsity=False, shuffle_film=True,
    ),
}


# ===========================================================================
# DETERMINISTIC SEEDING & DISTRIBUTED RUNTIME
# ===========================================================================
def set_all_seeds(s):
    s = int(s)
    random.seed(s)
    np.random.seed(s % (2 ** 32))
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(s)


def seed_worker(worker_id):
    ws = torch.initial_seed() % (2 ** 32)
    np.random.seed(ws)
    random.seed(ws)


def resolve_slurm_master_addr():
    nodelist = (
        os.environ.get("SLURM_STEP_NODELIST")
        or os.environ.get("SLURM_NODELIST")
        or os.environ.get("SLURM_JOB_NODELIST")
    )
    if nodelist:
        try:
            out = subprocess.check_output(
                ["scontrol", "show", "hostnames", nodelist], text=True
            ).splitlines()
            if out:
                return out[0].strip()
        except Exception:
            pass
    return socket.gethostname()


def init_distributed(backend_override=None):
    """Initialize process group from either torchrun or SLURM srun env vars."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
    elif "SLURM_NTASKS" in os.environ and int(os.environ["SLURM_NTASKS"]) > 1:
        rank = int(os.environ["SLURM_PROCID"])
        world_size = int(os.environ["SLURM_NTASKS"])
        local_rank = int(os.environ.get("SLURM_LOCALID", 0))
        # Always derive MASTER_ADDR from SLURM_STEP_NODELIST so multi-step jobs
        # using subsets of allocated nodes always connect to Step Rank 0's node.
        os.environ["MASTER_ADDR"] = resolve_slurm_master_addr()
        job_id = int(os.environ.get("SLURM_JOB_ID", "0") or "0")
        os.environ.setdefault("MASTER_PORT", str(29500 + (job_id % 1000)))
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ["LOCAL_RANK"] = str(local_rank)
    else:
        rank, world_size, local_rank = 0, 1, 0

    use_cuda = torch.cuda.is_available() and backend_override != "gloo"
    if use_cuda:
        n_vis = torch.cuda.device_count()
        dev_idx = local_rank % max(1, n_vis)
        torch.cuda.set_device(dev_idx)
        device = torch.device(f"cuda:{dev_idx}")
        gpu_name = torch.cuda.get_device_name(dev_idx)
    else:
        device = torch.device("cpu")
        gpu_name = "cpu"

    if world_size > 1 and not dist.is_initialized():
        backend = backend_override or ("nccl" if use_cuda else "gloo")
        init_kwargs = dict(backend=backend, rank=rank, world_size=world_size)
        if use_cuda and backend == "nccl" and "device_id" in inspect.signature(dist.init_process_group).parameters:
            init_kwargs["device_id"] = device
        dist.init_process_group(**init_kwargs)

    return rank, world_size, local_rank, device, gpu_name


def cleanup_distributed(sync=False):
    if dist.is_initialized():
        if sync:
            dist.barrier()
        dist.destroy_process_group()


def is_main(rank):
    return rank == 0


def rprint(rank, msg):
    if rank == 0:
        print(msg, flush=True)


# ===========================================================================
# DATASETS & LOADERS
# ===========================================================================
class EEGDataset(Dataset):
    def __init__(self, eeg_data, labels):
        self.eeg_data = torch.from_numpy(np.ascontiguousarray(eeg_data, dtype=np.float32))
        self.labels = torch.from_numpy(np.ascontiguousarray(labels, dtype=np.int64))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.eeg_data[idx], self.labels[idx]


def build_subject_loaders(
    Xtr, ytr, Xva, yva, Xte, yte, aug_seed, loader_seed,
    time_shift_samples=0, batch_size=BATCH_SIZE
):
    """Build deterministic train/val/test loaders for one subject."""
    if time_shift_samples > 0:
        Xtr_base = random_time_shift_trials(Xtr, time_shift_samples, seed=aug_seed + 13)
        Xtr_shift2 = random_time_shift_trials(Xtr, time_shift_samples, seed=aug_seed + 29)
        Xaug = add_gaussian_noise_augmentation(
            Xtr_shift2, noise_level=NOISE_LEVEL, random_seed=aug_seed
        )
    else:
        Xtr_base = Xtr
        Xaug = add_gaussian_noise_augmentation(
            Xtr, noise_level=NOISE_LEVEL, random_seed=aug_seed
        )

    Xtr_final = np.concatenate([Xtr_base, Xaug], axis=0)
    ytr_final = np.concatenate([ytr, ytr], axis=0)

    g = torch.Generator()
    g.manual_seed(int(loader_seed))
    kw = dict(batch_size=batch_size, num_workers=0, worker_init_fn=seed_worker)
    tr_loader = DataLoader(EEGDataset(Xtr_final, ytr_final), shuffle=True, generator=g, **kw)
    va_loader = DataLoader(EEGDataset(Xva, yva), shuffle=False, **kw)
    te_loader = DataLoader(EEGDataset(Xte, yte), shuffle=False, **kw)
    return tr_loader, va_loader, te_loader


# ===========================================================================
# FULL-MODEL DDP WRAPPER (FOR SYSTEMS BENCHMARK: full_allreduce vs private_excluded)
# ===========================================================================
class FullModelDDPWrapper(nn.Module):
    """Wraps both shared backbone and ALL 18 private modules inside a single Module.

    Used ONLY when --comm-mode full_allreduce is requested for the distributed
    systems benchmark comparing full-model all-reduce against private-parameter
    exclusion (Federated Personalization).
    """

    def __init__(self, shared_backbone, private_dict):
        super().__init__()
        self.shared = shared_backbone
        self.private_dict = private_dict

    def forward(self, x, subj_key=None, film_vec=None, touch_all_params=False):
        priv = self.private_dict[subj_key] if (subj_key is not None and subj_key in self.private_dict) else None
        out = self.shared(x, private_mod=priv, film_vec=film_vec)
        if touch_all_params:
            # Multiply every parameter by 0.0 so static-graph DDP packs & all-reduces
            # 100% of parameters without altering mathematical gradients.
            zero_touch = sum(p.sum() for p in self.parameters()) * 0.0
            out = out + zero_touch
        return out


# ===========================================================================
# STAGE 3 ACCUMULATING CASCADE & WOLPAW ITR
# ===========================================================================
@torch.no_grad()
def fit_temperature(logits, labels):
    """Exact 1D convex NLL minimization over T in (0.05, 100) via two-stage vectorized grid."""
    if logits.numel() == 0 or len(labels) == 0:
        return 1.0
    lg = logits.detach().float()
    lb = labels.detach().long()
    idx = torch.arange(len(lb), device=lg.device)
    log_lo, log_hi = math.log(0.0501), math.log(99.9)

    grid1 = torch.linspace(log_lo, log_hi, 81, device=lg.device, dtype=torch.float32)
    logp1 = F.log_softmax(lg.unsqueeze(0) / torch.exp(grid1).view(-1, 1, 1), dim=-1)
    nll1 = -logp1[:, idx, lb].mean(dim=1)
    c = float(grid1[int(nll1.argmin().item())].item())
    step = (log_hi - log_lo) / 80.0

    grid2 = torch.linspace(max(log_lo, c - step), min(log_hi, c + step), 41, device=lg.device, dtype=torch.float32)
    logp2 = F.log_softmax(lg.unsqueeze(0) / torch.exp(grid2).view(-1, 1, 1), dim=-1)
    nll2 = -logp2[:, idx, lb].mean(dim=1)
    T = float(torch.exp(grid2[int(nll2.argmin().item())]).item())
    return T if math.isfinite(T) and 0.05 < T < 100.0 else 1.0


def accumulate_probs(probs, weights, windows, upto_ms):
    used = [ms for ms in windows if ms <= upto_ms]
    tot_w = sum(weights[ms] for ms in used)
    return sum(weights[ms] * probs[ms] for ms in used) / max(tot_w, 1e-12)


@torch.no_grad()
def precompute_cascade_stages(probs, weights, windows):
    stage_preds, stage_margins = {}, {}
    for ms in windows:
        p = accumulate_probs(probs, weights, windows, ms)
        k_top = min(2, p.shape[1])
        topv = torch.topk(p, k_top, dim=1).values
        stage_preds[ms] = p.argmax(1)
        stage_margins[ms] = (topv[:, 0] - topv[:, 1]) if k_top == 2 else topv[:, 0]
    return stage_preds, stage_margins


@torch.no_grad()
def run_cascade_from_precomputed(stage_preds, stage_margins, windows, tau):
    n = stage_preds[windows[0]].shape[0]
    preds = torch.zeros(n, dtype=torch.long)
    times = torch.zeros(n, dtype=torch.float)
    decided = torch.zeros(n, dtype=torch.bool)
    for ms in windows:
        if ms == windows[-1]:
            fire = ~decided
        elif ms in EARLY_EXIT_WINDOWS:
            fire = (~decided) & (stage_margins[ms] >= tau)
        else:
            fire = torch.zeros_like(decided)
        if fire.any():
            preds[fire] = stage_preds[ms][fire]
            times[fire] = float(ms)
            decided |= fire
    return preds, times


@torch.no_grad()
def cascade_eval(val_logits, val_labels, test_logits, test_labels, n_classes, windows=WINDOWS_MS):
    """Exact Stage 3 cascade calibration, stage weighting, and margin threshold fit."""
    val_p, test_p, weights, temps = {}, {}, {}, {}
    for ms in windows:
        T = fit_temperature(val_logits[ms], val_labels)
        temps[ms] = T
        val_p[ms] = F.softmax(val_logits[ms] / T, dim=1)
        test_p[ms] = F.softmax(test_logits[ms] / T, dim=1)
        acc = (val_p[ms].argmax(1) == val_labels).float().mean().item()
        weights[ms] = max(1e-3, acc - 1.0 / n_classes)
    tot = sum(weights.values())
    weights = {ms: w / tot for ms, w in weights.items()}

    val_sp, val_sm = precompute_cascade_stages(val_p, weights, windows)
    full_acc = (val_sp[windows[-1]] == val_labels).float().mean().item()
    se = math.sqrt(max(full_acc * (1.0 - full_acc), 1e-6) / max(len(val_labels), 1))
    tau = 1.01
    for t in np.arange(0.02, 1.0, 0.02):
        preds_v, _ = run_cascade_from_precomputed(val_sp, val_sm, windows, float(t))
        if (preds_v == val_labels).float().mean().item() >= full_acc - se:
            tau = float(t)
            break

    test_sp, test_sm = precompute_cascade_stages(test_p, weights, windows)
    preds, times = run_cascade_from_precomputed(test_sp, test_sm, windows, tau)
    return dict(
        n_correct=int((preds == test_labels).sum().item()),
        n_correct_no_exit=int((test_sp[windows[-1]] == test_labels).sum().item()),
        n_test=int(len(test_labels)),
        mean_decision_ms=float(times.mean().item()),
        tau=float(tau),
        weights={str(k): round(float(v), 5) for k, v in weights.items()},
        temperatures={str(k): round(float(v), 4) for k, v in temps.items()},
    )


def logits_8_to_joint4_logprobs(logits_8):
    """Marginalize 8-class probabilities into 4 joint-level log-probabilities."""
    probs8 = F.softmax(logits_8, dim=1)
    joint_probs = []
    for j in range(N_JOINTS):
        cols = JOINT4_CLASS_INDICES[j]
        joint_probs.append(probs8[:, cols].sum(dim=1, keepdim=True))
    p4 = torch.cat(joint_probs, dim=1)
    return torch.log(torch.clamp(p4, min=1e-12))


# ===========================================================================
# JOINT STAGE 4 DDP TRAINING FOR ONE (FOLD, WINDOW)
# ===========================================================================
def build_private_optimizers(private_dict, owned_subjects, preset):
    param_groups = []
    for s in owned_subjects:
        pm = private_dict[str(s)]
        if pm.spatial_adapter is not None:
            param_groups.append(
                dict(params=list(pm.spatial_adapter.parameters()),
                     lr=LR_ADAPTER, weight_decay=WEIGHT_DECAY_ADAPTER)
            )
        if pm.latency_offset is not None:
            param_groups.append(
                dict(params=list(pm.latency_offset.parameters()),
                     lr=LR_OFFSET, weight_decay=0.0)
            )
        if pm.channel_sparsity is not None:
            param_groups.append(
                dict(params=list(pm.channel_sparsity.parameters()),
                     lr=LR_SPARSITY, weight_decay=0.0)
            )
    if not param_groups:
        return None
    return optim.Adam(param_groups)


def sync_batchnorm_buffers(shared_backbone, n_owned, n_total, world_size):
    """Weight-average BatchNorm running_mean and running_var across ranks."""
    if world_size <= 1 or not dist.is_initialized():
        return
    w = float(n_owned) / float(n_total)
    with torch.no_grad():
        for m in shared_backbone.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                m.running_mean.mul_(w)
                dist.all_reduce(m.running_mean, op=dist.ReduceOp.SUM)
                m.running_var.mul_(w)
                dist.all_reduce(m.running_var, op=dist.ReduceOp.SUM)


@torch.no_grad()
def evaluate_local_subjects(shared_backbone, private_dict, film_tensors, loaders_by_subj, owned_subjects, device):
    shared_backbone.eval()
    for s in owned_subjects:
        private_dict[str(s)].eval()

    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    per_subj = {}

    for s in owned_subjects:
        pm = private_dict[str(s)]
        fvec = film_tensors.get(s)
        s_loss, s_corr, s_cnt = 0.0, 0, 0
        logits_list, labels_list = [], []
        for eeg, labels in loaders_by_subj[s]:
            eeg = eeg.to(device)
            labels = labels.to(device)
            out = shared_backbone(eeg, private_mod=pm, film_vec=fvec)
            s_loss += criterion(out, labels).item()
            s_corr += int((out.argmax(1) == labels).sum().item())
            s_cnt += int(labels.size(0))
            logits_list.append(out.detach().cpu())
            labels_list.append(labels.detach().cpu())
        total_loss += s_loss
        total_correct += s_corr
        total_count += s_cnt
        per_subj[s] = dict(
            loss=s_loss / max(s_cnt, 1),
            accuracy=100.0 * s_corr / max(s_cnt, 1),
            logits=torch.cat(logits_list, dim=0),
            labels=torch.cat(labels_list, dim=0),
        )
    return total_loss, total_correct, total_count, per_subj


def train_joint_fold_window(
    fold, window_ms, tw_idx, all_subjects, owned_subjects,
    subj_data, film_z_by_subj, preset, opts, rank, world_size, device
):
    """Run one joint 18-subject DDP training for a single (fold, window)."""
    n_total_subj = len(all_subjects)
    sample_s = owned_subjects[0]
    n_channels = subj_data[sample_s]["Xtr"].shape[1]
    n_timepoints = subj_data[sample_s]["Xtr"].shape[2]
    ts = TEMPORAL_SCALES["fast"]
    film_dim = 3 if preset["theta"] else 2

    # Identical initialization seed across ALL ranks so shared backbone starts identical
    model_seed = int(SEED + opts.repeat * 100000 + fold * 1000 + tw_idx * 100 + 77)
    set_all_seeds(model_seed)
    shared_backbone = SharedShallowBackbone(
        n_channels=n_channels,
        n_timepoints=n_timepoints,
        n_classes=N_CLASSES,
        kernel=ts["kernel"],
        pool=ts["pool"],
        stride=ts["stride"],
        n_spat=FIXED_CONFIG["n_spat"],
        use_film=preset["film"],
        film_dim=film_dim,
    ).to(device)

    has_any_private = preset["adapter"] or preset["offset"] or preset["sparsity"]
    private_dict = nn.ModuleDict()
    for s in all_subjects:
        # Deterministic per-subject private init independent of world_size/rank
        set_all_seeds(model_seed + s * 31)
        private_dict[str(s)] = SubjectPrivateModule(
            n_spat=FIXED_CONFIG["n_spat"],
            n_channels=n_channels,
            fs=ts["fs"],
            use_adapter=preset["adapter"],
            adapter_rank=opts.adapter_rank,
            use_offset=preset["offset"],
            max_shift_ms=opts.max_offset_ms,
            use_sparsity=preset["sparsity"],
        ).to(device)

    # Snapshot non-owned private parameters BEFORE training for rank-locality proof
    non_owned_subjects = [s for s in all_subjects if s not in owned_subjects]
    sentinel_snapshots = {
        s: {k: v.detach().clone() for k, v in private_dict[str(s)].state_dict().items()}
        for s in non_owned_subjects
    }

    film_tensors = {
        s: torch.tensor(film_z_by_subj[s], dtype=torch.float32, device=device)
        for s in all_subjects
    }

    comm_info = parameter_communication_breakdown(
        shared_backbone,
        private_dict[str(all_subjects[0])],
        n_subjects=n_total_subj,
    )

    # Set up DDP wrapping according to --comm-mode
    use_ddp = world_size > 1 and dist.is_initialized()
    dev_ids = [device.index] if device.type == "cuda" else None

    if opts.comm_mode == "private_excluded":
        ddp_model = DDP(shared_backbone, device_ids=dev_ids) if use_ddp else shared_backbone
        opt_shared = optim.Adam(
            shared_backbone.parameters(), lr=LR_SHARED, weight_decay=WEIGHT_DECAY_SHARED
        )
        opt_private = build_private_optimizers(private_dict, owned_subjects, preset) if has_any_private else None
        bytes_per_allreduce = comm_info["allreduce_bytes_private_excluded"]

        # Structural pointer disjointness check
        if has_any_private:
            ddp_ptrs = {p.data_ptr() for p in ddp_model.parameters()}
            priv_ptrs = {p.data_ptr() for p in private_dict.parameters()}
            assert len(ddp_ptrs & priv_ptrs) == 0, "Private parameters leaked into DDP!"
    else:
        # full_allreduce benchmark mode: wrap shared + ALL 18 private modules inside DDP
        full_wrapper = FullModelDDPWrapper(shared_backbone, private_dict).to(device)
        ddp_model = DDP(full_wrapper, device_ids=dev_ids) if use_ddp else full_wrapper
        opt_shared = optim.Adam(
            shared_backbone.parameters(), lr=LR_SHARED, weight_decay=WEIGHT_DECAY_SHARED
        )
        opt_private = build_private_optimizers(private_dict, all_subjects, preset) if has_any_private else None
        bytes_per_allreduce = comm_info["allreduce_bytes_full_model"]

    sched_shared = optim.lr_scheduler.ReduceLROnPlateau(
        opt_shared, mode="min", factor=0.5, patience=5
    )
    sched_private = (
        optim.lr_scheduler.ReduceLROnPlateau(opt_private, mode="min", factor=0.5, patience=5)
        if opt_private is not None
        else None
    )

    # Build deterministic loaders for owned subjects
    tr_loaders, va_loaders, te_loaders = {}, {}, {}
    shift_samp = int(round(opts.time_shift_aug_ms * ts["fs"] / 1000.0)) if opts.time_shift_aug_ms > 0 else 0
    for s in owned_subjects:
        aug_seed = int(SEED + opts.repeat * 10000 + s + fold + tw_idx * 100)
        loader_seed = int(SEED + opts.repeat * 10000 + s * 1000 + fold * 100 + tw_idx)
        tr_l, va_l, te_l = build_subject_loaders(
            subj_data[s]["Xtr"], subj_data[s]["ytr"],
            subj_data[s]["Xva"], subj_data[s]["yva"],
            subj_data[s]["Xte"], subj_data[s]["yte"],
            aug_seed=aug_seed,
            loader_seed=loader_seed,
            time_shift_samples=shift_samp,
        )
        tr_loaders[s] = tr_l
        va_loaders[s] = va_l
        te_loaders[s] = te_l

    criterion = nn.CrossEntropyLoss()
    n_epochs = opts.epochs

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_shared_state = None
    best_priv_states = None

    history_rows = []
    num_allreduce_steps = 0
    total_samples_processed_global = 0
    compute_plus_comm_sec = 0.0
    eval_sec = 0.0

    # Max batches per subject (every subject has 384 aug trials -> 12 batches of 32)
    batches_per_subj = len(tr_loaders[owned_subjects[0]])
    local_total_batches = len(owned_subjects) * batches_per_subj
    if use_ddp:
        t_cnt = torch.tensor([local_total_batches], dtype=torch.long, device=device)
        dist.all_reduce(t_cnt, op=dist.ReduceOp.MAX)
        max_rank_batches = int(t_cnt.item())
    else:
        max_rank_batches = local_total_batches

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_train_wall_start = time.perf_counter()

    for epoch in range(1, n_epochs + 1):
        t_ep0 = time.perf_counter()
        shared_backbone.train()
        for s in owned_subjects:
            private_dict[str(s)].train()

        # Materialize epoch batches per owned subject (deterministic generator in DataLoader)
        subj_batches = {s: list(tr_loaders[s]) for s in owned_subjects}
        ep_loss_sum = 0.0
        ep_sample_cnt = 0

        if opts.batching_mode == "sync_all_subjects":
            # World-size-invariant microbatch aggregation:
            # 12 synchronized optimizer steps/epoch across all 18 subjects.
            scale_shared = float(world_size) / float(n_total_subj)
            inv_scale_priv = float(n_total_subj) / float(world_size)

            for b_idx in range(batches_per_subj):
                opt_shared.zero_grad(set_to_none=True)
                if opt_private is not None:
                    opt_private.zero_grad(set_to_none=True)

                for k_idx, s in enumerate(owned_subjects):
                    is_last_local = (k_idx == len(owned_subjects) - 1)
                    sync_ctx = (
                        ddp_model.no_sync()
                        if (use_ddp and not is_last_local)
                        else contextlib.nullcontext()
                    )
                    eeg, labels = subj_batches[s][b_idx]
                    eeg = eeg.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)
                    pm = private_dict[str(s)]
                    fvec = film_tensors[s]

                    # Deterministic per-(epoch, batch, subject) RNG so Dropout masks
                    # are invariant to world_size W in sync_all_subjects mode
                    step_rng_seed = int(model_seed + epoch * 100000 + b_idx * 1000 + s)
                    torch.manual_seed(step_rng_seed)
                    if device.type == "cuda":
                        torch.cuda.manual_seed(step_rng_seed)

                    with sync_ctx:
                        if opts.comm_mode == "private_excluded":
                            out = ddp_model(eeg, private_mod=pm, film_vec=fvec)
                        else:
                            out = ddp_model(eeg, subj_key=str(s), film_vec=fvec, touch_all_params=True)
                        ce = criterion(out, labels)
                        reg = pm.regularization_loss(opts.sparsity_l1)
                        loss = scale_shared * (ce + reg)
                        loss.backward()

                    ep_loss_sum += float(ce.detach().item()) * labels.size(0)
                    ep_sample_cnt += int(labels.size(0))

                if opt_private is not None and opts.comm_mode == "private_excluded":
                    # Restore natural per-subject gradient scale on rank-local private params
                    with torch.no_grad():
                        for s in owned_subjects:
                            for p in private_dict[str(s)].parameters():
                                if p.grad is not None:
                                    p.grad.mul_(inv_scale_priv)

                opt_shared.step()
                if opt_private is not None:
                    opt_private.step()
                if use_ddp:
                    num_allreduce_steps += 1

            sync_batchnorm_buffers(shared_backbone, len(owned_subjects), n_total_subj, world_size)

        else:
            # round_robin_shard: 1 subject-batch per rank per step, interleaved across owned subjects
            flat_schedule = []
            for b_idx in range(batches_per_subj):
                for s in owned_subjects:
                    flat_schedule.append((s, subj_batches[s][b_idx]))

            # Deterministic shuffle of local subject-batch order per (epoch, rank)
            rng_sched = random.Random(int(SEED + epoch * 997 + rank * 37))
            rng_sched.shuffle(flat_schedule)

            total_global_real_batches = n_total_subj * batches_per_subj
            real_weight = (float(world_size) * float(max_rank_batches)) / float(total_global_real_batches)
            inv_priv = 1.0 / max(real_weight, 1e-12)

            for step_i in range(max_rank_batches):
                opt_shared.zero_grad(set_to_none=True)
                if opt_private is not None:
                    opt_private.zero_grad(set_to_none=True)

                if step_i < len(flat_schedule):
                    s, (eeg, labels) = flat_schedule[step_i]
                    eeg = eeg.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)
                    pm = private_dict[str(s)]
                    fvec = film_tensors[s]
                    if opts.comm_mode == "private_excluded":
                        out = ddp_model(eeg, private_mod=pm, film_vec=fvec)
                    else:
                        out = ddp_model(eeg, subj_key=str(s), film_vec=fvec, touch_all_params=True)
                    ce = criterion(out, labels)
                    reg = pm.regularization_loss(opts.sparsity_l1)
                    loss = real_weight * (ce + reg)
                    loss.backward()

                    if opt_private is not None and opts.comm_mode == "private_excluded":
                        with torch.no_grad():
                            for p in pm.parameters():
                                if p.grad is not None:
                                    p.grad.mul_(inv_priv)

                    opt_shared.step()
                    if opt_private is not None:
                        opt_private.step()

                    ep_loss_sum += float(ce.detach().item()) * labels.size(0)
                    ep_sample_cnt += int(labels.size(0))
                else:
                    # Padded dummy sync step when 18 % world_size != 0 (contributes 0.0 grad)
                    s_pad, (eeg_pad, _) = flat_schedule[0]
                    eeg_pad = eeg_pad[:2].to(device, non_blocking=True)
                    shared_backbone.bn.eval()
                    if opts.comm_mode == "private_excluded":
                        out_pad = ddp_model(eeg_pad, private_mod=None, film_vec=film_tensors[s_pad])
                    else:
                        out_pad = ddp_model(eeg_pad, subj_key=str(s_pad), film_vec=film_tensors[s_pad], touch_all_params=True)
                    shared_backbone.bn.train()
                    (0.0 * out_pad.sum()).backward()
                    opt_shared.step()

                if use_ddp:
                    num_allreduce_steps += 1

            sync_batchnorm_buffers(shared_backbone, len(owned_subjects), n_total_subj, world_size)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_ep_train = time.perf_counter() - t_ep0
        compute_plus_comm_sec += t_ep_train

        # Global validation across all 18 subjects (inner validation fold only)
        t_ev0 = time.perf_counter()
        v_loss, v_corr, v_cnt, _ = evaluate_local_subjects(
            shared_backbone, private_dict, film_tensors, va_loaders, owned_subjects, device
        )
        stats_vec = torch.tensor(
            [ep_loss_sum, float(ep_sample_cnt), v_loss, float(v_corr), float(v_cnt)],
            dtype=torch.float64,
            device=device,
        )
        if use_ddp:
            dist.all_reduce(stats_vec, op=dist.ReduceOp.SUM)

        g_tr_loss = float(stats_vec[0].item() / max(stats_vec[1].item(), 1.0))
        g_samples = int(round(stats_vec[1].item()))
        g_val_loss = float(stats_vec[2].item() / max(stats_vec[4].item(), 1.0))
        g_val_acc = float(100.0 * stats_vec[3].item() / max(stats_vec[4].item(), 1.0))
        total_samples_processed_global += g_samples

        sched_shared.step(g_val_loss)
        if sched_private is not None:
            sched_private.step(g_val_loss)

        if g_val_acc > best_val_acc or (g_val_acc == best_val_acc and g_val_loss < best_val_loss):
            best_val_acc = g_val_acc
            best_val_loss = g_val_loss
            best_epoch = epoch
            best_shared_state = {k: v.detach().cpu().clone() for k, v in shared_backbone.state_dict().items()}
            best_priv_states = {
                s: {k: v.detach().cpu().clone() for k, v in private_dict[str(s)].state_dict().items()}
                for s in owned_subjects
            }

        eval_sec += time.perf_counter() - t_ev0
        history_rows.append(
            dict(
                fold=fold + 1,
                window_ms=window_ms,
                epoch=epoch,
                train_loss=round(g_tr_loss, 6),
                val_loss=round(g_val_loss, 6),
                val_acc_8class=round(g_val_acc, 4),
                epoch_train_sec=round(t_ep_train, 4),
            )
        )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_sec = time.perf_counter() - t_train_wall_start

    # ------------------------------------------------------------------
    # RANK-LOCALITY CORRECTNESS VERIFICATION (Proposal p. 11)
    # ------------------------------------------------------------------
    max_non_owned_diff = 0.0
    non_owned_grads_clean = True
    if opts.comm_mode == "private_excluded" and has_any_private:
        for s in non_owned_subjects:
            pm = private_dict[str(s)]
            for p in pm.parameters():
                if p.grad is not None:
                    non_owned_grads_clean = False
            cur_sd = pm.state_dict()
            for k, v_init in sentinel_snapshots[s].items():
                diff = float((cur_sd[k] - v_init).abs().max().cpu().item())
                max_non_owned_diff = max(max_non_owned_diff, diff)
        if not non_owned_grads_clean or max_non_owned_diff > 0.0:
            raise RuntimeError(
                f"[Rank {rank}] Rank-locality check FAILED: non_owned_grads_clean={non_owned_grads_clean}, "
                f"max_non_owned_diff={max_non_owned_diff}"
            )

    # Restore best validation checkpoint before final evaluation
    if best_shared_state is not None:
        shared_backbone.load_state_dict({k: v.to(device) for k, v in best_shared_state.items()})
    if best_priv_states is not None:
        for s in owned_subjects:
            private_dict[str(s)].load_state_dict({k: v.to(device) for k, v in best_priv_states[s].items()})

    _, _, _, local_val_eval = evaluate_local_subjects(
        shared_backbone, private_dict, film_tensors, va_loaders, owned_subjects, device
    )
    _, _, _, local_test_eval = evaluate_local_subjects(
        shared_backbone, private_dict, film_tensors, te_loaders, owned_subjects, device
    )

    local_priv_summaries = {s: private_dict[str(s)].summary_dict() for s in owned_subjects}

    # Gather per-subject predictions, private summaries, and rank locality checks to Rank 0
    rank_payload = dict(
        rank=rank,
        owned_subjects=owned_subjects,
        val_eval=local_val_eval,
        test_eval=local_test_eval,
        priv_summaries=local_priv_summaries,
        priv_states=best_priv_states,
        rank_locality_verified=bool(non_owned_grads_clean and max_non_owned_diff == 0.0),
        max_non_owned_param_diff=float(max_non_owned_diff),
    )

    if use_ddp:
        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, rank_payload)
    else:
        gathered = [rank_payload]

    # Merge gathered dictionaries
    merged_val, merged_test, merged_priv_sum, merged_priv_states = {}, {}, {}, {}
    all_ranks_verified = True
    for item in gathered:
        all_ranks_verified = all_ranks_verified and item["rank_locality_verified"]
        for s in item["owned_subjects"]:
            merged_val[s] = item["val_eval"][s]
            merged_test[s] = item["test_eval"][s]
            merged_priv_sum[s] = item["priv_summaries"][s]
            if item["priv_states"] is not None:
                merged_priv_states[s] = item["priv_states"][s]

    # Communication & throughput summary for this (fold, window)
    total_allreduce_bytes = int(num_allreduce_steps * bytes_per_allreduce) if use_ddp else 0
    full_equiv_bytes = int(num_allreduce_steps * comm_info["allreduce_bytes_full_model"]) if use_ddp else 0
    peak_vram_mib = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
        if device.type == "cuda"
        else 0.0
    )

    telemetry = dict(
        fold=fold + 1,
        window_ms=window_ms,
        world_size=world_size,
        comm_mode=opts.comm_mode,
        batching_mode=opts.batching_mode,
        epochs=n_epochs,
        best_epoch=best_epoch,
        best_global_val_acc_8class=round(best_val_acc, 4),
        wall_sec=round(wall_sec, 4),
        train_compute_comm_sec=round(compute_plus_comm_sec, 4),
        val_eval_sec=round(eval_sec, 4),
        samples_per_sec_global=round(total_samples_processed_global / max(compute_plus_comm_sec, 1e-9), 2),
        epochs_per_sec=round(n_epochs / max(compute_plus_comm_sec, 1e-9), 4),
        num_allreduce_calls=int(num_allreduce_steps),
        bytes_per_allreduce_step=int(bytes_per_allreduce) if use_ddp else 0,
        total_allreduce_mb=round(total_allreduce_bytes / (1024 ** 2), 4),
        full_model_equiv_allreduce_mb=round(full_equiv_bytes / (1024 ** 2), 4),
        saved_allreduce_mb=round((full_equiv_bytes - total_allreduce_bytes) / (1024 ** 2), 4),
        rank_locality_verified_all_ranks=bool(all_ranks_verified),
        peak_vram_mib=peak_vram_mib,
        **comm_info,
    )

    return dict(
        val_eval=merged_val,
        test_eval=merged_test,
        priv_summaries=merged_priv_sum,
        shared_state=best_shared_state,
        priv_states=merged_priv_states,
        film_z=film_z_by_subj,
        history=history_rows,
        telemetry=telemetry,
    )


# ===========================================================================
# SINGLE-SUBJECT REFERENCE TRAINING (FOR single_subject_noea / single_subject_ea)
# ===========================================================================
def train_single_subject_fold_window(
    fold, window_ms, tw_idx, all_subjects, owned_subjects,
    subj_data, preset, opts, rank, world_size, device
):
    """Train independent single-subject ShallowConvNet models (sharded across GPUs)."""
    ts = TEMPORAL_SCALES["fast"]
    shift_samp = int(round(opts.time_shift_aug_ms * ts["fs"] / 1000.0)) if opts.time_shift_aug_ms > 0 else 0
    criterion = nn.CrossEntropyLoss()

    local_val_eval, local_test_eval, local_priv_sum = {}, {}, {}
    t0 = time.perf_counter()

    for s in owned_subjects:
        Xtr, ytr = subj_data[s]["Xtr"], subj_data[s]["ytr"]
        Xva, yva = subj_data[s]["Xva"], subj_data[s]["yva"]
        Xte, yte = subj_data[s]["Xte"], subj_data[s]["yte"]

        aug_seed = int(SEED + opts.repeat * 10000 + s + fold + tw_idx * 100)
        run_seed = int(SEED + opts.repeat * 10000 + s * 1000 + fold * 100 + tw_idx + 50000)
        tr_l, va_l, te_l = build_subject_loaders(
            Xtr, ytr, Xva, yva, Xte, yte,
            aug_seed=aug_seed, loader_seed=run_seed, time_shift_samples=shift_samp,
        )
        set_all_seeds(run_seed)
        model = SharedShallowBackbone(
            n_channels=Xtr.shape[1],
            n_timepoints=Xtr.shape[2],
            n_classes=N_CLASSES,
            kernel=ts["kernel"],
            pool=ts["pool"],
            stride=ts["stride"],
            n_spat=FIXED_CONFIG["n_spat"],
            use_film=False,
        ).to(device)

        optimizer = optim.Adam(model.parameters(), lr=LR_SHARED, weight_decay=WEIGHT_DECAY_SHARED)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
        best_acc, best_loss, best_sd = -1.0, float("inf"), None

        for _ in range(opts.epochs):
            model.train()
            for eeg, labels in tr_l:
                eeg, labels = eeg.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(eeg), labels)
                loss.backward()
                optimizer.step()

            model.eval()
            v_loss, v_corr, v_cnt = 0.0, 0, 0
            with torch.no_grad():
                for eeg, labels in va_l:
                    eeg, labels = eeg.to(device), labels.to(device)
                    out = model(eeg)
                    v_loss += criterion(out, labels).item()
                    v_corr += int((out.argmax(1) == labels).sum().item())
                    v_cnt += int(labels.size(0))
            v_loss /= max(len(va_l), 1)
            v_acc = 100.0 * v_corr / max(v_cnt, 1)
            scheduler.step(v_loss)
            if v_acc > best_acc or (v_acc == best_acc and v_loss < best_loss):
                best_acc, best_loss = v_acc, v_loss
                best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if best_sd is not None:
            model.load_state_dict(best_sd)
        model.eval()

        for split_loader, target_dict in [(va_l, local_val_eval), (te_l, local_test_eval)]:
            lg_list, lb_list = [], []
            corr, cnt = 0, 0
            with torch.no_grad():
                for eeg, labels in split_loader:
                    out = model(eeg.to(device)).cpu()
                    corr += int((out.argmax(1) == labels).sum().item())
                    cnt += int(labels.size(0))
                    lg_list.append(out)
                    lb_list.append(labels)
            target_dict[s] = dict(
                loss=0.0,
                accuracy=100.0 * corr / max(cnt, 1),
                logits=torch.cat(lg_list, dim=0),
                labels=torch.cat(lb_list, dim=0),
            )
        local_priv_sum[s] = dict(
            adapter_fro_norm=0.0, adapter_rank=0, latency_offset_ms=0.0,
            active_channels_gt_0p1=-1, mean_channel_gate=1.0,
        )
        del model

    wall_sec = time.perf_counter() - t0
    payload = dict(
        owned_subjects=owned_subjects,
        val_eval=local_val_eval,
        test_eval=local_test_eval,
        priv_summaries=local_priv_sum,
    )
    if world_size > 1 and dist.is_initialized():
        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, payload)
    else:
        gathered = [payload]

    merged_val, merged_test, merged_priv = {}, {}, {}
    for item in gathered:
        for s in item["owned_subjects"]:
            merged_val[s] = item["val_eval"][s]
            merged_test[s] = item["test_eval"][s]
            merged_priv[s] = item["priv_summaries"][s]

    mean_val = float(np.mean([merged_val[s]["accuracy"] for s in all_subjects]))
    telemetry = dict(
        fold=fold + 1, window_ms=window_ms, world_size=world_size,
        comm_mode="none_single_subject", batching_mode="independent_subjects",
        epochs=opts.epochs, best_epoch=opts.epochs,
        best_global_val_acc_8class=round(mean_val, 4),
        wall_sec=round(wall_sec, 4), train_compute_comm_sec=round(wall_sec, 4),
        val_eval_sec=0.0, samples_per_sec_global=0.0, epochs_per_sec=0.0,
        num_allreduce_calls=0, bytes_per_allreduce_step=0, total_allreduce_mb=0.0,
        full_model_equiv_allreduce_mb=0.0, saved_allreduce_mb=0.0,
        rank_locality_verified_all_ranks=True, peak_vram_mib=0.0,
        shared_params=0, private_params_per_subject=0, total_private_params=0,
        total_model_params=0, allreduce_bytes_private_excluded=0,
        allreduce_bytes_full_model=0, saved_bytes_per_step=0, comm_reduction_pct=0.0,
    )
    return dict(
        val_eval=merged_val, test_eval=merged_test, priv_summaries=merged_priv,
        shared_state=None, priv_states=None,
        film_z={s: np.zeros(2, dtype=np.float32) for s in all_subjects},
        history=[], telemetry=telemetry,
    )


# ===========================================================================
# OPTIONAL PAIRWISE BINARY FINE-TUNING FROM STAGE 4 BACKBONE + PRIVATE PARTS
# ===========================================================================
def run_pair_finetuning_for_fold_window(
    fold, window_ms, tw_idx, all_subjects, owned_subjects,
    subj_data, stage4_res, preset, opts, world_size, device
):
    """Fine-tune 28 binary pair models initialized from Stage 4 shared + private parts."""
    ts = TEMPORAL_SCALES["fast"]
    film_dim = 3 if preset["theta"] else 2
    criterion = nn.CrossEntropyLoss()

    backbone_8_sd = stage4_res["shared_state"]
    priv_states = stage4_res["priv_states"] or {}
    film_z = stage4_res["film_z"]

    local_pairs = {s: {} for s in owned_subjects}
    for s in owned_subjects:
        Xtr8, ytr8 = subj_data[s]["Xtr"], subj_data[s]["ytr"]
        Xva8, yva8 = subj_data[s]["Xva"], subj_data[s]["yva"]
        Xte8, yte8 = subj_data[s]["Xte"], subj_data[s]["yte"]
        n_ch, n_t = Xtr8.shape[1], Xtr8.shape[2]

        # Build frozen private module from Stage 4 checkpoint for this subject
        pm = SubjectPrivateModule(
            n_spat=FIXED_CONFIG["n_spat"], n_channels=n_ch, fs=ts["fs"],
            use_adapter=preset["adapter"], adapter_rank=opts.adapter_rank,
            use_offset=preset["offset"], max_shift_ms=opts.max_offset_ms,
            use_sparsity=preset["sparsity"],
        ).to(device)
        if s in priv_states and priv_states[s] is not None:
            pm.load_state_dict({k: v.to(device) for k, v in priv_states[s].items()})
        pm.eval()
        for p in pm.parameters():
            p.requires_grad_(False)

        fvec = torch.tensor(film_z[s], dtype=torch.float32, device=device)

        aug_seed = int(SEED + opts.repeat * 10000 + s + fold + tw_idx * 100)
        run_seed = int(SEED + opts.repeat * 10000 + s * 1000 + fold * 100 + tw_idx)

        pairs_iter = ALL_PAIRS[:3] if SMOKE else ALL_PAIRS
        for a, b in pairs_iter:
            pname = f"{JOINT_NAMES[a]}/{JOINT_NAMES[b]}"
            m_tr = (ytr8 == a) | (ytr8 == b)
            m_va = (yva8 == a) | (yva8 == b)
            m_te = (yte8 == a) | (yte8 == b)

            yb_tr = np.where(ytr8[m_tr] == b, 1, 0)
            yb_va = np.where(yva8[m_va] == b, 1, 0)
            yb_te = np.where(yte8[m_te] == b, 1, 0)

            tr_l, va_l, te_l = build_subject_loaders(
                Xtr8[m_tr], yb_tr, Xva8[m_va], yb_va, Xte8[m_te], yb_te,
                aug_seed=aug_seed, loader_seed=run_seed,
            )
            set_all_seeds(run_seed)
            m2 = SharedShallowBackbone(
                n_channels=n_ch, n_timepoints=n_t, n_classes=2,
                kernel=ts["kernel"], pool=ts["pool"], stride=ts["stride"],
                n_spat=FIXED_CONFIG["n_spat"], use_film=preset["film"], film_dim=film_dim,
            ).to(device)
            if backbone_8_sd is not None:
                compat = {
                    k: v.to(device) for k, v in backbone_8_sd.items()
                    if not k.startswith("classifier.")
                }
                m2.load_state_dict(compat, strict=False)
                if m2.film_hyper is not None:
                    for p in m2.film_hyper.parameters():
                        p.requires_grad_(False)

            opt2 = optim.Adam(
                [p for p in m2.parameters() if p.requires_grad],
                lr=LR_SHARED, weight_decay=WEIGHT_DECAY_SHARED,
            )
            sched2 = optim.lr_scheduler.ReduceLROnPlateau(opt2, mode="min", factor=0.5, patience=5)
            best_acc, best_loss, best_sd = -1.0, float("inf"), None

            for _ in range(opts.epochs):
                m2.train()
                for eeg, labels in tr_l:
                    eeg, labels = eeg.to(device), labels.to(device)
                    opt2.zero_grad(set_to_none=True)
                    loss = criterion(m2(eeg, private_mod=pm, film_vec=fvec), labels)
                    loss.backward()
                    opt2.step()

                m2.eval()
                vl, vc, vn = 0.0, 0, 0
                with torch.no_grad():
                    for eeg, labels in va_l:
                        eeg, labels = eeg.to(device), labels.to(device)
                        out = m2(eeg, private_mod=pm, film_vec=fvec)
                        vl += criterion(out, labels).item()
                        vc += int((out.argmax(1) == labels).sum().item())
                        vn += int(labels.size(0))
                vl /= max(len(va_l), 1)
                va = 100.0 * vc / max(vn, 1)
                sched2.step(vl)
                if va > best_acc or (va == best_acc and vl < best_loss):
                    best_acc, best_loss = va, vl
                    best_sd = {k: v.detach().clone() for k, v in m2.state_dict().items()}

            if best_sd is not None:
                m2.load_state_dict(best_sd)
            m2.eval()

            va_lg, te_lg = [], []
            with torch.no_grad():
                for eeg, _ in va_l:
                    va_lg.append(m2(eeg.to(device), private_mod=pm, film_vec=fvec).cpu())
                for eeg, _ in te_l:
                    te_lg.append(m2(eeg.to(device), private_mod=pm, film_vec=fvec).cpu())
            va_lg = torch.cat(va_lg, dim=0)
            te_lg = torch.cat(te_lg, dim=0)
            te_lb = torch.from_numpy(yb_te).long()
            va_lb = torch.from_numpy(yb_va).long()
            n_corr = int((te_lg.argmax(1) == te_lb).sum().item())

            local_pairs[s][pname] = dict(
                accuracy=float(100.0 * n_corr / max(len(te_lb), 1)),
                val_accuracy=float(best_acc),
                n_correct=n_corr,
                n_test=int(len(te_lb)),
                val_logits=va_lg,
                val_labels=va_lb,
                test_logits=te_lg,
                test_labels=te_lb,
            )
            del m2

    if world_size > 1 and dist.is_initialized():
        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, local_pairs)
    else:
        gathered = [local_pairs]

    merged = {}
    for item in gathered:
        merged.update(item)
    return merged


# ===========================================================================
# AGGREGATION & EXPORT ON RANK 0
# ===========================================================================
def sign_flip_p(d):
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n == 0:
        return float("nan")
    obs = abs(d.mean())
    if n <= 20:
        signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    else:
        signs = np.random.RandomState(0).choice([-1, 1], size=(100000, n))
    return float((np.abs((signs * d).mean(axis=1)) >= obs - 1e-12).mean())


def write_pairwise_package(out_dir, pair_fold_rows, pair_casc_rows, baseline_root):
    """Write pairwise CSVs in the exact run_personalized.py schema + baseline delta."""
    os.makedirs(out_dir, exist_ok=True)
    df_fold = pd.DataFrame(pair_fold_rows)
    g = df_fold.groupby(["pair", "subject", "window_ms"], as_index=False)[["n_correct", "n_test"]].sum()
    g["accuracy"] = 100.0 * g["n_correct"] / g["n_test"]
    df_subj = g[["pair", "subject", "window_ms", "accuracy", "n_test"]]
    df_casc = pd.DataFrame(pair_casc_rows)

    df_fold.to_csv(os.path.join(out_dir, "per_fold.csv"), index=False)
    df_subj.to_csv(os.path.join(out_dir, "all_pairs_per_subject.csv"), index=False)
    df_casc.to_csv(os.path.join(out_dir, "cascade.csv"), index=False)
    (
        df_subj.groupby(["pair", "window_ms"])["accuracy"]
        .mean()
        .unstack("window_ms")
        .to_csv(os.path.join(out_dir, "pair_x_window_mean.csv"))
    )

    base_files = glob.glob(os.path.join(baseline_root, "*", "per_subject.csv"))
    if base_files:
        base = pd.concat([pd.read_csv(f) for f in base_files], ignore_index=True)
        m = df_subj.merge(base, on=["pair", "subject", "window_ms"], suffixes=("_new", "_base"))
        if len(m) > 0:
            m["delta"] = m["accuracy_new"] - m["accuracy_base"]
            m.to_csv(os.path.join(out_dir, "vs_baseline_cells.csv"), index=False)
            rows = []
            for ms, gm in m.groupby("window_ms"):
                per_subj = gm.groupby("subject")[["accuracy_base", "accuracy_new"]].mean()
                d = (per_subj.accuracy_new - per_subj.accuracy_base).values
                per_pair = gm.groupby("pair")["delta"].mean()
                rows.append(
                    dict(
                        window_ms=int(ms),
                        baseline=float(per_subj.accuracy_base.mean()),
                        this_arm=float(per_subj.accuracy_new.mean()),
                        delta_pp=float(d.mean()),
                        subjects_better=f"{int((d > 0).sum())}/{len(d)}",
                        pairs_better=f"{int((per_pair > 0).sum())}/{len(per_pair)}",
                        p_value=sign_flip_p(d),
                        max_abs_cell_diff=float(gm.delta.abs().max()),
                    )
                )
            pd.DataFrame(rows).to_csv(os.path.join(out_dir, "vs_baseline_summary.csv"), index=False)


def aggregate_and_save_all(out_dir, all_subjects, folds_run, windows_run, baseline_root, has_finetune):
    """Merge saved fold pickles/JSONs on Rank 0 into full 8-class, 4-class, and 28-pair tables."""
    ckpt_dir = os.path.join(out_dir, "folds")
    loaded = {}
    for f in folds_run:
        p = os.path.join(ckpt_dir, f"fold_{f}.pt")
        if not os.path.exists(p):
            return False
        loaded[f] = torch.load(p, map_location="cpu", weights_only=False)

    rows_8_fold, rows_4_fold = [], []
    casc_8_rows, casc_4_rows = [], []
    pair_marg_fold, pair_marg_casc = [], []
    pair_ft_fold, pair_ft_casc = [], []
    priv_rows, hist_rows, telem_rows = [], [], []

    cm8_by_win = {ms: np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64) for ms in windows_run}
    cm4_by_win = {ms: np.zeros((N_JOINTS, N_JOINTS), dtype=np.int64) for ms in windows_run}

    pairs_iter = ALL_PAIRS[:3] if SMOKE else ALL_PAIRS

    for f in folds_run:
        fdata = loaded[f]
        raw_scalars = fdata["raw_film_scalars"]
        z_scalars = fdata["used_film_scalars"]
        perm_map = fdata["film_source_subject"]

        for ms in windows_run:
            wres = fdata["windows"][ms]
            telem_rows.append(wres["telemetry"])
            hist_rows.extend(wres["history"])

            for s in all_subjects:
                ve = wres["val_eval"][s]
                te = wres["test_eval"][s]
                ps = wres["priv_summaries"][s]

                te_lg8, te_lb8 = te["logits"], te["labels"]
                va_lg8, va_lb8 = ve["logits"], ve["labels"]

                # 1. 8-class metrics & confusion matrix
                preds8 = te_lg8.argmax(1)
                n_corr8 = int((preds8 == te_lb8).sum().item())
                n_te8 = int(len(te_lb8))
                for yt, yp in zip(te_lb8.numpy(), preds8.numpy()):
                    cm8_by_win[ms][int(yt), int(yp)] += 1

                rows_8_fold.append(
                    dict(
                        subject=s, fold=f + 1, window_ms=ms,
                        val_accuracy=float(ve["accuracy"]),
                        accuracy=float(100.0 * n_corr8 / max(n_te8, 1)),
                        n_correct=n_corr8, n_test=n_te8,
                    )
                )

                # 2. 4-class joint-level metrics & confusion matrix
                te_lp4 = logits_8_to_joint4_logprobs(te_lg8)
                va_lp4 = logits_8_to_joint4_logprobs(va_lg8)
                te_lb4 = torch.from_numpy(CLASS8_TO_JOINT4[te_lb8.numpy()]).long()
                va_lb4 = torch.from_numpy(CLASS8_TO_JOINT4[va_lb8.numpy()]).long()
                preds4 = te_lp4.argmax(1)
                n_corr4 = int((preds4 == te_lb4).sum().item())
                val_corr4 = int((va_lp4.argmax(1) == va_lb4).sum().item())
                for yt, yp in zip(te_lb4.numpy(), preds4.numpy()):
                    cm4_by_win[ms][int(yt), int(yp)] += 1

                rows_4_fold.append(
                    dict(
                        subject=s, fold=f + 1, window_ms=ms,
                        val_accuracy=float(100.0 * val_corr4 / max(len(va_lb4), 1)),
                        accuracy=float(100.0 * n_corr4 / max(len(te_lb4), 1)),
                        n_correct=n_corr4, n_test=int(len(te_lb4)),
                    )
                )

                # 3. Learned private parameter summary + FiLM scalars
                raw_v = raw_scalars[s]
                used_v = z_scalars[s]
                priv_rows.append(
                    dict(
                        subject=s, fold=f + 1, window_ms=ms,
                        film_source_subject=int(perm_map[s]),
                        raw_slow_snr=float(raw_v[0]),
                        raw_ipsi_contra=float(raw_v[1]),
                        raw_fm_theta=float(raw_v[2]) if len(raw_v) > 2 else float("nan"),
                        z_slow_snr=float(used_v[0]),
                        z_ipsi_contra=float(used_v[1]),
                        z_fm_theta=float(used_v[2]) if len(used_v) > 2 else float("nan"),
                        **ps,
                    )
                )

                # 4. 28-pair marginal readout from joint 8-class logits
                y_va_np = va_lb8.numpy()
                y_te_np = te_lb8.numpy()
                for a, b in pairs_iter:
                    pname = f"{JOINT_NAMES[a]}/{JOINT_NAMES[b]}"
                    m_va = (y_va_np == a) | (y_va_np == b)
                    m_te = (y_te_np == a) | (y_te_np == b)
                    va_sub = va_lg8[m_va][:, [a, b]]
                    te_sub = te_lg8[m_te][:, [a, b]]
                    yb_va = torch.from_numpy(np.where(y_va_np[m_va] == b, 1, 0)).long()
                    yb_te = torch.from_numpy(np.where(y_te_np[m_te] == b, 1, 0)).long()
                    nc_p = int((te_sub.argmax(1) == yb_te).sum().item())
                    vc_p = int((va_sub.argmax(1) == yb_va).sum().item())
                    pair_marg_fold.append(
                        dict(
                            pair=pname, subject=s, window_ms=ms, fold=f + 1,
                            accuracy=float(100.0 * nc_p / max(len(yb_te), 1)),
                            val_accuracy=float(100.0 * vc_p / max(len(yb_va), 1)),
                            n_correct=nc_p, n_test=int(len(yb_te)),
                        )
                    )

                # 5. Optional binary pair fine-tuning readout
                if has_finetune and "pair_finetune" in wres and wres["pair_finetune"] is not None:
                    for pname, pf in wres["pair_finetune"][s].items():
                        pair_ft_fold.append(
                            dict(
                                pair=pname, subject=s, window_ms=ms, fold=f + 1,
                                accuracy=pf["accuracy"], val_accuracy=pf["val_accuracy"],
                                n_correct=pf["n_correct"], n_test=pf["n_test"],
                            )
                        )

        # Cascades across windows for each subject in fold f
        for s in all_subjects:
            val_lg8_w = {ms: fdata["windows"][ms]["val_eval"][s]["logits"] for ms in windows_run}
            te_lg8_w = {ms: fdata["windows"][ms]["test_eval"][s]["logits"] for ms in windows_run}
            va_lb8 = fdata["windows"][windows_run[0]]["val_eval"][s]["labels"]
            te_lb8 = fdata["windows"][windows_run[0]]["test_eval"][s]["labels"]

            c8 = cascade_eval(val_lg8_w, va_lb8, te_lg8_w, te_lb8, n_classes=N_CLASSES, windows=windows_run)
            casc_8_rows.append(
                dict(
                    subject=s, fold=f + 1,
                    n_correct=c8["n_correct"],
                    n_correct_no_exit=c8["n_correct_no_exit"],
                    n_test=c8["n_test"],
                    mean_decision_ms=c8["mean_decision_ms"],
                    tau=c8["tau"],
                )
            )

            val_lp4_w = {ms: logits_8_to_joint4_logprobs(val_lg8_w[ms]) for ms in windows_run}
            te_lp4_w = {ms: logits_8_to_joint4_logprobs(te_lg8_w[ms]) for ms in windows_run}
            va_lb4 = torch.from_numpy(CLASS8_TO_JOINT4[va_lb8.numpy()]).long()
            te_lb4 = torch.from_numpy(CLASS8_TO_JOINT4[te_lb8.numpy()]).long()
            c4 = cascade_eval(val_lp4_w, va_lb4, te_lp4_w, te_lb4, n_classes=N_JOINTS, windows=windows_run)
            casc_4_rows.append(
                dict(
                    subject=s, fold=f + 1,
                    n_correct=c4["n_correct"],
                    n_correct_no_exit=c4["n_correct_no_exit"],
                    n_test=c4["n_test"],
                    mean_decision_ms=c4["mean_decision_ms"],
                    tau=c4["tau"],
                )
            )

            # Pairwise marginal cascades
            y_va_np = va_lb8.numpy()
            y_te_np = te_lb8.numpy()
            for a, b in pairs_iter:
                pname = f"{JOINT_NAMES[a]}/{JOINT_NAMES[b]}"
                m_va = (y_va_np == a) | (y_va_np == b)
                m_te = (y_te_np == a) | (y_te_np == b)
                yb_va = torch.from_numpy(np.where(y_va_np[m_va] == b, 1, 0)).long()
                yb_te = torch.from_numpy(np.where(y_te_np[m_te] == b, 1, 0)).long()
                vp = {ms: val_lg8_w[ms][m_va][:, [a, b]] for ms in windows_run}
                tp = {ms: te_lg8_w[ms][m_te][:, [a, b]] for ms in windows_run}
                cp = cascade_eval(vp, yb_va, tp, yb_te, n_classes=2, windows=windows_run)
                pair_marg_casc.append(
                    dict(
                        pair=pname, subject=s, fold=f + 1,
                        n_correct=cp["n_correct"],
                        n_correct_no_exit=cp["n_correct_no_exit"],
                        n_test=cp["n_test"],
                        mean_decision_ms=cp["mean_decision_ms"],
                        tau=cp["tau"],
                    )
                )

            if has_finetune and all("pair_finetune" in fdata["windows"][ms] and fdata["windows"][ms]["pair_finetune"] is not None for ms in windows_run):
                for a, b in pairs_iter:
                    pname = f"{JOINT_NAMES[a]}/{JOINT_NAMES[b]}"
                    vp = {ms: fdata["windows"][ms]["pair_finetune"][s][pname]["val_logits"] for ms in windows_run}
                    tp = {ms: fdata["windows"][ms]["pair_finetune"][s][pname]["test_logits"] for ms in windows_run}
                    yb_va = fdata["windows"][windows_run[0]]["pair_finetune"][s][pname]["val_labels"]
                    yb_te = fdata["windows"][windows_run[0]]["pair_finetune"][s][pname]["test_labels"]
                    cp_ft = cascade_eval(vp, yb_va, tp, yb_te, n_classes=2, windows=windows_run)
                    pair_ft_casc.append(
                        dict(
                            pair=pname, subject=s, fold=f + 1,
                            n_correct=cp_ft["n_correct"],
                            n_correct_no_exit=cp_ft["n_correct_no_exit"],
                            n_test=cp_ft["n_test"],
                            mean_decision_ms=cp_ft["mean_decision_ms"],
                            tau=cp_ft["tau"],
                        )
                    )

    # Save 8-class and 4-class tables
    df8_fold = pd.DataFrame(rows_8_fold)
    df8_subj = df8_fold.groupby(["subject", "window_ms"], as_index=False).agg(
        n_correct=("n_correct", "sum"),
        n_test=("n_test", "sum"),
        val_accuracy=("val_accuracy", "mean"),
    )
    df8_subj["accuracy"] = 100.0 * df8_subj["n_correct"] / df8_subj["n_test"]
    df8_subj["val_minus_test_gap_pp"] = df8_subj["val_accuracy"] - df8_subj["accuracy"]
    df8_fold.to_csv(os.path.join(out_dir, "task_8class_per_fold.csv"), index=False)
    df8_subj.to_csv(os.path.join(out_dir, "task_8class_per_subject.csv"), index=False)
    pd.DataFrame(casc_8_rows).to_csv(os.path.join(out_dir, "cascade_8class.csv"), index=False)

    df4_fold = pd.DataFrame(rows_4_fold)
    df4_subj = df4_fold.groupby(["subject", "window_ms"], as_index=False).agg(
        n_correct=("n_correct", "sum"),
        n_test=("n_test", "sum"),
        val_accuracy=("val_accuracy", "mean"),
    )
    df4_subj["accuracy"] = 100.0 * df4_subj["n_correct"] / df4_subj["n_test"]
    df4_fold.to_csv(os.path.join(out_dir, "task_4joint_per_fold.csv"), index=False)
    df4_subj.to_csv(os.path.join(out_dir, "task_4joint_per_subject.csv"), index=False)
    pd.DataFrame(casc_4_rows).to_csv(os.path.join(out_dir, "cascade_4joint.csv"), index=False)

    # Save confusion matrices
    cm_dir = os.path.join(out_dir, "confusion_matrices")
    os.makedirs(cm_dir, exist_ok=True)
    cls8_labels = [JOINT_NAMES[i] for i in range(N_CLASSES)]
    cls4_labels = [JOINT_GROUP_NAMES[i] for i in range(N_JOINTS)]
    for ms in windows_run:
        pd.DataFrame(cm8_by_win[ms], index=cls8_labels, columns=cls8_labels).to_csv(
            os.path.join(cm_dir, f"confusion_8class_{ms}ms.csv")
        )
        pd.DataFrame(cm4_by_win[ms], index=cls4_labels, columns=cls4_labels).to_csv(
            os.path.join(cm_dir, f"confusion_4joint_{ms}ms.csv")
        )

    # Save pairwise marginal package at root of out_dir (compatible with run_personalized.py!)
    write_pairwise_package(out_dir, pair_marg_fold, pair_marg_casc, baseline_root)

    # Save optional pair-finetuned package in out_dir/pair_finetuned/
    if pair_ft_fold:
        write_pairwise_package(
            os.path.join(out_dir, "pair_finetuned"),
            pair_ft_fold,
            pair_ft_casc,
            baseline_root,
        )

    # Save private interpretability, convergence history, and DDP telemetry
    pd.DataFrame(priv_rows).to_csv(os.path.join(out_dir, "learned_private_params.csv"), index=False)
    if hist_rows:
        pd.DataFrame(hist_rows).to_csv(os.path.join(out_dir, "convergence_history.csv"), index=False)
    df_telem = pd.DataFrame(telem_rows)
    df_telem.to_csv(os.path.join(out_dir, "ddp_telemetry.csv"), index=False)
    with open(os.path.join(out_dir, "ddp_telemetry_summary.json"), "w") as fh:
        json.dump(
            dict(
                total_wall_sec=round(float(df_telem["wall_sec"].sum()), 3),
                mean_samples_per_sec=round(float(df_telem["samples_per_sec_global"].mean()), 2),
                total_allreduce_calls=int(df_telem["num_allreduce_calls"].sum()),
                total_allreduce_mb=round(float(df_telem["total_allreduce_mb"].sum()), 4),
                full_model_equiv_allreduce_mb=round(float(df_telem["full_model_equiv_allreduce_mb"].sum()), 4),
                saved_allreduce_mb=round(float(df_telem["saved_allreduce_mb"].sum()), 4),
                comm_reduction_pct=float(df_telem["comm_reduction_pct"].iloc[0]),
                rank_locality_verified=bool(df_telem["rank_locality_verified_all_ranks"].all()),
                peak_vram_mib=float(df_telem["peak_vram_mib"].max()),
            ),
            fh,
            indent=2,
        )
    return True


# ===========================================================================
# MAIN ENTRY POINT
# ===========================================================================
def resolve_output_dir(opts):
    repo_root = os.path.dirname(SCRIPT_DIR)
    base_out = opts.out_root or os.path.join(repo_root, "results", "stage4")
    tag = opts.run_tag or opts.variant
    if opts.repeat > 0 and not opts.run_tag:
        tag = f"{tag}_rep{opts.repeat}"
    if SMOKE:
        tag = f"{tag}_SMOKE"
    return os.path.join(base_out, tag)


def parse_args():
    ap = argparse.ArgumentParser(description="Stage 4 Distributed DDP Personalization Runner")
    ap.add_argument(
        "--variant",
        choices=list(VARIANT_PRESETS.keys()),
        default="full",
        help="Model arm / ablation / control preset to run.",
    )
    ap.add_argument("--run-tag", type=str, default="", help="Custom output folder name under --out-root.")
    ap.add_argument("--out-root", type=str, default="", help="Root directory for Stage 4 outputs.")
    ap.add_argument("--data-root", type=str, default="", help="Override MI_DRIVE_ROOT path to Data/.")
    ap.add_argument("--stage2-configs", type=str, default="", help="Optional path to Stage 2 configs.csv.")
    ap.add_argument("--adapter-rank", type=int, default=8, help="Low-rank spatial adapter rank (1..16).")
    ap.add_argument("--max-offset-ms", type=float, default=200.0, help="Latency offset bound in ms.")
    ap.add_argument("--sparsity-l1", type=float, default=1e-3, help="L1 weight for optional channel sparsity.")
    ap.add_argument("--epochs", type=int, default=MAX_EPOCHS, help="Training epochs per (fold, window).")
    ap.add_argument("--repeat", type=int, default=0, help="Outer CV repeat index (0 matches seed-42 folds; 1, 2 for 3-repeat).")
    ap.add_argument("--folds", type=str, default="0,1,2,3,4", help="Comma-separated outer folds (0..4) to run.")
    ap.add_argument("--windows", type=str, default="800,1500,3000,4000", help="Comma-separated windows (ms) to run.")
    ap.add_argument(
        "--comm-mode",
        choices=["private_excluded", "full_allreduce"],
        default="private_excluded",
        help="Federated personalization (exclude private grads) vs. full-model DDP benchmark.",
    )
    ap.add_argument(
        "--batching-mode",
        choices=["sync_all_subjects", "round_robin_shard"],
        default="sync_all_subjects",
        help="Microbatch-synced global steps (W-invariant) vs. per-rank subject-sharded steps.",
    )
    ap.add_argument("--time-shift-aug-ms", type=float, default=0.0, help="Optional +-ms random time-shift augmentation.")
    ap.add_argument("--pair-finetune", action="store_true", help="Also fine-tune 28 binary pair models from Stage 4 checkpoints.")
    ap.add_argument("--backend", choices=["", "nccl", "gloo"], default="", help="Optional dist backend override.")
    ap.add_argument("--force", action="store_true", help="Overwrite existing fold checkpoints.")
    return ap.parse_args()


def main():
    opts = parse_args()
    preset = VARIANT_PRESETS[opts.variant]
    rank, world_size, local_rank, device, gpu_name = init_distributed(opts.backend or None)

    try:
        repo_root = os.path.dirname(SCRIPT_DIR)
        drive_root = (
            opts.data_root
            or os.environ.get("MI_DRIVE_ROOT")
            or os.path.join(repo_root, "Data")
        )
        band_roots = get_band_roots(drive_root)
        baseline_root = os.path.join(drive_root, "mi_cmp_baseline")

        default_s2 = os.path.join(repo_root, "results", "personalized", "mi_cmp_personalized", "configs.csv")
        s2_table = load_stage2_configs(opts.stage2_configs or default_s2)

        out_dir = resolve_output_dir(opts)
        ckpt_dir = os.path.join(out_dir, "folds")
        if is_main(rank):
            os.makedirs(ckpt_dir, exist_ok=True)
        if world_size > 1 and dist.is_initialized():
            dist.barrier()

        bands_needed = ["4-40", "0.5-3"] if (preset["film"] or preset["mode"] == "joint") else ["4-40"]
        all_subjects = sorted(list_subjects(band_roots["4-40"]))
        if not all_subjects:
            raise FileNotFoundError(f"No subject .npz files found under {band_roots['4-40']}")
        if world_size > len(all_subjects):
            raise ValueError(
                f"world_size ({world_size}) cannot exceed number of subjects ({len(all_subjects)})."
            )

        if is_main(rank):
            ch_names = verify_and_get_channel_names(band_roots, all_subjects, bands_needed)
        else:
            ch_names = None
        if world_size > 1 and dist.is_initialized():
            ch_bcast = [ch_names]
            dist.broadcast_object_list(ch_bcast, src=0)
            ch_names = ch_bcast[0]
        owned_subjects = all_subjects[rank::world_size]

        folds_run = [int(x) for x in opts.folds.split(",") if x.strip() != ""]
        windows_run = [int(x) for x in opts.windows.split(",") if x.strip() != ""]

        rprint(rank, "=" * 78)
        rprint(
            rank,
            f"STAGE 4 RUNNER | variant={opts.variant} | world_size={world_size} | "
            f"comm={opts.comm_mode} | batch={opts.batching_mode} | device={device} ({gpu_name})",
        )
        rprint(rank, f"Data root : {drive_root}")
        rprint(rank, f"Output dir: {out_dir}")
        rprint(rank, f"Subjects  : {len(all_subjects)} total | Rank 0 owns {owned_subjects}")
        rprint(rank, f"Folds     : {folds_run} | Windows: {windows_run} ms | Epochs: {opts.epochs}")
        rprint(rank, "=" * 78)

        # Load raw bands ONLY for subjects needed on this rank (+ all 18 raw FiLM scalars on Rank 0 or local)
        # Note: computing raw FiLM scalars on owned_subjects locally and all_gathering 2-3 floats/subj
        # avoids loading all 18 subjects' 0.5-3 Hz arrays on every rank!
        pending_folds = [
            f for f in folds_run
            if opts.force or not os.path.exists(os.path.join(ckpt_dir, f"fold_{f}.pt"))
        ]

        local_raw_440 = {}
        local_raw_slow = {}
        local_labels = {}
        if pending_folds:
            for s in owned_subjects:
                X440, y8, _ = read_band_npz(band_roots, s, "4-40")
                local_raw_440[s] = X440
                local_labels[s] = y8
                if preset["film"]:
                    Xslow, _, _ = read_band_npz(band_roots, s, "0.5-3")
                    local_raw_slow[s] = Xslow

        repeat_offset = int(opts.repeat * 1000)

        for fold in folds_run:
            fold_ckpt = os.path.join(ckpt_dir, f"fold_{fold}.pt")
            if os.path.exists(fold_ckpt) and not opts.force:
                rprint(rank, f"[Fold {fold + 1}/{N_FOLDS}] checkpoint exists ({fold_ckpt}), skipping.")
                continue

            t_fold0 = time.perf_counter()
            splits_local = {
                s: subject_splits(local_labels[s], s, N_FOLDS, repeat_offset=repeat_offset)[fold]
                for s in owned_subjects
            }

            # 1. Compute unlabeled physiological FiLM scalars on owned subjects (tr8 ONLY!)
            local_film_raw = {}
            for s in owned_subjects:
                tr8, _, _ = splits_local[s]
                if preset["film"]:
                    local_film_raw[s] = compute_subject_raw_film_scalars(
                        local_raw_slow[s][tr8],
                        local_raw_440[s][tr8],
                        ch_names,
                        include_theta=preset["theta"],
                    )
                else:
                    local_film_raw[s] = np.zeros(3 if preset["theta"] else 2, dtype=np.float32)

            if world_size > 1 and dist.is_initialized():
                gathered_film = [None for _ in range(world_size)]
                dist.all_gather_object(gathered_film, local_film_raw)
                raw_film_all = {}
                for d_part in gathered_film:
                    raw_film_all.update(d_part)
            else:
                raw_film_all = dict(local_film_raw)

            z_film_all, _, _ = zscore_film_across_subjects(raw_film_all)

            if preset["shuffle_film"]:
                perm_map = derangement_permutation(all_subjects, seed=SEED + 900 + fold + opts.repeat * 50)
                used_film_all = {s: z_film_all[perm_map[s]].copy() for s in all_subjects}
            else:
                perm_map = {s: s for s in all_subjects}
                used_film_all = z_film_all

            # 2. Train & evaluate across each window in windows_run
            fold_windows_out = {}
            for tw_idx, ms in enumerate(WINDOWS_MS):
                if ms not in windows_run:
                    continue

                subj_win_data = {}
                for s in owned_subjects:
                    tr8, va8, te8 = splits_local[s]
                    cfg = s2_table.get((s, fold), FIXED_CONFIG)
                    # Note: if Stage 2 selected a different band for s, load it cleanly on demand
                    if cfg["band"] == "4-40":
                        Xb = local_raw_440[s]
                    elif cfg["band"] == "0.5-3" and s in local_raw_slow:
                        Xb = local_raw_slow[s]
                    else:
                        Xb, _, _ = read_band_npz(band_roots, s, cfg["band"])

                    Xtr, Xva, Xte = prepare_subject_fold_window(
                        Xb, ch_names, cfg, ms, tr8, va8, te8,
                        use_ea=preset["ea"], shared_temporal="fast",
                    )
                    y8 = local_labels[s]
                    subj_win_data[s] = dict(
                        Xtr=Xtr, ytr=y8[tr8],
                        Xva=Xva, yva=y8[va8],
                        Xte=Xte, yte=y8[te8],
                    )

                if preset["mode"] == "single":
                    wres = train_single_subject_fold_window(
                        fold, ms, tw_idx, all_subjects, owned_subjects,
                        subj_win_data, preset, opts, rank, world_size, device,
                    )
                else:
                    wres = train_joint_fold_window(
                        fold, ms, tw_idx, all_subjects, owned_subjects,
                        subj_win_data, used_film_all, preset, opts,
                        rank, world_size, device,
                    )

                if opts.pair_finetune and preset["mode"] == "joint":
                    wres["pair_finetune"] = run_pair_finetuning_for_fold_window(
                        fold, ms, tw_idx, all_subjects, owned_subjects,
                        subj_win_data, wres, preset, opts, world_size, device,
                    )
                else:
                    wres["pair_finetune"] = None

                mean_te8 = float(np.mean([wres["test_eval"][s]["accuracy"] for s in all_subjects]))
                tl = wres["telemetry"]
                rprint(
                    rank,
                    f"  [Fold {fold + 1}/{N_FOLDS} | {ms:4d} ms] "
                    f"8-class val={tl['best_global_val_acc_8class']:5.2f}% test={mean_te8:5.2f}% | "
                    f"allreduce={tl['total_allreduce_mb']:.2f} MB (saved {tl['saved_allreduce_mb']:.2f} MB) | "
                    f"rank_local_ok={tl['rank_locality_verified_all_ranks']} | {tl['wall_sec']:.1f}s",
                )
                fold_windows_out[ms] = wres
                del subj_win_data
                cleanup_memory()

            if is_main(rank):
                fold_payload = dict(
                    fold=fold,
                    variant=opts.variant,
                    repeat=opts.repeat,
                    raw_film_scalars=raw_film_all,
                    used_film_scalars=used_film_all,
                    film_source_subject=perm_map,
                    windows=fold_windows_out,
                )
                tmp_path = fold_ckpt + ".tmp"
                torch.save(fold_payload, tmp_path)
                os.replace(tmp_path, fold_ckpt)
                rprint(
                    rank,
                    f"[Fold {fold + 1}/{N_FOLDS}] saved checkpoint in {time.perf_counter() - t_fold0:.1f}s",
                )

            if world_size > 1 and dist.is_initialized():
                dist.barrier()

        # All GPU/DDP work is complete; tear down NCCL BEFORE Rank 0 runs CPU
        # CSV/cascade post-processing so Ranks 1..W-1 exit cleanly instead of
        # waiting in a 10-minute NCCL watchdog barrier.
        cleanup_distributed(sync=True)

        # Final Rank 0 aggregation into CSVs, cascades, confusion matrices, and baseline comparisons
        if is_main(rank):
            ok = aggregate_and_save_all(
                out_dir, all_subjects, folds_run, windows_run, baseline_root, opts.pair_finetune
            )
            if ok:
                df8 = pd.read_csv(os.path.join(out_dir, "task_8class_per_subject.csv"))
                df4 = pd.read_csv(os.path.join(out_dir, "task_4joint_per_subject.csv"))
                df2 = pd.read_csv(os.path.join(out_dir, "all_pairs_per_subject.csv"))
                c8 = pd.read_csv(os.path.join(out_dir, "cascade_8class.csv"))
                c2 = pd.read_csv(os.path.join(out_dir, "cascade.csv"))
                rprint(rank, "\n" + "=" * 78)
                rprint(rank, f"COMPLETED SUMMARY — {opts.variant} -> {out_dir}")
                rprint(rank, "8-class mean accuracy (%) by window:")
                rprint(rank, df8.groupby("window_ms")["accuracy"].mean().round(2).to_string())
                rprint(
                    rank,
                    f"8-class cascade: early-exit={100.0 * c8.n_correct.sum() / c8.n_test.sum():.2f}% "
                    f"@{c8.mean_decision_ms.mean():.0f} ms | "
                    f"full-4000ms={100.0 * c8.n_correct_no_exit.sum() / c8.n_test.sum():.2f}%",
                )
                rprint(rank, "\n4-class joint-level mean accuracy (%) by window:")
                rprint(rank, df4.groupby("window_ms")["accuracy"].mean().round(2).to_string())
                rprint(rank, "\n28-pair mean accuracy (%) by window:")
                rprint(rank, df2.groupby("window_ms")["accuracy"].mean().round(2).to_string())
                rprint(
                    rank,
                    f"28-pair cascade: early-exit={100.0 * c2.n_correct.sum() / c2.n_test.sum():.2f}% "
                    f"@{c2.mean_decision_ms.mean():.0f} ms | "
                    f"full-4000ms={100.0 * c2.n_correct_no_exit.sum() / c2.n_test.sum():.2f}%",
                )
                rprint(rank, "=" * 78)

    finally:
        cleanup_distributed(sync=False)


if __name__ == "__main__":
    main()
