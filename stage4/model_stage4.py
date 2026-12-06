"""
Stage 4 — Shared ShallowConvNet Backbone with Learned Per-Subject Private Parts.

Architecture (holding ShallowConvNet fixed so gains isolate learned adaptation):
  Shared across all 18 subjects (all-reduced in DDP):
    - conv_time   : Temporal convolution (1 -> F, kernel=(1, K))
    - conv_spat   : Spatial convolution (F -> F, kernel=(C, 1), bias=False)
    - bn          : BatchNorm2d(F)
    - classifier  : Shared Linear(n_feat, n_classes) head
    - film_hyper  : Shared physiological FiLM hypernetwork mapping unlabeled
                    z-scored subject scalars c_s -> (gamma_s, beta_s), zero-init
                    with no free bias so shuffled scalars strictly test conditioning.

  Private per subject (held rank-local on each subject's owning GPU, NEVER all-reduced):
    1. LowRankSpatialAdapter:
       Rank-r (r in 1..16) CP-factored additive tensor on conv_spat:
         Delta_W_s[o, i, c, 0] = sum_{k=1}^r U_s[o, k] * V_s[k, i] * P_s[k, c]
       Initialized with U_s = 0 so Delta_W_s == 0 at step 0.
    2. BoundedLatencyOffset:
       Continuous per-subject temporal shift delta_s = max_samples * tanh(theta_s)
       bounded to +-200 ms, applied before amplitude pooling (square -> avgpool)
       via a differentiable raised-cosine windowed-sinc filter (exact identity at
       theta_s = 0, smooth non-zero derivative at 0, 100% deterministic under
       torch.use_deterministic_algorithms(True) without grid_sample).
    3. SubjectChannelSparsity (optional):
       Soft per-subject channel-attention weights g_s >= 0 initialized to 1.0,
       penalized with L1 loss to induce smooth channel selection without search.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Square(nn.Module):
    def forward(self, x):
        return x * x


class SafeLog(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x):
        return torch.log(torch.clamp(x, min=self.eps))


def init_shallow_weights(m):
    """Exact weight initialization used in run_shallow_all.py & run_personalized.py."""
    if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear)):
        torch.nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            torch.nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
        torch.nn.init.ones_(m.weight)
        torch.nn.init.zeros_(m.bias)


class SharedShallowBackbone(nn.Module):
    """Shared ShallowConvNet backbone + shared classifier + shared FiLM hypernet."""

    def __init__(
        self,
        n_channels,
        n_timepoints,
        n_classes,
        kernel=25,
        pool=75,
        stride=15,
        n_spat=40,
        drop_prob=0.5,
        use_film=False,
        film_dim=2,
    ):
        super().__init__()
        self.n_channels = int(n_channels)
        self.n_timepoints = int(n_timepoints)
        self.n_classes = int(n_classes)
        self.n_spat = int(n_spat)
        self.use_film = bool(use_film)
        self.film_dim = int(film_dim)

        n_time = n_spat
        t_after = n_timepoints - kernel + 1
        if t_after < 4:
            raise ValueError(f"window too short: {n_timepoints} samples, kernel {kernel}")
        pool = int(min(pool, max(2, t_after // 2)))
        stride = int(max(1, min(stride, pool)))
        self.pool_size = pool
        self.stride_size = stride

        self.conv_time = nn.Conv2d(1, n_time, kernel_size=(1, kernel), bias=True)
        self.conv_spat = nn.Conv2d(n_time, n_spat, kernel_size=(n_channels, 1), bias=False)
        self.bn = nn.BatchNorm2d(n_spat, momentum=0.1, affine=True, eps=1e-5)
        self.square = Square()
        self.pool = nn.AvgPool2d(kernel_size=(1, pool), stride=(1, stride))
        self.safe_log = SafeLog()
        self.drop = nn.Dropout(p=drop_prob)
        self.film_hyper = None

        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_timepoints)
            n_feat = self._forward_with_private(dummy, private_mod=None, film_vec=None, return_features=True).shape[1]
        self.classifier = nn.Linear(n_feat, n_classes)

        self.apply(init_shallow_weights)

        # Zero-initialized bias-free FiLM hypernetwork (after apply so zero-init is kept!)
        if self.use_film:
            self.film_hyper = nn.Linear(self.film_dim, 2 * n_spat, bias=False)
            nn.init.zeros_(self.film_hyper.weight)

    def compute_film_gamma_beta(self, film_vec):
        """Map z-scored subject scalar vector (d,) -> (gamma, beta) of shape (1, F, 1, 1)."""
        gb = self.film_hyper(film_vec)  # (2*F,)
        gamma_raw, beta_raw = torch.chunk(gb, 2, dim=-1)
        # Smoothly bound scale modulation in (-0.5, +0.5) around 1.0 and shift in (-0.5, +0.5)
        gamma = 0.5 * torch.tanh(gamma_raw).view(1, self.n_spat, 1, 1)
        beta = 0.5 * torch.tanh(beta_raw).view(1, self.n_spat, 1, 1)
        return gamma, beta

    def _forward_with_private(self, x, private_mod=None, film_vec=None, return_features=False):
        if x.dim() == 3:
            x = x.unsqueeze(1)  # (B, 1, C, T)

        # Optional per-subject soft channel-attention gate
        if private_mod is not None and private_mod.channel_sparsity is not None:
            x = private_mod.channel_sparsity(x)

        # 1. Shared temporal convolution
        x = self.conv_time(x)  # (B, F, C, T')

        # 2. Shared spatial convolution + optional per-subject low-rank spatial adapter
        if private_mod is not None and private_mod.spatial_adapter is not None:
            w_eff = self.conv_spat.weight + private_mod.spatial_adapter.delta_weight()
            x = F.conv2d(x, w_eff, bias=None)
        else:
            x = self.conv_spat(x)  # (B, F, 1, T')

        # 3. Shared BatchNorm + optional FiLM conditioning
        x = self.bn(x)
        if self.use_film and self.film_hyper is not None and film_vec is not None:
            gamma, beta = self.compute_film_gamma_beta(film_vec)
            x = (1.0 + gamma) * x + beta

        # 4. Optional per-subject bounded +-200 ms latency offset BEFORE amplitude pooling
        if private_mod is not None and private_mod.latency_offset is not None:
            x = private_mod.latency_offset(x)

        # 5. Band-power / amplitude pooling + log + dropout + shared classifier
        x = self.square(x)
        x = self.pool(x)
        x = self.safe_log(x)
        x = self.drop(x)
        feats = torch.flatten(x, start_dim=1)
        if return_features:
            return feats
        return self.classifier(feats)

    def forward(self, x, private_mod=None, film_vec=None):
        return self._forward_with_private(x, private_mod=private_mod, film_vec=film_vec, return_features=False)


class LowRankSpatialAdapter(nn.Module):
    """Low-rank (rank 1-16) CP-factored additive adapter on conv_spat.weight.

    Delta_W[o, i, c, 0] = sum_{k=1}^r U[o, k] * V[k, i] * P[k, c]
    Zero-initializing U guarantees exact identity with the shared backbone at step 0.
    """

    def __init__(self, n_spat=40, n_channels=62, rank=8):
        super().__init__()
        if not (1 <= int(rank) <= 16):
            raise ValueError(f"Adapter rank must be in 1..16, got {rank}")
        self.n_spat = int(n_spat)
        self.n_channels = int(n_channels)
        self.rank = int(rank)

        scale = 1.0 / math.sqrt(self.rank * self.n_channels)
        self.U = nn.Parameter(torch.zeros(self.n_spat, self.rank))
        self.V = nn.Parameter(torch.randn(self.rank, self.n_spat) * scale)
        self.P = nn.Parameter(torch.randn(self.rank, self.n_channels) * scale)

    def delta_weight(self):
        # (o, k), (k, i), (k, c) -> (o, i, c, 1)
        dw = torch.einsum("ok,ki,kc->oic", self.U, self.V, self.P)
        return dw.unsqueeze(-1)


class BoundedLatencyOffset(nn.Module):
    """Learned continuous per-subject temporal shift bounded to +-max_shift_ms (+-200 ms).

    Uses a raised-cosine windowed-sinc fractional-delay filter applied via standard
    1D/2D convolution with replicate edge padding:
      - Exact identity at theta == 0 (sinc(0)=1, sinc(m)=0 for non-zero integers m).
      - Smooth, non-zero exact discrete-time derivative at theta == 0.
      - Strictly 100% deterministic under torch.use_deterministic_algorithms(True).
    """

    def __init__(self, fs=250, max_shift_ms=200.0, half_window=4):
        super().__init__()
        self.fs = float(fs)
        self.max_shift_ms = float(max_shift_ms)
        self.max_shift_samples = float(max_shift_ms * fs / 1000.0)
        self.half_window = int(half_window)
        self.radius = int(math.ceil(self.max_shift_samples)) + self.half_window
        self.theta = nn.Parameter(torch.zeros(1))
        m_grid = torch.arange(-self.radius, self.radius + 1, dtype=torch.float32)
        self.register_buffer("m_grid", m_grid)

    def shift_samples(self):
        return self.max_shift_samples * torch.tanh(self.theta[0])

    def shift_ms(self):
        return float((self.shift_samples() * 1000.0 / self.fs).detach().cpu().item())

    def kernel(self):
        delta = self.shift_samples()
        # Positive delta shifts signal later in time: y[t] = x[t - delta]
        # In cross-correlation F.conv2d, tap index m multiplies x[t + m - radius],
        # so tap offset from center is m_tap = -delta -> u = m_grid + delta.
        u = self.m_grid + delta
        W = float(self.half_window)
        inside = (torch.abs(u) < W).to(u.dtype)
        u_clamped = torch.clamp(u, -W, W)
        hann = 0.5 * (1.0 + torch.cos(math.pi * u_clamped / W)) * inside
        raw = torch.sinc(u) * hann
        norm = raw / (raw.sum() + 1e-12)
        return norm.view(1, 1, 1, -1)

    def forward(self, x):
        # x: (B, F, 1, T')
        b, f, _, t = x.shape
        r = self.radius
        z = x.reshape(b * f, 1, 1, t)
        # Replicate-pad using deterministic cat/expand (avoids non-deterministic pad backward)
        left = z[..., :1].expand(-1, -1, -1, r)
        right = z[..., -1:].expand(-1, -1, -1, r)
        z_pad = torch.cat([left, z, right], dim=-1)
        out = F.conv2d(z_pad, self.kernel())
        return out.reshape(b, f, 1, t)


class SubjectChannelSparsity(nn.Module):
    """Optional L1-penalized per-subject soft channel-attention weights."""

    def __init__(self, n_channels=62):
        super().__init__()
        self.n_channels = int(n_channels)
        self.weights = nn.Parameter(torch.ones(self.n_channels))

    def gate(self):
        return F.relu(self.weights)

    def l1_penalty(self):
        return self.gate().abs().mean()

    def forward(self, x):
        # x: (B, 1, C, T)
        g = self.gate().view(1, 1, self.n_channels, 1)
        return x * g


class SubjectPrivateModule(nn.Module):
    """Container of all learned private modules belonging to ONE subject."""

    def __init__(
        self,
        n_spat=40,
        n_channels=62,
        fs=250,
        use_adapter=True,
        adapter_rank=8,
        use_offset=True,
        max_shift_ms=200.0,
        use_sparsity=False,
    ):
        super().__init__()
        self.spatial_adapter = (
            LowRankSpatialAdapter(n_spat=n_spat, n_channels=n_channels, rank=adapter_rank)
            if use_adapter
            else None
        )
        self.latency_offset = (
            BoundedLatencyOffset(fs=fs, max_shift_ms=max_shift_ms)
            if use_offset
            else None
        )
        self.channel_sparsity = (
            SubjectChannelSparsity(n_channels=n_channels)
            if use_sparsity
            else None
        )

    def regularization_loss(self, l1_coef=1e-3):
        loss = 0.0
        if self.channel_sparsity is not None and l1_coef > 0:
            loss = loss + l1_coef * self.channel_sparsity.l1_penalty()
        return loss

    def summary_dict(self):
        info = {}
        if self.spatial_adapter is not None:
            with torch.no_grad():
                dw = self.spatial_adapter.delta_weight()
                info["adapter_fro_norm"] = float(dw.norm().cpu().item())
                info["adapter_rank"] = int(self.spatial_adapter.rank)
        else:
            info["adapter_fro_norm"] = 0.0
            info["adapter_rank"] = 0

        if self.latency_offset is not None:
            info["latency_offset_ms"] = self.latency_offset.shift_ms()
        else:
            info["latency_offset_ms"] = 0.0

        if self.channel_sparsity is not None:
            with torch.no_grad():
                g = self.channel_sparsity.gate().detach().cpu()
                info["active_channels_gt_0p1"] = int((g > 0.1).sum().item())
                info["mean_channel_gate"] = float(g.mean().item())
        else:
            info["active_channels_gt_0p1"] = -1
            info["mean_channel_gate"] = 1.0
        return info


def count_parameters(module):
    if module is None:
        return 0
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def parameter_communication_breakdown(shared_backbone, sample_private_mod, n_subjects=18):
    """Exact fp32 parameter & gradient communication accounting for DDP reporting."""
    shared_params = count_parameters(shared_backbone)
    priv_per_subj = count_parameters(sample_private_mod)
    total_priv = priv_per_subj * int(n_subjects)
    full_params = shared_params + total_priv

    bytes_per_elem = 4  # float32 gradients
    shared_bytes = shared_params * bytes_per_elem
    priv_bytes = total_priv * bytes_per_elem
    full_bytes = full_params * bytes_per_elem
    saved_pct = 100.0 * priv_bytes / max(full_bytes, 1)

    return dict(
        shared_params=int(shared_params),
        private_params_per_subject=int(priv_per_subj),
        total_private_params=int(total_priv),
        total_model_params=int(full_params),
        allreduce_bytes_private_excluded=int(shared_bytes),
        allreduce_bytes_full_model=int(full_bytes),
        saved_bytes_per_step=int(priv_bytes),
        comm_reduction_pct=round(float(saved_pct), 3),
    )
