#!/usr/bin/env python3
"""Kretov Pleroma-27 (KP27) | Post-Transformer Symplectic Ternary Architecture.

Author: Valentin A. Kretov | ORCID 0009-0008-8133-6169
K-SCSL geometry: https://github.com/Valentin-Kretov/Kretov-Self-Closing-Simplex-Lattice
KP27 v0.2 | Paired signal reconstruction and long-context profiling.
Python 3.10+, PyTorch >= 2.0, NumPy. No downloads or external datasets.
    python pleroma27_core.py
    python pleroma27_core.py --test-only
    python pleroma27_core.py --seeds 27 28 29 --repeats 30
    python pleroma27_core.py --steps 400 --seeds 11 22 33 --device cpu
    python pleroma27_core.py --compile --backend aot_eager --test-only

Input [batch, length, features], length divisible by 27. Centre index 13.
Gate setup and broadcast cost O(cells); the pooled state and its mixer cost
O(1) in sequence length at fixed width. Total graph work is O(length).
The phi^6 relaxation is outside the reversible, shared-Hamiltonian rollout.
The signed lookup is multiplication-free only for the ternary dot products.
Scales, physical updates, interpolation and the simplex map use floating point.
All models receive identical raw inputs. The +ports control shares the optional
one-dimensional reconstruction head with KP27, including its trainable gates.
1.58496 denotes the ternary alphabet cost; packed bytes include tail padding.
CPU inference RSS is sampled for the entire process (allocator included).
CUDA peak is allocator memory, reset immediately before inference.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import platform
import random
import statistics
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

HUB = 13
NAME = "Kretov Pleroma-27"
TRIT = math.log2(3.0)


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def levels(n: int) -> int:
    """Maximal complete 27-ary levels. Multiple roots share the pooled gateway."""
    k = 0
    while n >= 27 and n % 27 == 0:
        n //= 27
        k += 1
    require(k > 0, "length must be a positive multiple of 27")
    return k


class Simplex27Topology(nn.Module):
    """x+3y+9z+13 index. L=D-A, L_norm=D^(-1/2) L D^(-1/2)."""

    def __init__(self) -> None:
        super().__init__()
        i = torch.arange(27)
        xyz = (i[:, None] // torch.tensor([1, 3, 9])) % 3 - 1
        h = xyz.square().sum(-1)
        adj = (xyz[:, None] - xyz).abs().sum(-1).eq(1)
        edges = torch.triu(adj, 1).nonzero()
        degree = adj.sum(1)
        lap = degree.diag().double() - adj.double()
        norm = lap / torch.outer(degree, degree).double().sqrt()
        spectrum, vec = torch.linalg.eigh(lap)
        nu = torch.linalg.eigvalsh(norm)
        counts = torch.tensor([1, 3, 3, 4, 6, 3, 3, 3, 1])
        lam = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 9])
        torch.testing.assert_close(spectrum, lam.repeat_interleave(counts).double())
        torch.testing.assert_close(nu + nu.flip(0), torch.full_like(nu, 2))
        torch.testing.assert_close(nu[1], nu.new_tensor(1 - math.sqrt(8 / 15)))
        require(edges.shape == (54, 2) and int(h[HUB]) == 0, "invalid graph")
        require(h.bincount().tolist() == [1, 6, 12, 8], "invalid shell sizes")
        # K-SCSL section 8: labelled port reduction, not an induced subgraph.
        metric = h.bincount()[1:].double()
        tet = xyz[(h == 3) & (xyz.prod(1) == 1)]
        x, e, v = torch.eye(3, dtype=torch.float64)
        for u in xyz[h == 1]:
            rows = [x]
            for direction in (u, -u):
                pair = tet[tet @ direction == 1]
                require(len(pair) == 2 and torch.equal(pair.sum(0), 2 * direction), "port")
                rows.append(e - x)
                rows.extend([v - e] * len(pair))
            diff = torch.stack(rows)
            B = (diff.T @ diff) / torch.outer(metric, metric).sqrt()
            gap2 = torch.linalg.eigvalsh(B).diff().square()
            torch.testing.assert_close(gap2, gap2.new_full((2,), 2 / 9))
        # One self-slot per missing neighbour contributes exactly zero.
        nbr = torch.stack(
            [F.pad(adj[j].nonzero().flatten(), (0, 6 - int(degree[j])), value=j) for j in range(27)]
        )
        weights = torch.stack([vec[:, spectrum.round() == l].square().sum(1) for l in lam])
        reference = torch.tensor(
            [
                [8, 8, 8, 8],
                [0, 12, 24, 36],
                [0, 0, 18, 54],
                [48, 36, 24, 39],
                [0, 48, 60, 36],
                [0, 0, 36, 27],
                [96, 48, 18, 6],
                [0, 48, 24, 9],
                [64, 16, 4, 1],
            ]
        )
        torch.testing.assert_close(216 * weights, reference[:, h].double())
        for key, value in {
            "xyz": xyz,
            "edges": edges,
            "neighbors": nbr,
            "degree": degree,
            "hub": i == HUB,
            "peripheral": i[i != HUB],
            "ports": i[h == 1],
            "edge_sites": i[h == 2],
            "corners": i[h == 3],
            "L27": lap.float(),
            "L_norm": norm.float(),
            "eigenvalues": lam,
            "normalized_spectrum": nu,
            "port_gap_squared": gap2[0],
            "spectral_weights": weights,
        }.items():
            self.register_buffer(key, value)

    def forward(self, x: Tensor) -> Tensor:
        """Graph Laplacian on [...,27,C], with 48 lateral and six hub edges."""
        shape = x.shape
        y = x.index_select(-2, self.neighbors.flatten())
        return (x.unsqueeze(-2) - y.reshape(*shape[:-1], 6, shape[-1])).sum(-2)


class BalancedSTE(torch.autograd.Function):
    """round(clip(w/gamma,-1,1)); smooth surrogate 1/sqrt(1+(u/2)^2)."""

    @staticmethod
    def forward(ctx: Any, u: Tensor) -> Tensor:
        ctx.save_for_backward(u)
        return u.clamp(-1, 1).round()

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> Tensor:
        (u,) = ctx.saved_tensors
        return grad * torch.rsqrt(1 + (0.5 * u).square())


def pack_trits(q: Tensor) -> Tensor:
    """Five base-3 digits fit in one byte (3^5 = 243)."""
    flat = q.to(torch.long).reshape(-1) + 1
    blocks = F.pad(flat, (0, (-flat.numel()) % 5)).view(-1, 5)
    return (blocks * flat.new_tensor([1, 3, 9, 27, 81])).sum(1).to(torch.uint8)


def unpack_trits(data: Tensor, rows: int, cols: int) -> Tensor:
    powers = data.new_tensor([1, 3, 9, 27, 81], dtype=torch.long)
    digits = (data.long()[:, None] // powers) % 3 - 1
    return digits.flatten()[: rows * cols].reshape(rows, cols).to(torch.int8)


class TernarySimplexLinear(nn.Module):
    """y = gamma * route(x,Q) + b. FP master weights during QAT.

    Training uses dense STE contractions. Evaluation uses only sign selection,
    addition and negation inside route; the one scalar rescaling is separate.
    packed_copy() discards the master matrix for static inference.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        require(min(in_features, out_features) > 0, "empty linear layer")
        self.in_features, self.out_features = in_features, out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.register_buffer("packed", torch.empty(0, dtype=torch.uint8))
        self.register_buffer("scale", torch.ones(()))

    def codes(self) -> tuple[Tensor, Tensor]:
        if self.weight is None:
            return unpack_trits(self.packed, self.out_features, self.in_features), self.scale
        gamma = self.weight.detach().abs().mean().clamp_min(torch.finfo(self.weight.dtype).eps)
        return BalancedSTE.apply(self.weight / gamma), gamma

    @torch.no_grad()
    def freeze(self) -> None:
        if self.weight is not None:
            q, g = self.codes()
            self.packed = pack_trits(q)
            self.scale.copy_(g)
            self.register_parameter("weight", None)
        self.eval()

    def route(self, x: Tensor, q: Tensor) -> Tensor:
        if self.training and self.weight is not None:
            return F.linear(x, q)
        # Treat channels as rows of a lookup table [x, -x, 0]. An unweighted
        # sum over a bag of indices implements the signed dot product. No
        # [tokens,outputs,inputs] float temporary and no weight products.
        width = q.shape[1]
        idx = torch.arange(width, device=x.device)
        route = torch.where(q > 0, idx, torch.where(q < 0, idx + width, 2 * width))
        batches: list[Tensor] = []
        for v in x.reshape(-1, width).split(2048):
            bank = torch.cat((v.T, -v.T, v.new_zeros(1, v.size(0))), dim=0)
            batches.append(F.embedding_bag(route.contiguous(), bank, mode="sum").T)
        return torch.cat(batches, 0).reshape(*x.shape[:-1], q.shape[0])

    def forward(self, x: Tensor) -> Tensor:
        q, g = self.codes()
        y = self.route(x, q) * g
        return y if self.bias is None else y + self.bias


def packed_copy(model: nn.Module) -> nn.Module:
    """Return a separate inference model with the ternary masters removed."""
    frozen = copy.deepcopy(model).eval().requires_grad_(False)
    for layer in frozen.modules():
        if isinstance(layer, TernarySimplexLinear):
            layer.freeze()
    return frozen


class Phi6Attractor(nn.Module):
    """V=mu² x²(x²-1)²/2. Max between wells at |x|=1/sqrt(3)."""

    def __init__(self, channels: int, dt: float = 0.12, mu: float = 1.0) -> None:
        super().__init__()
        require(dt > 0 and mu > 0 and dt * mu**2 < 0.5, "unstable initial relaxation")
        self.dt = dt
        self.log_mu = nn.Parameter(torch.full((channels,), math.log(mu)))

        self.register_buffer("ramp", torch.ones(()))

    @torch.no_grad()
    def anneal(self, step: int, duration: int, start: float = 0.25) -> None:
        """Half-cosine warmup of mu. Freeze throughout each Hamiltonian trajectory."""
        require(0 < start <= 1 and step >= 0 and duration >= 0, "invalid warmup")
        t = min(1.0, step / max(1, duration)) if duration else 1.0
        self.ramp.fill_(start + (1 - start) * 0.5 * (1 - math.cos(math.pi * t)))

    @property
    def mu(self) -> Tensor:
        return self.log_mu.exp() * self.ramp

    def potential(self, x: Tensor) -> Tensor:
        return 0.5 * self.mu.square() * x.square() * (x.square() - 1).square()

    def derivative(self, x: Tensor) -> Tensor:
        s = x.square()
        return self.mu.square() * x * (s - 1) * (3 * s - 1)

    def forward(self, x: Tensor) -> Tensor:
        return x - self.dt * self.derivative(x)


class PleromaAttentionBlock(nn.Module):
    """Gradient of a graph-and-gateway potential, without token attention.

    For K cells, a pooled mean m of centred simplex coordinates contributes
    K/2 <m,D m>. Its hub gradient is P.T D m, with zero peripheral support.
    At successive scales, the previous 27 centres form the next graph.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        require(channels >= 3 and channels % 3 == 0, "use triples of channels")
        self.channels = channels
        self.graph = Simplex27Topology()
        # Helmert contrast columns. Rows are vertices of a centred 4-simplex.
        basis = torch.zeros(5, 4, dtype=torch.float64)
        for j in range(4):
            basis[: j + 1, j] = 1.0
            basis[j + 1, j] = -(j + 1)
            basis[:, j] /= math.sqrt((j + 1) * (j + 2))
        self.register_buffer("basis", basis.float())
        self.register_buffer("pairs", torch.triu_indices(4, 4, 1))
        self.rotation = nn.Parameter(torch.randn(6) * 0.15)
        self.log_c2 = nn.Parameter(torch.full((channels,), math.log(0.65)))
        self.log_gate = nn.Parameter(torch.linspace(-1.5, 0.0, 4))
        self.log_star = nn.Parameter(torch.tensor(-1.0))

    def projection(self) -> Tensor:
        """P34 = H R[:, :3], P43 = P34.T; R is a Cayley rotation."""
        a = self.rotation.new_zeros((4, 4)).index_put((self.pairs[0], self.pairs[1]), self.rotation)
        skew = a - a.T
        eye = torch.eye(4, device=a.device, dtype=a.dtype)
        return self.basis @ torch.linalg.solve(eye - skew, eye + skew)[:, :3]

    @staticmethod
    def inject(y: Tensor) -> Tensor:
        """Adjoint of hub selection, [B,K,C] -> [B,K,27,C]."""
        return F.pad(y.unsqueeze(2), (0, 0, HUB, HUB))

    def gateway(self, hubs: Tensor, P: Tensor) -> Tensor:
        """Constant-size 4D global mixer; reduction and scatter are linear."""
        B, K, C = hubs.shape
        z = hubs.reshape(B, K, C // 3, 3) @ P.T
        mean = z.mean(1, keepdim=True) @ self.basis
        shared = (mean * self.log_gate.exp()) @ self.basis.T
        # The complete graph on five vertices has tangent eigenvalue 5.
        mixed = shared + 5 * self.log_star.exp() * (z - z.mean(1, keepdim=True))
        return (mixed @ P).reshape(B, K, C)

    def forward(self, x: Tensor, P: Tensor | None = None) -> Tensor:
        """Apply symmetric stiffness to [B,N,C]. Only complete parent cells are built."""
        B, N, C = x.shape
        if P is None:
            P = self.projection()
        stack: list[Tensor] = []
        current = x
        c2 = self.log_c2.exp()
        for level in range(levels(N)):
            cells = current.reshape(B, -1, 27, C)
            hubs = cells[:, :, HUB]
            local = self.graph(cells) * c2
            remote = self.inject(self.gateway(hubs, P))
            stack.append((local + remote) / (2**level))
            current = hubs
        out = stack[-1]
        for j in range(len(stack) - 2, -1, -1):
            out = stack[j] + self.inject(out.reshape(B, -1, C))
        return out.reshape(B, N, C)


class Phase(NamedTuple):
    psi: Tensor
    pi: Tensor


class SymplecticTower(nn.Module):
    """Velocity Verlet for H=||pi||²/2 + <psi,K psi>/2 + sum V(psi).

    K includes reciprocal channel springs W.T W. Both kicks are exact
    potential gradients, without dissipation, layer norm or dropout.
    Parameters are shared across integration time. Drift is measured,
    never corrected by renormalizing states.
    """

    def __init__(self, channels: int, steps: int = 6, dt: float = 0.14) -> None:
        super().__init__()
        require(steps >= 1 and 0 < dt < 1, "invalid integrator")
        self.steps, self.dt = steps, dt
        self.router = PleromaAttentionBlock(channels)
        self.phi = Phi6Attractor(channels)
        self.spring = TernarySimplexLinear(channels, 3 * channels, bias=False)

    def linear(self, x: Tensor, P: Tensor, codes: tuple[Tensor, Tensor]) -> Tensor:
        q, g = codes
        y = self.spring.route(x, q)
        return self.router(x, P) + g.square() * self.spring.route(y, q.T)

    def energy(self, state: Phase, kx: Tensor | None = None) -> Tensor:
        """One Hamiltonian per batch item, including all hierarchy levels."""
        x, p = state
        if kx is None:
            kx = self.linear(x, self.router.projection(), self.spring.codes())
        return (0.5 * (p.square() + x * kx) + self.phi.potential(x)).sum((1, 2))

    def rollout(
        self, state: Phase, monitor: bool = False, dt: float | None = None
    ) -> tuple[Phase, Tensor | None]:
        x, p = state
        require(
            x.shape == p.shape and x.ndim == 3 and x.size(-1) == self.router.channels,
            "expected matching [batch,length,channels] phase tensors",
        )
        h = self.dt if dt is None else dt
        P, codes = self.router.projection(), self.spring.codes()
        kx = self.linear(x, P, codes)
        history: list[Tensor] = []
        if monitor:
            history.append(self.energy(state, kx))
        force = -kx - self.phi.derivative(x)
        for _ in range(self.steps):
            half = p + (0.5 * h) * force
            x = x + h * half
            kx = self.linear(x, P, codes)
            force = -kx - self.phi.derivative(x)
            p = half + (0.5 * h) * force
            if monitor:
                history.append(self.energy(Phase(x, p), kx))
        return Phase(x, p), torch.stack(history, dim=1) if monitor else None

    def forward(self, psi: Tensor, pi: Tensor | None = None) -> Phase:
        p = torch.zeros_like(psi) if pi is None else pi
        return self.rollout(Phase(psi, p))[0]


class PortReadout(nn.Module):
    """Optional sensor prior for smooth scalar traces, not a graph interaction.

    Let r = y - interpolation from adjacent non-port samples. On each antipodal
    pair remove the odd part (r_i-r_-i)/2. This operator exactly annihilates
    opposite additive port errors without reading the target. It can also
    remove genuine odd signal. An adaptive reliability gate blends the
    measurement and the learned reconstruction; it sees no noise labels.
    """

    def __init__(self) -> None:
        super().__init__()
        self.log_threshold = nn.Parameter(torch.tensor(-2.0))
        self.log_gain = nn.Parameter(torch.tensor(0.0))
        self.register_buffer("mask", torch.tensor([abs(i - HUB) in (1, 3, 9) for i in range(27)]))

    def project(self, obs: Tensor) -> Tensor:
        y = obs.reshape(obs.size(0), -1, 27)
        # Three +/- pairs at offsets 1, 3, 9. Both neighbours are non-ports.
        residual = y - 0.5 * (y.roll(1, -1) + y.roll(-1, -1))
        odd = 0.5 * (residual - residual.flip(-1))
        return torch.where(self.mask, y - odd, y).reshape_as(obs)

    def forward(self, y: Tensor, estimate: Tensor) -> Tensor:
        # RMS discrete curvature in a 5-sample window, with replicated endpoints.
        z = y.transpose(1, 2)
        b = torch.cat((z[:, :, :1], z, z[:, :, -1:]), -1)
        curvature = z - 0.5 * (b[:, :, :-2] + b[:, :, 2:])
        roughness = F.avg_pool1d(curvature.square(), 5, 1, 2, count_include_pad=False)
        gate = roughness / (roughness + (2 * self.log_threshold).exp())
        return y + gate.transpose(1, 2) * (self.log_gain.exp() * estimate - y)


class KretovPleroma27(nn.Module):
    """KP27 sequence regressor. All learned dense channel maps are ternary."""

    def __init__(
        self, features: int = 5, channels: int = 24, steps: int = 6, dt: float = 0.14
    ) -> None:
        super().__init__()
        self.encode = TernarySimplexLinear(features, channels)
        self.tower = SymplecticTower(channels, steps, dt)
        self.decode = TernarySimplexLinear(channels, 1)
        self.readout = PortReadout()

    def filtered(self, data: Tensor) -> Tensor:
        return torch.cat((self.readout.project(data[:, :, :1]), data[:, :, 1:]), dim=-1)

    def initial(self, data: Tensor) -> Phase:
        # Bounded encoder; relaxation intentionally precedes H(t=0).
        q = self.tower.phi(torch.tanh(self.encode(data)))
        return Phase(q, torch.zeros_like(q))

    def forward(self, data: Tensor) -> Tensor:
        inputs = self.filtered(data)
        x, p = self.initial(inputs)
        return self.readout(inputs[:, :, :1], self.decode(self.tower(x, p).psi))

    @torch.no_grad()
    def energy_trace(self, data: Tensor) -> Tensor:
        _, trace = self.tower.rollout(self.initial(self.filtered(data)), monitor=True)
        if trace is None:
            raise RuntimeError("energy monitor disabled")
        return trace


KP27 = KretovPleroma27


class TransformerReference(nn.Module):
    """Standard full bidirectional attention, GELU, residuals and LayerNorm."""

    def __init__(self, features: int, width: int, hidden: int, depth: int) -> None:
        super().__init__()
        self.encode = nn.Linear(features, width)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                width, 2, hidden, dropout=0.0, activation="gelu", batch_first=True
            ),
            num_layers=depth,
            enable_nested_tensor=False,
        )
        self.decode = nn.Linear(width, 1)
        for layer in self.encoder.layers:
            for param in layer.parameters():
                if param.ndim > 1:
                    nn.init.xavier_uniform_(param)

    def forward(self, x: Tensor) -> Tensor:
        return self.decode(self.encoder(self.encode(x)))


def count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class FilteredReference(nn.Module):
    """Same sensor projection and learned readout, standard Transformer core."""

    def __init__(self, base: TransformerReference) -> None:
        super().__init__()
        self.base = base
        self.readout = PortReadout()

    def forward(self, data: Tensor) -> Tensor:
        y = self.readout.project(data[:, :, :1])
        return self.readout(y, self.base(torch.cat((y, data[:, :, 1:]), dim=-1)))


def matched(target: int, features: int, channels: int) -> TransformerReference:
    """Solve the encoder parameter equation for FFN width; no dummy parameters."""
    width, depth = 2 * (channels // 6), 2
    require(width >= 4, "matched benchmark requires channels >= 12")
    fixed = (features + 2) * width + 1 + depth * (4 * width**2 + 9 * width)
    hidden = max(1, round((target - fixed) / (depth * (2 * width + 1))))
    model = TransformerReference(features, width, hidden, depth)
    require(abs(count(model) - target) <= 0.01 * target, "match exceeds 1%; change channels")
    return model


def seed_all(seed: int, threads: int) -> None:
    """Repeatable batches and deterministic kernels on a fixed software stack."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(threads)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


class Sample(NamedTuple):
    clean: Tensor
    noisy: Tensor
    target: Tensor


def signals(batch: int, n: int, seed: int, snr: float) -> Sample:
    """Chirps, phase modulation, saturating harmonics and transient pulses.

    Each example has exactly the requested measured power ratio. Both models
    see the same scalar observation and the same four positional features.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    t = torch.arange(n, dtype=torch.float32)[None, :] / n
    a, b, c, d, e, f = torch.rand((6, batch, 1), generator=g).unbind()
    angle = 2 * math.pi * ((1 + 5 * a) * t + (2 + 8 * b) * t.square() + c)
    carrier = torch.sin(angle + 0.7 * torch.sin(2 * math.pi * (3 * t + d)))
    envelope = 0.65 + 0.35 * torch.cos(2 * math.pi * (2 * t + e))
    pulse = torch.exp(-((t - f) / 0.035).square()) * torch.cos(3 * angle)
    signal = torch.tanh(1.7 * envelope * carrier + 0.55 * torch.sin(2.3 * angle) + pulse)
    noise = torch.randn((batch, n), generator=g)
    spikes = torch.rand((batch, n), generator=g) < 0.035
    noise += 7 * torch.randn((batch, n), generator=g) * spikes
    noise *= signal.norm(dim=1, keepdim=True) / noise.norm(dim=1, keepdim=True) * 10 ** (-snr / 20)
    pos = torch.stack(
        [fun(2 * math.pi * k * t) for k in (1, 8) for fun in (torch.sin, torch.cos)], -1
    ).expand(batch, -1, -1)
    target = signal.unsqueeze(-1)
    return Sample(
        torch.cat([target, pos], -1), torch.cat([(signal + noise).unsqueeze(-1), pos], -1), target
    )


def port_noise(sample: Sample, seed: int, snr: float, burst: bool) -> Tensor:
    """Exactly paired forcing on the 3 axes. SNR over the whole sequence.

    Burst envelopes occupy contiguous runs of cells along the block axis.
    Positional channels are untouched. No labels or masks enter forward().
    """
    y = sample.target
    batch, n, _ = y.shape
    cells = n // 27
    g = torch.Generator().manual_seed(seed)
    amplitudes = torch.randn(batch, cells, 3, generator=g)
    if burst:
        width = max(1, cells // 6)
        start = torch.randint(0, cells - width + 1, (batch, 1, 3), generator=g)
        k = torch.arange(cells)[None, :, None]
        amplitudes *= (k >= start) & (k < start + width)
    force = y.new_zeros(batch, cells, 27)
    for j, d in enumerate((1, 3, 9)):
        force[:, :, HUB + d] = amplitudes[:, :, j]
        force[:, :, HUB - d] = -amplitudes[:, :, j]
    f = force.reshape_as(y)
    f = (
        f
        * (y.norm(dim=1, keepdim=True) / f.norm(dim=1, keepdim=True).clamp_min(1e-12))
        * 10 ** (-snr / 20)
    )
    return torch.cat((y + f, sample.clean[:, :, 1:]), -1)


def relative_drift(trace: Tensor) -> Tensor:
    """Maximum absolute relative drift over all samples and integration steps."""
    baseline = trace[:, :1]
    return ((trace - baseline).abs() / baseline.abs().clamp_min(1e-12)).amax()


def rss_bytes() -> int:
    """Current process RSS. On non-Linux Unix use process high-water RSS."""
    if sys.platform.startswith("linux") and Path("/proc/self/statm").exists():
        return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("faults", wintypes.DWORD),
                ("peak", ctypes.c_size_t),
                ("working", ctypes.c_size_t),
                ("other", ctypes.c_size_t * 6),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(-1), ctypes.byref(counters), counters.cb
        ):
            raise ctypes.WinError()
        return int(counters.working)
    import resource

    return int(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024)
    )


def executable(model: nn.Module, args: argparse.Namespace) -> Callable[[Tensor], Tensor]:
    if args.compile:
        return torch.compile(model, backend=args.backend, fullgraph=True, dynamic=False)
    return model


class Timing(NamedTuple):
    median_ms: float
    p95_ms: float
    peak_mib: float


@torch.inference_mode()
def measure(model: nn.Module, x: Tensor, args: argparse.Namespace) -> Timing:
    """Warm-up excluded from timing. Synchronize before and after each run."""
    run = executable(model.eval(), args)

    def sync() -> None:
        if x.is_cuda:
            torch.cuda.synchronize(x.device)

    for _ in range(args.warmup):
        run(x)
    sync()
    peak = 0
    done = threading.Event()

    def sample_rss() -> None:
        nonlocal peak
        while not done.is_set():
            peak = max(peak, rss_bytes())
            done.wait(0.001)

    if x.is_cuda:
        # Exclude allocations retained by training and the validation set.
        included = sum(t.numel() * t.element_size() for t in model.state_dict().values())
        floor = torch.cuda.memory_allocated(x.device) - included - x.numel() * x.element_size()
        torch.cuda.reset_peak_memory_stats(x.device)
        run(x)
        sync()
        peak = torch.cuda.max_memory_allocated(x.device) - floor
    else:
        peak = rss_bytes()
        thread = threading.Thread(target=sample_rss, daemon=True)
        thread.start()
        try:
            for _ in range(3):
                run(x)
        finally:
            done.set()
            thread.join()
        peak = max(peak, rss_bytes())
    times: list[float] = []
    for _ in range(args.repeats):
        sync()
        start = time.perf_counter_ns()
        run(x)
        sync()
        times.append((time.perf_counter_ns() - start) / 1e6)
    return Timing(statistics.median(times), float(np.percentile(times, 95)), peak / 2**20)


def cpu_worker(model: nn.Module, data: np.ndarray, args: argparse.Namespace, conn: Any) -> None:
    """Fresh process keeps the training allocator out of CPU inference RSS."""
    try:
        seed_all(0, args.threads)
        conn.send(tuple(measure(model, torch.from_numpy(data), args)))
    finally:
        conn.close()


def profile(model: nn.Module, x: Tensor, args: argparse.Namespace) -> Timing:
    if x.is_cuda:
        return measure(model, x, args)
    # Pass a trusted, locally serialized module as bytes, not shared tensors.
    import multiprocessing as mp
    import pickle

    ctx = mp.get_context("spawn")
    recv, send = ctx.Pipe(duplex=False)
    job = ctx.Process(target=run_worker, args=(pickle.dumps(model), x.numpy(), args, send))
    job.start()
    send.close()
    try:
        result = recv.recv()
    finally:
        recv.close()
        job.join()
    if job.exitcode != 0:
        raise RuntimeError(f"profiling process failed ({job.exitcode})")
    return Timing(*result)


def run_worker(payload: bytes, x: np.ndarray, args: argparse.Namespace, conn: Any) -> None:
    import pickle

    cpu_worker(pickle.loads(payload), x, args, conn)


def bit_cost(model: nn.Module) -> tuple[int, float, int]:
    """Trit count, packed bits per learned scalar and state bytes incl. buffers."""
    q = 0
    packed = 0
    for layer in model.modules():
        if isinstance(layer, TernarySimplexLinear):
            n = layer.in_features * layer.out_features
            q += n
            packed += (n + 4) // 5 + 4
    n_params = count(model)
    bits = 8 * (packed + 4 * (n_params - q)) / n_params
    buffers = sum(
        b.numel() * b.element_size()
        for key, b in model.named_buffers()
        if key.split(".")[-1] not in ("packed", "scale")
    )
    return q, bits, buffers + packed + 4 * (n_params - q)


class Scores(NamedTuple):
    name: str
    clean: float
    mixed: float
    antipodal: float
    burst: float
    port_mse: float
    hub_change: float
    drift: float | None


def train(model: nn.Module, seed: int, args: argparse.Namespace) -> None:
    """Fixed final checkpoint. Equal updates, data order and scheduler for every model."""
    seed_all(seed, args.threads)
    model.to(args.device).train()
    run = executable(model, args)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.steps, eta_min=args.lr * 0.02
    )
    duration = min(args.steps - 1, round(args.steps * args.mu_fraction))
    for step in range(args.steps):
        if isinstance(model, KP27):
            model.tower.phi.anneal(step, duration, args.mu_start)
        key = seed * 1000003 + step
        sample = signals(args.batch, args.length, key, args.snr)
        anti = port_noise(sample, key + 2**61, args.port_snr, False)
        burst = port_noise(sample, key + 2**62, args.port_snr, True)
        choices = torch.stack((sample.clean, sample.noisy, anti, burst))
        idx = torch.arange(args.batch)
        inp = choices[(idx + step) % 4, idx]
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(run(inp.to(args.device)), sample.target.to(args.device))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
    opt.zero_grad(set_to_none=True)
    model.eval()


@torch.inference_mode()
def validate(
    net: nn.Module, label: str, inputs: tuple[Tensor, ...], y: Tensor, args: argparse.Namespace
) -> Scores:
    mse = [0.0] * 4
    hub_change = 0.0
    ports = [4, 10, 12, 14, 16, 22]
    port_sum = 0.0
    drift = None
    for start in range(0, len(y), args.batch):
        sl = slice(start, start + args.batch)
        truth = y[sl].to(args.device)
        pred = [net(z[sl].to(args.device)) for z in inputs]
        for j, out in enumerate(pred):
            mse[j] += float((out - truth).square().sum())
        port_sum += float((pred[2] - truth).reshape(-1, 27)[:, ports].square().sum())
        hub_change += float((pred[2] - pred[0]).reshape(-1, 27)[:, HUB].square().sum())
        if isinstance(net, KP27):
            trace = net.energy_trace(inputs[2][sl].to(args.device))
            drift = max(drift or 0.0, float(relative_drift(trace)))
    cells = y.numel() // 27
    require(all(math.isfinite(z) for z in mse), "non-finite scores")
    return Scores(
        label, *(v / y.numel() for v in mse), port_sum / (cells * 6), hub_change / cells, drift
    )


@torch.inference_mode()
def diagnose(
    net: KretovPleroma27, inputs: tuple[Tensor, ...], truth: Tensor, args: argparse.Namespace
) -> None:
    """Fixed-checkpoint interventions. No refit; these are not training ablations."""
    x = inputs[2]
    totals = [0.0] * 4
    no_phi = copy.deepcopy(net)
    no_phi.tower.phi.ramp.zero_()
    no_gate = copy.deepcopy(net)
    no_gate.tower.router.log_gate.fill_(-torch.inf)
    no_gate.tower.router.log_star.fill_(-torch.inf)
    for off in range(0, len(x), args.batch):
        sl = slice(off, off + args.batch)
        raw, y = x[sl].to(args.device), truth[sl].to(args.device)
        phase = net.initial(raw)
        unfiltered = net.readout(raw[:, :, :1], net.decode(net.tower(*phase).psi))
        for j, out in enumerate(
            (net.readout.project(raw[:, :, :1]), unfiltered, no_phi(raw), no_gate(raw))
        ):
            totals[j] += float((out - y).square().sum()) / truth.numel()
    print(
        "  Antipodal MSE | fixed checkpoint, no refit: "
        + "  ".join(
            f"{key}={value:.7f}"
            for key, value in zip(
                ("projection-only", "no-projection", "no-phi6", "no-gateway"), totals
            )
        ),
        flush=True,
    )


def scale_test(models: list[tuple[str, nn.Module]], args: argparse.Namespace) -> None:
    """Benchmark the same trained weights on all lengths, once per architecture."""
    print(f"\nScaling | batch={args.profile_batch}, warmup={args.warmup}, repeats={args.repeats}")
    print(
        "Memory: "
        + (
            "CUDA model+input+peak workspace"
            if args.device == "cuda"
            else "separate CPU process per point, RSS sampled at 1 ms (including runtime)"
        )
    )
    print("model             L    roots   p50 ms   p95 ms   peak MiB   vs first    us/token")
    for label, model in models:
        first = None
        model.to(args.device)
        for n in args.lengths:
            x = signals(args.profile_batch, n, 1234567, args.snr).noisy.to(args.device)
            timing = profile(model, x, args)
            first = first or timing.median_ms
            roots = str(n // 27 ** levels(n)) if isinstance(model, KP27) else "-"
            print(
                f"{label:13} {n:6} {roots:7} {timing.median_ms:9.2f} {timing.p95_ms:8.2f} "
                f"{timing.peak_mib:10.2f} {timing.median_ms / first:9.2f}x "
                f"{1000 * timing.median_ms / (args.profile_batch * n):10.3f}",
                flush=True,
            )
        model.cpu()


def run_rigorous_benchmark(args: argparse.Namespace) -> list[Scores]:
    """Paired reconstruction and a control with exactly the same sensor prior."""
    print(
        f"\n{NAME} | PyTorch {torch.__version__} | {platform.system()} | "
        f"{args.device} threads={args.threads} compile={args.compile}"
    )
    print(
        f"N={args.length} batch={args.batch} updates={args.steps} "
        f"validation={args.validation} AdamW lr={args.lr} cosine to 2% | "
        f"Verlet={args.depth} dt={args.dt} mu ramp={args.mu_start}->1 over {args.mu_fraction:.0%}"
    )
    print(
        "TF+ports = identical learned sensor readout on Transformer. hub delta² compares paired outputs."
    )
    print("Training mix 1:1:1:1 | clean / Gaussian+impulses / antipodal / burst ports")
    print("KP27: multiplication-free ternary dots via indexed sums. Scales and dynamics FP32.")
    rows: list[Scores] = []
    profiles: list[tuple[str, nn.Module]] = []
    for trial, seed in enumerate(args.seeds):
        seed_all(seed, args.threads)
        key = seed * 1000003 + 900000
        valid = signals(args.validation, args.length, key, args.snr)
        inputs = (
            valid.clean,
            valid.noisy,
            port_noise(valid, key + 2**61, args.port_snr, False),
            port_noise(valid, key + 2**62, args.port_snr, True),
        )
        for z, db in zip(inputs[1:], (args.snr, args.port_snr, args.port_snr)):
            noise = z[:, :, :1] - valid.target
            measured = 20 * torch.log10(valid.target.norm(dim=1) / noise.norm(dim=1))
            require(bool((measured - db).abs().max() < 0.001), "SNR mismatch")
        net = KP27(5, args.channels, args.depth, args.dt)
        baseline = matched(count(net), 5, args.channels)
        control = FilteredReference(copy.deepcopy(baseline))
        variants = [("KP27", net), ("Transformer", baseline), ("TF+ports", control)]
        print(
            f"\nseed={seed} | verified SNR mixed {args.snr} dB, antipodal and burst {args.port_snr} dB"
        )
        if trial == 0:
            print("model          params    trits  alphabet  bits/param  weights kB   state kB")
            for label, model in variants:
                q, bits, size = bit_cost(model)
                n = count(model)
                alphabet = f"{TRIT:.5f}" if q else "FP32"
                print(
                    f"{label:13} {n:7d} {q:8d} {alphabet:>9} {bits:11.3f} "
                    f"{bits * n / 8000:11.3f} {size / 1000:10.3f}"
                )
            print("1 kB = 1000 bytes. Weights include scales and biases. State includes buffers.")
        print(
            "MSE              clean      mixed    antipodal     burst    anti@port   hub delta²   max dH/H"
        )
        for label, model in variants:
            train(model, seed, args)
            deployed = packed_copy(model) if isinstance(model, KP27) else model
            size = bit_cost(model)[2]
            require(
                size == sum(v.numel() * v.element_size() for v in deployed.state_dict().values()),
                "packed footprint mismatch",
            )
            result = validate(deployed, label, inputs, valid.target, args)
            rows.append(result)
            drift = "n/a" if result.drift is None else f"{result.drift:.3e}"
            print(
                f"{label:13} {result.clean:10.6f} {result.mixed:10.6f} "
                f"{result.antipodal:10.6f} {result.burst:10.6f} {result.port_mse:10.6f} "
                f"{result.hub_change:11.3e} {drift:>11}",
                flush=True,
            )
            if isinstance(deployed, KP27):
                diagnose(deployed, inputs, valid.target, args)
            if trial == 0 and label != "TF+ports":
                profiles.append((label, deployed.cpu()))
            model.cpu()
    if len(args.seeds) > 1:
        print("\nAcross seeds | mean +/- sample SD (clean, mixed, antipodal, burst)")
        for name in ("KP27", "Transformer", "TF+ports"):
            stats = np.asarray([s[1:5] for s in rows if s.name == name])
            print(
                f"{name:13} "
                + "  ".join(
                    f"{m:.6f} +/- {s:.6f}" for m, s in zip(stats.mean(0), stats.std(0, ddof=1))
                )
            )
    if not args.no_profile:
        scale_test(profiles, args)
    return rows


def self_test(args: argparse.Namespace) -> None:
    """Independent gradient, projection, locality, energy and reversibility tests."""
    seed_all(27, args.threads)
    graph = Simplex27Topology()
    a = torch.randn(2, 27, 4)
    torch.testing.assert_close(graph(a), graph.L27 @ a)
    require(int(((graph.edges == HUB).any(1)).sum()) == 6, "hub degree")
    trits = TernarySimplexLinear(7, 9)
    q, gamma = trits.codes()
    torch.testing.assert_close(gamma, trits.weight.abs().mean())
    require(bool(((q == 0) | (q.abs() == 1)).all()), "non-ternary weight")
    torch.testing.assert_close(unpack_trits(pack_trits(q), 9, 7), q.to(torch.int8))
    u = torch.tensor([-12.0, -1.0, 0.0, 1.0, 12.0], requires_grad=True)
    BalancedSTE.apply(u).sum().backward()
    require(bool((u.grad > 0).all()), "STE dead zone")
    x = torch.randn(5, 7)
    torch.testing.assert_close(trits(x), packed_copy(trits)(x))
    tower = SymplecticTower(6, steps=8, dt=0.08).double()
    phi = tower.phi
    critical = torch.full((6,), 1 / math.sqrt(3), dtype=torch.double)
    torch.testing.assert_close(phi.potential(critical), 2 * phi.mu.square() / 27)
    for value in (critical, -critical, *[torch.full_like(critical, z) for z in (-1, 0, 1)]):
        torch.testing.assert_close(phi(value), value)
    require(bool((phi(critical / 2) < critical / 2).all()), "relaxation")
    phi.anneal(0, 100)
    torch.testing.assert_close(phi.mu, torch.full_like(critical, 0.25))
    phi.anneal(50, 100)
    torch.testing.assert_close(phi.mu, torch.full_like(critical, 0.625))
    phi.anneal(100, 100)
    torch.testing.assert_close(phi.mu, torch.ones_like(critical))
    router = tower.router
    P = router.projection()
    torch.testing.assert_close(P.T @ P, torch.eye(3, dtype=P.dtype), atol=2e-7, rtol=0)
    torch.testing.assert_close(P.sum(0), P.new_zeros(3), atol=2e-7, rtol=0)
    y = torch.zeros(1, 729, 6, dtype=torch.double)
    y[0, HUB, 0] = 1.0
    response = router(y).view(27, 27, 6)
    require(bool((response[1:, HUB].norm(dim=-1) > 0).all()), "non-local gate")
    require(int(response[1:, graph.peripheral].count_nonzero()) == 0, "leaking gate")
    with torch.no_grad():
        readout = PortReadout()
        for length in (27, 729, 2187, 6561, 19683):
            sample = signals(2, length, 999, -3)
            for burst in (False, True):
                obs = port_noise(sample, 112, -6, burst)
                delta = (obs[:, :, :1] - sample.target).reshape(-1, 27)
                torch.testing.assert_close(delta, -delta.flip(-1), atol=2e-6, rtol=1e-6)
                torch.testing.assert_close(
                    readout.project(obs[:, :, :1]),
                    readout.project(sample.target),
                    atol=3e-6,
                    rtol=1e-6,
                )
            z = sample.target[:1].double().expand(-1, -1, 6)
            trace_in = torch.sin(z + 0.3)
            out = router(z)
            require(out.shape == (1, length, 6), "hierarchy truncation")
            torch.testing.assert_close((out * trace_in).sum(), (router(trace_in) * z).sum())
        # Pure antisymmetric initial field, without input projection or learned bias.
        odd = torch.zeros_like(y)
        odd[:, HUB - 1, 0] = -0.25
        odd[:, HUB + 1, 0] = 0.25
        root = tower(odd).psi[:, HUB::27]
        torch.testing.assert_close(root, torch.zeros_like(root), rtol=0, atol=1e-12)
    x = (torch.randn_like(y) * 0.12).requires_grad_()
    p = torch.randn_like(y) * 0.05
    exact = torch.autograd.grad(tower.energy(Phase(x, p)).sum(), x)[0]
    analytic = tower.linear(x, P, tower.spring.codes()) + phi.derivative(x)
    torch.testing.assert_close(exact, analytic, atol=1e-10, rtol=1e-9)
    with torch.no_grad():
        final, trace = tower.rollout(Phase(x, p), True)
        backward, _ = tower.rollout(final, dt=-tower.dt)
        torch.testing.assert_close(backward.psi, x)
        torch.testing.assert_close(backward.pi, p)
        fine = copy.deepcopy(tower)
        fine.steps *= 2
        _, trace2 = fine.rollout(Phase(x, p), True, tower.dt / 2)
        if trace is None or trace2 is None:
            raise RuntimeError("no energy data")
        coarse_err, fine_err = float(relative_drift(trace)), float(relative_drift(trace2))
        require(fine_err < 0.4 * coarse_err < 0.02, "energy convergence")
    model = KP27(channels=12, steps=2).to(args.device)
    data = torch.randn(2, 729, 5, device=args.device)
    pred = executable(model, args)(data)
    pred.square().mean().backward()
    for name, param in model.named_parameters():
        require(
            param.grad is not None
            and bool(torch.isfinite(param.grad).all())
            and bool(param.grad.abs().max() > 0),
            "gradient: " + name,
        )
    frozen = packed_copy(model)
    with torch.inference_mode():
        torch.testing.assert_close(
            executable(frozen, args)(data), pred.detach(), atol=1e-5, rtol=1e-4
        )
    # Check that a long rollout remains finite and has bounded drift at this step.
    with torch.no_grad():
        deep = SymplecticTower(6, steps=128, dt=0.05)
        _, long_trace = deep.rollout(Phase(x[:, :27].float(), p[:, :27].float()), True)
        if long_trace is None:
            raise RuntimeError("no deep energy trace")
        deep_drift = float(relative_drift(long_trace))
        require(deep_drift < 0.01, "128-step Hamiltonian drift")
    print(f"PASS KP27 | 128-step test max relative energy drift={deep_drift:.3e}")
    print(
        f"PASS 27 nodes | 54 edges | 243 weights | normalized gap "
        f"{float(graph.normalized_spectrum[1]):.9f} | port gap² = 2/9\n"
        f"PASS packing, STE, 4-simplex, hub locality, 27/729/2187/6561/19683, gradients, "
        f"Verlet reversal | drift dt={coarse_err:.3e}, dt/2={fine_err:.3e}",
        flush=True,
    )


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seeds", type=int, nargs="+", default=[27])
    parser.add_argument("--length", type=int, default=729)
    parser.add_argument("--channels", type=int, default=24)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--dt", type=float, default=0.14)
    parser.add_argument("--steps", type=int, default=360)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--validation", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--snr", type=float, default=-3.0)
    parser.add_argument("--port-snr", type=float, default=-6.0)
    parser.add_argument("--mu-start", type=float, default=0.25)
    parser.add_argument("--mu-fraction", type=float, default=0.35)
    parser.add_argument("--lengths", nargs="+", type=int, default=[729, 2187, 6561])
    parser.add_argument("--profile-batch", type=int, default=1)
    parser.add_argument("--no-profile", action="store_true")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--compile", action="store_true", help="use fullgraph torch.compile")
    parser.add_argument("--backend", default="inductor", help="torch.compile backend")
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()
    levels(args.length)
    for n in args.lengths:
        levels(n)
    require(
        min(args.profile_batch, args.threads) > 0 and -100 <= args.port_snr < 0,
        "benchmark settings",
    )
    require(0 < args.mu_start <= 1 and 0 <= args.mu_fraction <= 1, "invalid annealing")
    require(0 < args.steps < 900000 and args.validation >= args.batch > 0, "invalid batches")
    require(
        min(args.depth, args.repeats, args.threads, args.warmup) > 0, "positive counts required"
    )
    require(args.channels >= 12 and args.channels % 3 == 0, "channels >=12, divisible by 3")
    require(math.isfinite(args.lr) and args.lr > 0 and -100 <= args.snr < 0, "lr/SNR")
    require(
        len(set(args.seeds)) == len(args.seeds) and all(0 <= s < 2**40 for s in args.seeds),
        "use distinct nonnegative seeds below 2**40",
    )
    require(args.device != "cuda" or torch.cuda.is_available(), "CUDA unavailable")
    return args


if __name__ == "__main__":
    options = arguments()
    self_test(options)
    if not options.test_only:
        run_rigorous_benchmark(options)
