#!/usr/bin/env python3
"""Kretov PLEROMA-27 Ω | streaming signal core | Python 3.10+ / PyTorch 2.x.
K-SCSL: Valentin A. Kretov, ORCID 0009-0008-8133-6169
https://github.com/Valentin-Kretov/Kretov-Self-Closing-Simplex-Lattice

python pleroma27_omega.py
python pleroma27_omega.py --compile --backend aot_eager --test-only
python pleroma27_omega.py --device cuda --tokens 100000

Input and output: finite real [batch, time, 8], one sample per token.
For next-token regression align target[t] with sample[t+1]. Each stream
owns its own OmegaState. y, state = model.stream(chunk, state).
For bounded output storage consume chunks immediately. State summarizes
the past, without retaining a token archive. Online updates are serialized
per model. They commit only at cell boundaries, or at explicit final flush.
Save model.state_dict() and the stream state together to resume a session.
Bit dot products use integers. Quantization scales, geometry, phase flow
and local adaptation are floating-point operations.
"""

from __future__ import annotations

import argparse
import math
import statistics
import time
from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

HUB = 13
PORTS = (4, 10, 12, 14, 16, 22)
CRIT = 1 / math.sqrt(3)


def e8_roots() -> Tensor:
    """D8 shell and the even spinor coset, squared norm 2."""
    i, j = torch.triu_indices(8, 8, 1)
    eye = torch.eye(8, dtype=torch.float64)
    integer = torch.cat([a * eye[i] + b * eye[j] for a in (1, -1) for b in (1, -1)])
    bits = (torch.arange(256)[:, None] >> torch.arange(8)) & 1
    spin = 0.5 - bits[bits.sum(1) % 2 == 0].double()
    return torch.cat((integer, spin))


def polar(x: Tensor) -> Tensor:
    """Nearest orthogonal frame in Frobenius norm."""
    u, _, vh = torch.linalg.svd(x, full_matrices=False)
    return u @ vh


class Crystal(nn.Module):
    """Fixed P3 tensor basis; a root frame is rotated by graph modes."""

    def __init__(self) -> None:
        super().__init__()
        t = torch.arange(-1, 2)
        xyz = torch.cartesian_prod(t, t, t)
        A = ((xyz[:, None] - xyz).abs().sum(-1) == 1).double()
        L = torch.diag(A.sum(1)) - A
        v = F.normalize(
            torch.tensor(
                [[1.0, 1.0, 1.0], [1.0, 0.0, -1.0], [1.0, -2.0, 1.0]],
                dtype=torch.float64,
            ),
            dim=1,
        )
        V = torch.kron(torch.kron(v, v), v).T.contiguous()
        d = torch.tensor([0, 1, 3])
        lam = torch.cartesian_prod(d, d, d).sum(1)
        R = e8_roots()
        # Eight mutually orthogonal D8 roots, one +/- pair per coordinate plane.
        frame = R[torch.tensor([0, 28, 13, 41, 22, 50, 27, 55])] / math.sqrt(2)
        # Restriction to corners of the 0/1 tensor modes is a scaled Walsh frame.
        corners = xyz.abs().sum(1) == 3
        low = (xyz <= 0).all(1)
        w = F.normalize(V[corners][:, low], dim=0)
        basis = w @ frame
        # Helmert coordinates for the centered 4-simplex.
        tetra = torch.zeros(5, 4, dtype=torch.float64)
        for k in range(4):
            tetra[: k + 1, k] = 1
            tetra[k + 1, k] = -k - 1
        tetra = F.normalize(tetra, dim=0)
        incoming = A.tril(-1)
        incoming[:, list(PORTS)] = 0
        incoming = incoming / incoming.sum(1, keepdim=True).clamp_min(1)
        for name, value in {
            "xyz": xyz,
            "L27": L,
            "modes": V,
            "eigenvalues": lam,
            "roots": R,
            "basis": basis,
            "simplex": tetra,
            "causal": incoming,
            "ports": torch.tensor(PORTS),
        }.items():
            self.register_buffer(
                name, value.float() if value.is_floating_point() else value
            )


def pack(bits: Tensor) -> Tensor:
    """Little-endian lanes, zero-filled tail."""
    b = F.pad(bits.to(torch.uint8), (0, (-bits.shape[-1]) % 8))
    return (
        (
            b.reshape(*b.shape[:-1], -1, 8)
            << torch.arange(8, device=b.device, dtype=torch.uint8)
        )
        .sum(-1)
        .byte()
    )


class BitTernaryLinear(nn.Module):
    """Signed int8 activation planes times packed positive and negative masks.
    P = popcount(X & positive) - popcount(X & negative).
    Two's complement sign plane has coefficient -128. No float MACs in dot().
    """

    def __init__(self, weight: Tensor) -> None:
        super().__init__()
        if weight.ndim != 2 or min(weight.shape) < 1 or weight.shape[1] > 2**23:
            raise ValueError("Expected [out,in], 1 <= in <= 2^23")
        self.out_features, self.in_features = weight.shape
        w = weight.detach().float()
        g = w.abs().mean().clamp_min(1e-8)
        q = (w / g).round().clamp(-1, 1)
        self.register_buffer("gamma", g)
        self.register_buffer("pos_mask", pack(q > 0))
        self.register_buffer("neg_mask", pack(q < 0))
        self.register_buffer("tension", torch.zeros_like(w))
        self.register_buffer(
            "shifts", torch.arange(8, dtype=torch.uint8, device=w.device)
        )
        self.register_buffer(
            "pop",
            torch.tensor(
                [i.bit_count() for i in range(256)], dtype=torch.int32, device=w.device
            ),
        )

        self.register_buffer("routes", self.indices(), persistent=False)
        self.register_load_state_dict_post_hook(self._refresh)
        self.packed_only = False

    def _refresh(self, module: nn.Module, incompatible: object) -> None:
        self.routes.copy_(self.indices())

    def indices(self) -> Tensor:
        """Decode once per weight change for the integer gather kernel."""
        w = self.trits()
        i = torch.arange(self.in_features, device=w.device)
        return torch.where(
            w == 0, 2 * self.in_features, torch.where(w > 0, i, i + self.in_features)
        ).flatten()

    def indexed_dot(self, x: Tensor) -> Tensor:
        """Signed routing with a zero sentinel. The decoded cache is optional at export."""
        if x.dtype != torch.int8 or x.shape[-1] != self.in_features:
            raise ValueError("indexed_dot expects int8 [..., in_features]")
        rows = x.reshape(-1, self.in_features).T.contiguous().int()
        table = F.pad(torch.cat((rows, -rows), dim=0), (0, 0, 0, 1))
        data = table.index_select(0, self.routes)
        result = data.reshape(self.out_features, self.in_features, rows.shape[1]).sum(
            1, dtype=torch.int32
        )
        return result.T.reshape(*x.shape[:-1], self.out_features)

    def trits(self) -> Tensor:
        def unpack(a: Tensor) -> Tensor:
            return (
                ((a.unsqueeze(-1) >> self.shifts) & 1)
                .flatten(1)[:, : self.in_features]
                .to(torch.int8)
            )

        return unpack(self.pos_mask) - unpack(self.neg_mask)

    def dot(self, x: Tensor) -> Tensor:
        """Integer kernel. Temporary storage bounded by one 27-node tile in Ω."""
        if x.dtype != torch.int8 or x.shape[-1] != self.in_features:
            raise ValueError("dot expects signed int8 [..., in_features]")
        rows = x.reshape(-1, self.in_features).byte()
        if self.in_features == 8:
            planes = (rows[:, None, :] >> self.shifts[:, None]) & 1
            raw = (planes << self.shifts).sum(-1).byte()[:, :, None, None]
        else:
            raw = pack((rows[:, None, :] >> self.shifts[:, None]) & 1)[:, :, None, :]
        # popcount((X & support) XOR N) - popcount(N) = |X & P| - |X & N|.
        signed = (raw & (self.pos_mask | self.neg_mask)) ^ self.neg_mask
        count = (self.pop[signed.long()] - self.pop[self.neg_mask.long()]).sum(
            -1, dtype=torch.int32
        )
        total = (count[:, :7] << self.shifts[:7].int()[:, None]).sum(
            1, dtype=torch.int32
        ) - (count[:, 7] << 7)
        return total.reshape(*x.shape[:-1], self.out_features)

    def forward(self, x: Tensor) -> Tensor:
        scale = (
            x.abs().amax(-1, keepdim=True).clamp_min(torch.finfo(x.dtype).tiny) / 127
        )
        scale = scale.clamp_min(torch.finfo(x.dtype).tiny)
        kernel = self.dot if self.packed_only else self.indexed_dot
        return kernel((x / scale).round().clamp(-127, 127).to(torch.int8)).to(
            x.dtype
        ) * (scale * self.gamma)

    @torch.no_grad()
    def crystallize(self, delta: Tensor) -> int:
        """One well per crossing. Reset tension even at saturated rails."""
        if delta.shape != self.tension.shape:
            raise ValueError("Incompatible phase update")
        self.tension.add_(delta)
        old = self.trits()
        hit = self.tension.abs() >= CRIT
        new = (old + hit * self.tension.sign()).clamp(-1, 1)
        self.tension.masked_fill_(hit, 0)
        self.pos_mask.copy_(pack(new > 0))
        self.neg_mask.copy_(pack(new < 0))
        self.routes.copy_(self.indices())
        return int((new != old).sum().item())


class Orbit(NamedTuple):
    q: Tensor
    p: Tensor
    steps: Tensor
    energy_trace: Tensor


class AdaptiveVerlet(nn.Module):
    """Individual reversible paths with a frozen integer stopping schedule."""

    def __init__(self, steps: int = 12, dt: float = 0.055, tol: float = 2e-6) -> None:
        super().__init__()
        if steps < 1 or not 0 < dt <= 0.15 or tol < 0:
            raise ValueError("Invalid Verlet settings")
        self.limit = steps
        self.dt = dt
        self.tol = tol
        self.register_buffer("mu2", torch.ones(8))

    def energy(self, q: Tensor, p: Tensor) -> Tensor:
        return 0.5 * (
            p.square() + self.mu2 * q.square() * (q.square() - 1).square()
        ).sum(-1)

    def force(self, q: Tensor) -> Tensor:
        u = q.square()
        return -self.mu2 * q * (u - 1) * (3 * u - 1)

    def slope(self, q: Tensor) -> Tensor:
        u = q.square()
        return -self.mu2 * (15 * u.square() - 12 * u + 1)

    def step(self, q: Tensor, p: Tensor, h: float) -> tuple[Tensor, Tensor]:
        half = p + (0.5 * h) * self.force(q)
        q = q + h * half
        return q, half + (0.5 * h) * self.force(q)

    def forward(self, q: Tensor, p: Tensor, static: bool = False) -> Orbit:
        # One energy per token. A future token cannot prolong a past trajectory.
        prev = self.energy(q, p)
        trace = [prev[:, HUB]]
        active = torch.ones_like(prev, dtype=torch.bool)
        count = torch.zeros_like(prev, dtype=torch.long)
        quiet = torch.zeros_like(count)
        for _ in range(self.limit):
            a, b = self.step(q, p, self.dt)
            e = self.energy(a, b)
            calm = ((e - prev).abs() <= self.tol * (1 + prev)) & (
                (a - q).abs().amax(-1) <= math.sqrt(self.tol)
            )
            quiet = torch.where(calm, quiet + 1, 0)
            q = torch.where(active[..., None], a, q)
            p = torch.where(active[..., None], b, p)
            prev = torch.where(active, e, prev)
            trace.append(prev[:, HUB])
            count = count + active
            active = active & (quiet < 2)
            if not static and not bool(active.any()):
                break
        return Orbit(q, p, count, torch.stack(trace))

    def inverse_local(self, end: Orbit, dq: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Inverse kicks and drift with local phase covector transport.
        No trajectory tape. Only current phase, cotangent and step counts.
        """
        q, p, count, _ = end
        dp = torch.zeros_like(dq)
        h = self.dt
        for i in reversed(range(int(count.max().item()))):
            use = (count > i)[..., None]
            a, b = self.step(q, p, -h)
            u = dq + 0.5 * h * self.slope(q) * dp
            v = dp + h * u
            u = u + 0.5 * h * self.slope(a) * v
            q, p, dq, dp = (
                torch.where(use, new, old)
                for new, old in ((a, q), (b, p), (u, dq), (v, dp))
            )
        return q, p, dq


class OmegaState(NamedTuple):
    hub_state: Tensor
    level729: Tensor
    level19683: Tensor
    e8: Tensor
    vacuum: Tensor
    pending: Tensor
    used: int
    cell: int

    def bytes(self) -> int:
        return sum(a.numel() * a.element_size() for a in self[:6]) + 16


class CellResult(NamedTuple):
    y: Tensor
    orbit: Orbit
    drive: Tensor
    center: Tensor
    paired: Tensor
    hidden: Tensor
    keys: Tensor


class KretovPleroma27Omega(nn.Module):
    """Causal cell transducer. All learned quantities are mutable local buffers.
    Use compile_cell() for the fixed-shape tensor program. The stream scheduler
    handles ragged chunks and eager adaptive exits outside the compiled graph.
    """

    def __init__(
        self,
        steps: int = 12,
        dt: float = 0.055,
        tol: float = 2e-6,
        port_limit: float = 0.35,
        lr: float = 0.75,
    ) -> None:
        super().__init__()
        if not 0 < lr <= 1 or not 0 < port_limit < math.inf:
            raise ValueError("Invalid learning rate or port limit")
        self.crystal = Crystal()
        c = self.crystal
        self.flow = AdaptiveVerlet(steps, dt, tol)
        self.register_buffer("P34", c.basis[:4].clone())
        self.register_buffer("memory", torch.zeros(8, 13))
        self.mix = BitTernaryLinear(c.basis.roll(1, 0))
        self.port_limit = port_limit
        self.lr = lr
        self._compiled: Callable[..., CellResult] | None = None
        idx = torch.arange(27)
        allowed = (idx[:, None] > idx[None, :]) & ~torch.isin(idx, c.ports)[None, :]
        prev = torch.where(allowed, idx, -1).topk(2, dim=1).values
        self.register_buffer(
            "history", torch.where(allowed, idx, -1).topk(3, dim=1).values.clamp_min(0)
        )
        self.register_buffer("prev", prev.clamp_min(0))
        self.register_buffer(
            "delta",
            ((idx - prev[:, 0]) / (prev[:, 0] - prev[:, 1]).clamp_min(1)).float()[
                :, None
            ],
        )
        self.register_buffer("hub_mask", (idx == HUB)[:, None].float())

    @property
    def P43(self) -> Tensor:
        return self.P34.T

    def compile_cell(self, backend: str = "inductor") -> None:
        """Compile a whole cell; static masked loop gives the same stopping map."""
        self._compiled = torch.compile(
            self.static_cell, backend=backend, fullgraph=True
        )

    def initial_state(self, batch: int = 1) -> OmegaState:
        if batch < 1:
            raise ValueError("Batch must be positive")
        z = self.P34.new_zeros
        return OmegaState(
            z(batch, 8),
            z(batch, 8),
            z(batch, 8),
            z(batch, 8),
            z(batch, 3, 8),
            z(batch, 27, 8),
            0,
            0,
        )

    def shield(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Quarantine ports on arrival. Pair deviations only on cell closure.
        Linear prediction uses the last two non-port samples. The even mode
        feeds the next hub; the bounded odd mode is separate hidden memory.
        """
        ports = self.crystal.ports
        # Robust innovation gate on the non-port backbone. Never reference
        # an incoming raw port, even when estimating the next port baseline.
        baseline = x[:, self.history].median(dim=2).values
        guarded = torch.where((x - baseline).abs() > 2 * self.port_limit, baseline, x)
        i, j = self.prev[ports].unbind(1)
        a = guarded.index_select(1, i)
        b = guarded.index_select(1, j)
        pred = a + self.delta[ports] * (a - b)
        residual = x.index_select(1, ports) - pred
        left, right = residual[:, :3], residual[:, 3:].flip(1)
        even = 0.5 * (left + right)
        odd = 0.5 * (left - right)
        limit = self.port_limit
        filtered = guarded.index_copy(1, ports, pred + residual.clamp(-limit, limit))
        return filtered, even.clamp(-limit, limit).mean(1), torch.tanh(odd)

    def cell_kernel(self, x: Tensor, hub: Tensor, static: bool) -> CellResult:
        c = self.crystal
        clean, paired, hidden = self.shield(x)
        # Ports have no outgoing paths before antipodal completion.
        drive = torch.tanh(
            clean + 0.25 * (c.causal @ clean) + self.hub_mask * hub[:, None, :]
        )
        q0 = torch.tanh(drive + 0.25 * self.mix(drive))
        orbit = self.flow(q0, torch.zeros_like(q0), static)
        q = orbit.q
        latent = q @ self.P43
        keys = torch.cat((clean, latent, torch.ones_like(q[..., :1])), dim=-1)
        y = clean + 0.125 * q + F.linear(keys, self.memory)
        # Closed-cell pooling is never used to predict inside the same cell.
        pool = drive.index_fill(1, c.ports, 0).sum(1) / 21
        center = q[:, HUB] + 0.25 * pool
        return CellResult(y, orbit, drive, center, paired, hidden, keys)

    def static_cell(self, x: Tensor, hub: Tensor) -> CellResult:
        return self.cell_kernel(x, hub, True)

    def _run(self, x: Tensor, hub: Tensor) -> CellResult:
        if self._compiled is not None:
            return self._compiled(x, hub)
        return self.cell_kernel(x, hub, False)

    def close(self, r: CellResult, s: OmegaState) -> OmegaState:
        """27 samples -> 27 cells -> 27 supercells -> E8 root response."""
        n = (s.cell + 1) % 729
        local = torch.tanh(r.center + r.paired)
        a = s.level729 + local / 27
        b, e = s.level19683, s.e8
        if n % 27 == 0:
            b = b + a / 27
            a = torch.zeros_like(a)
            if n == 0:
                roots = self.crystal.roots
                e = torch.tanh(0.875 * e + torch.tanh(b @ roots.T) @ roots / 60)
                b = torch.zeros_like(b)
        # R^4 -> zero-sum subspace in R^5 -> R^4, tied partial isometry.
        z = (local + a + b + e) @ self.P43
        vertices = z @ self.crystal.simplex.T
        feedback = torch.tanh(vertices) @ self.crystal.simplex @ self.P34
        hub = torch.tanh(0.5 * s.hub_state + 0.25 * local + 0.25 * feedback)
        return OmegaState(
            hub,
            a,
            b,
            e,
            0.5 * s.vacuum + 0.5 * r.hidden,
            torch.zeros_like(s.pending),
            0,
            n,
        )

    def _check(self, x: Tensor, s: OmegaState) -> None:
        if x.ndim != 3 or x.size(2) != 8 or x.size(0) != s.pending.size(0):
            raise ValueError("Expected [batch,time,8] with stable batch size")
        if (
            x.device != self.P34.device
            or x.dtype != self.P34.dtype
            or s.pending.device != x.device
            or s.pending.dtype != x.dtype
        ):
            raise ValueError("Match state, model and input dtype/device")
        if not 0 <= s.used < 27 or not 0 <= s.cell < 729:
            raise ValueError("Invalid counters")

    @torch.no_grad()
    def stream(
        self, x: Tensor, state: OmegaState | None = None
    ) -> tuple[Tensor, OmegaState]:
        """O(1) carry. Recompute a partial prefix without committing padding."""
        s = self.initial_state(x.size(0)) if state is None else state
        self._check(x, s)
        out = torch.empty_like(x)
        start = 0
        while start < x.size(1):
            k = s.used
            take = min(27 - k, x.size(1) - start)
            tile = s.pending.clone()
            tile[:, k : k + take] = x[:, start : start + take]
            r = self._run(tile, s.hub_state)
            out[:, start : start + take] = r.y[:, k : k + take]
            s = (
                self.close(r, s)
                if k + take == 27
                else s._replace(pending=tile, used=k + take)
            )
            start += take
        return out, s

    def forward(self, x: Tensor) -> Tensor:
        return self.stream(x)[0]

    @torch.no_grad()
    def _adapt(self, r: CellResult, target: Tensor, n: int) -> int:
        """Local MSE phase transport, gated trits, orthogonal Hebb and delta rule.
        Local phase derivative holds step schedule and quantized input fixed.
        No derivative through cell boundaries or through the integer quantizer.
        """
        err = target - r.y[:, :n]
        adj = torch.zeros_like(r.orbit.q)
        adj[:, :n] = err @ (
            0.125 * torch.eye(8, device=err.device, dtype=err.dtype)
            + self.memory[:, 8:12] @ self.P34
        )
        q0, _, grad = self.flow.inverse_local(r.orbit, adj)
        rows = n * target.size(0)
        corr = (grad * (1 - q0.square()))[:, :n].reshape(-1, 8).T @ r.drive[
            :, :n
        ].reshape(-1, 8)
        delta = 0.25 * self.mix.gamma * corr / rows
        phase = delta / (delta.square().mean().sqrt() + 0.0001)
        flips = self.mix.crystallize(self.lr * phase)
        # Rectangular polar retraction preserves P34 @ P43 = I4.
        q = r.orbit.q[:, :n].reshape(-1, 8)
        d = err.reshape(-1, 8)
        hebb = ((q @ self.P43).T @ d) / rows
        self.P34.copy_(polar(self.P34 + 0.1 * self.lr * hebb))
        keys = r.keys[:, :n].reshape(-1, 13).clone()
        keys[:, 8:12] = q @ self.P43
        # Re-evaluate the residual after rotating the feature basis.
        d = (
            target.reshape(-1, 8)
            - keys[:, :8]
            - 0.125 * q
            - F.linear(keys, self.memory)
        )
        gram = keys.T @ keys
        gram.diagonal().add_(0.002 * rows)
        self.memory.add_(torch.linalg.solve(gram, keys.T @ d).T, alpha=self.lr)
        return flips

    @torch.no_grad()
    def online_resonator_step(
        self,
        x: Tensor,
        target: Tensor,
        state: OmegaState | None = None,
        *,
        final: bool = True,
    ) -> tuple[float, int, OmegaState]:
        """Prequential MSE, changed trits and carry. Complete tiles for continuous
        learning. final=True permits one terminal short tile and closes the stream.
        """
        s = self.initial_state(x.size(0)) if state is None else state
        self._check(x, s)
        if (
            x.shape != target.shape
            or x.dtype != target.dtype
            or x.device != target.device
            or x.numel() == 0
        ):
            raise ValueError("Nonempty matching targets required")
        if s.used or (not final and x.size(1) % 27):
            raise ValueError("Align continuing updates on cell boundaries")
        total = x.new_zeros(())
        flips = 0
        for start in range(0, x.size(1), 27):
            data = x[:, start : start + 27]
            y = target[:, start : start + 27]
            n = data.size(1)
            if not bool(torch.isfinite(data).all() & torch.isfinite(y).all()):
                raise ValueError("Finite training data required")
            r = self._run(F.pad(data, (0, 0, 0, 27 - n)), s.hub_state)
            total.add_((r.y[:, :n] - y).square().sum())
            s = self.close(r, s) if n == 27 else self.initial_state(x.size(0))
            flips += self._adapt(r, y, n)
        return float(total.item() / x.numel()), flips, s


def rss_kib() -> int | None:
    """Resident process pages on Linux, sampled separately from tensor bytes."""
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except OSError:
        return None
    return None


def signal(start: int, n: int, device: torch.device, offset: float = 0.0) -> Tensor:
    t = torch.arange(start, start + n, device=device).float()[:, None]
    j = torch.arange(8, device=device).float()
    a = t * (0.035 + 0.006 * j) + j * 0.7 + offset
    return (0.28 * a.sin() + 0.085 * (2.3 * a + 0.4).cos()).unsqueeze(0)


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def median_ms(fn: Callable[[], object], device: torch.device, reps: int) -> float:
    for _ in range(3):
        fn()
    samples = []
    for _ in range(7):
        sync(device)
        t = time.perf_counter()
        for _ in range(reps):
            fn()
        sync(device)
        samples.append((time.perf_counter() - t) * 1000 / reps)
    return statistics.median(samples)


def check(ok: bool, msg: str) -> None:
    if not ok:
        raise AssertionError(msg)


@torch.no_grad()
def self_test(m: KretovPleroma27Omega, device: torch.device) -> None:
    c = m.crystal
    close = torch.testing.assert_close
    check(c.roots.unique(dim=0).size(0) == 240, "E8 duplicate")
    close(c.roots.T @ c.roots, 60 * torch.eye(8, device=device))
    close(c.roots.square().sum(1), torch.full((240,), 2.0, device=device))
    check(int(c.L27.trace()) == 108 and not bool(c.xyz[13].any()), "Graph")
    check(torch.equal(c.ports, (c.xyz.abs().sum(1) == 1).nonzero().flatten()), "Ports")
    close(c.L27 @ c.modes, c.modes * c.eigenvalues)
    close(c.modes.T @ c.modes, torch.eye(27, device=device))
    close(m.P34 @ m.P43, torch.eye(4, device=device))
    close(c.simplex.T @ c.simplex, torch.eye(4, device=device))
    check(
        torch.equal(
            c.eigenvalues.bincount(),
            torch.tensor([1, 3, 3, 4, 6, 3, 3, 3, 0, 1], device=device),
        ),
        "Spectrum",
    )
    other = KretovPleroma27Omega().to(device)
    for name, value in m.state_dict().items():
        close(value, other.state_dict()[name], rtol=0, atol=0)
    for width in (1, 7, 8, 9, 27, 64):
        w = torch.arange(width * 11, device=device).reshape(11, width) % 3 - 1
        layer = BitTernaryLinear(w)
        x = (
            (
                torch.arange(256, device=device)[:, None]
                + torch.arange(width, device=device) * 17
            )
            % 256
            - 128
        ).to(torch.int8)
        close(layer.dot(x), (x.float() @ w.float().T).int(), rtol=0, atol=0)
        close(layer.indexed_dot(x), layer.dot(x), rtol=0, atol=0)
        check(not bool((layer.pos_mask & layer.neg_mask).any()), "Overlapping trits")
        close(
            layer(x.float()),
            layer.dot(
                (x.float() / x.float().abs().amax(1, keepdim=True) * 127)
                .nan_to_num()
                .round()
                .clamp(-127, 127)
                .to(torch.int8)
            ).float()
            * layer.gamma
            * (x.float().abs().amax(1, keepdim=True) / 127),
            atol=0.01,
            rtol=0.01,
        )
    layer = BitTernaryLinear(torch.tensor([[0.0, 1.0, -1.0]], device=device))
    check(
        layer.crystallize(0.5 * torch.ones_like(layer.tension)) == 0, "Early crossing"
    )
    check(
        layer.crystallize(0.1 * torch.ones_like(layer.tension)) == 2, "Missed crossing"
    )
    check(
        torch.equal(
            layer.dot(torch.ones(1, 3, dtype=torch.int8, device=device)),
            layer.indexed_dot(torch.ones(1, 3, dtype=torch.int8, device=device)),
        ),
        "Stale signed routes",
    )
    other.mix.load_state_dict(m.mix.state_dict())
    other.mix.packed_only = True
    x = signal(0, 95, device)
    close(other(x), m(x))

    y, state = m.stream(x)
    altered = x.clone()
    altered[:, 14:] += 3
    close(m(altered)[:, :14], y[:, :14])
    s = m.initial_state()
    out = []
    for chunk in x.split([1, 12, 1, 7, 28, 32, 14], dim=1):
        block, s = m.stream(chunk, s)
        out.append(block)
    close(y, torch.cat(out, 1))
    for a, b in zip(s, state):
        close(a, b)
    # Exact +/-2 cancellation in the delayed even channel.
    zero = torch.zeros_like(x[:, :27])
    impulse = zero.clone()
    impulse[:, 4] = 2
    impulse[:, 22] = -2
    z, zs = m.stream(impulse)
    close(z[:, HUB], zero[:, HUB])
    close(zs.hub_state, zs.hub_state * 0)
    check(float(zs.vacuum.norm()) > 0, "Lost odd mode")
    a = x[:, :27].double()
    flow = AdaptiveVerlet(tol=0.0).to(device).double()
    p = a * 0.13
    end = flow(a, p)
    q0, p0, grad = flow.inverse_local(end, end.q)
    close(q0, a, rtol=1e-10, atol=1e-12)
    close(p0, p, rtol=1e-10, atol=1e-12)
    eps = 1e-6
    numerical = (flow(a + eps, p).q.square() - flow(a - eps, p).q.square()) / (4 * eps)
    close(grad, numerical, rtol=1e-6, atol=1e-8)
    close(
        flow.energy(torch.full_like(a, CRIT), p * 0),
        torch.full_like(a[..., 0], 16 / 27),
    )
    fixed = m.static_cell(x[:, :27], s.hub_state)
    actual = m._run(x[:, :27], s.hub_state)
    close(actual.y, fixed.y)
    trace = actual.orbit.energy_trace
    print(
        f"Hub | max absolute energy drift {(trace - trace[0]).abs().max().item():.4g} | steps {int(actual.orbit.steps[0, HUB])}"
    )
    close(m.flow(zero, zero).steps, torch.full_like(zero[..., 0], 2, dtype=torch.long))
    # Exercise both carry boundaries without replaying 729 cells.
    v = m.initial_state()._replace(cell=728)
    v = m.close(actual, v)
    check(v.cell == 0 and float(v.e8.norm()) > 0, "E8 closure")
    close(v.level729, v.level729 * 0)
    close(v.level19683, v.level19683 * 0)
    print(
        "PASS  E8 / graph / packed int8 / causality / carry / ports / inverse / phase derivative"
    )


@torch.no_grad()
def online_test(device: torch.device) -> None:
    m = KretovPleroma27Omega().to(device)
    x = torch.cat([signal(i * 37, 27, device, i * 0.23) for i in range(12)])
    valid = torch.cat([signal(4000 + i * 31, 27, device, i * 0.51) for i in range(8)])

    def target(u: Tensor) -> Tensor:
        return 0.72 * u.roll(1, -1) - 0.18 * u + 0.1 * torch.sin(2 * u)

    def score(u: Tensor) -> float:
        return (m(u) - target(u)).square().mean().item()

    train0 = score(x)
    valid0 = score(valid)
    print("Online | repeated MSE | held-out MSE | trit changes")
    print(f"     0 | {train0:12.8f} | {valid0:12.8f} | -")
    for j in range(1, 4):
        _, changes, _ = m.online_resonator_step(x, target(x))
        torch.testing.assert_close(
            m.P34 @ m.P43, torch.eye(4, device=device), atol=2e-6, rtol=2e-6
        )
        train = score(x)
        val = score(valid)
        print(f"{j:6} | {train:12.8f} | {val:12.8f} | {changes}")
        if j == 1:
            check(train < train0 and val < valid0, "First update failed")
    check(val < valid0 and train < train0, "Online fit failed")
    check(all(t.grad_fn is None for t in m.buffers()), "Autograd tape")
    m.online_resonator_step(x[:, :17], target(x[:, :17]))


@torch.no_grad()
def noise_test(m: KretovPleroma27Omega, device: torch.device) -> None:
    x = signal(10, 27 * 48, device)
    ref = m(x)
    pos = torch.arange(48, device=device)
    clean = (ref - x).square().mean().item()
    print(f"Clean MSE {clean:.8g}")
    for mode in ("antipodal", "single port", "off-port"):
        noise = torch.zeros_like(x).view(48, 27, 8)
        ports = m.crystal.ports[pos % 3]
        signs = torch.where(pos[:, None] % 2 == 0, 1.0, -1.0)
        noise[pos, ports if mode != "off-port" else (pos % 3) + 1] = signs
        if mode == "antipodal":
            noise[pos, 26 - ports] = -signs
        noise = noise.view_as(x)
        noise *= torch.sqrt(x.square().mean() / noise.square().mean() * 10**0.6)
        noisy = m(x + noise)
        raw = noise.square().mean().item()
        after = (noisy - x).square().mean().item()
        hub = (noisy[:, 13::27] - ref[:, 13::27]).abs().max().item()
        print(
            f"{mode:12} -6 dB | raw {raw:.7f} | output {after:.7f} | MSE ratio {raw / after:.2f}x | hub max Δ {hub:.3g}"
        )
        check(after < raw, "Impulse attenuation")
        if mode == "antipodal":
            check(hub < 1e-5 and after < raw, "Port cancellation failed")


@torch.no_grad()
def profile(m: KretovPleroma27Omega, device: torch.device) -> None:
    layer = BitTernaryLinear(m.crystal.modes)
    x = (
        (torch.arange(27 * 128, device=device) % 256 - 128)
        .reshape(128, 27)
        .to(torch.int8)
    )
    xf = x.float()
    wt = layer.trits().float().T.contiguous()
    torch.testing.assert_close(layer.dot(x), (xf @ wt).int(), rtol=0, atol=0)
    for name, fn in [
        ("INT8 packed dot", lambda: layer.dot(x)),
        ("INT8 indexed", lambda: layer.indexed_dot(x)),
        ("scales + indexed", lambda: layer(xf)),
        ("FP32 dense dot", lambda: xf @ wt),
    ]:
        ms = median_ms(fn, device, 12)
        print(f"{name:17} 128x27x27  {ms:.5f} ms  {128000 / ms:,.0f} rows/s")
    z = torch.zeros(1, 27, 8, device=device)
    adaptive = median_ms(lambda: m.flow(z, z), device, 15)
    full = median_ms(lambda: m.flow(z, z, True), device, 15)
    print(
        f"Quiet Verlet 2/{m.flow.limit} steps | adaptive {adaptive:.4f} ms | masked full {full:.4f} ms | {full / adaptive:.2f}x"
    )


@torch.no_grad()
def stream_test(m: KretovPleroma27Omega, device: torch.device, tokens: int) -> None:
    chunk = 729
    warm = signal(0, chunk, device)
    m(warm)
    s = m.initial_state()
    size = s.bytes()
    checksum = warm.new_zeros(())
    rss0 = rss_kib()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sync(device)
    t = time.perf_counter()
    print("Tokens | state bytes* | process RSS KiB | CUDA live bytes")
    logged = set()
    for start in range(0, tokens, chunk):
        n = min(chunk, tokens - start)
        y, s = m.stream(signal(start, n, device), s)
        checksum += y.double().mean().float()
        check(s.bytes() == size and 0 <= s.used < 27, "State grew")
        for milestone in (chunk, 19683, 39366, tokens):
            if start + n >= milestone and milestone not in logged:
                logged.add(milestone)
                cuda = (
                    torch.cuda.memory_allocated(device)
                    if device.type == "cuda"
                    else "-"
                )
                print(f"{start + n:6} | {size:12} | {rss_kib()!s:>15} | {cuda}")
    sync(device)
    elapsed = time.perf_counter() - t
    check(
        bool(torch.isfinite(checksum))
        and s.cell == (tokens // 27) % 729
        and s.used == tokens % 27,
        "Stream",
    )
    check(float(s.e8.norm()) > 0, "Inactive E8")
    print(f"* tensor payload + two int64 counters. RSS before loop {rss0} KiB.")
    print(
        f"{tokens / elapsed:,.0f} tokens/s | {elapsed:.3f} s | checksum {checksum.item():.7g}"
    )
    if device.type == "cuda":
        print(f"CUDA peak allocated {torch.cuda.max_memory_allocated(device)} bytes")


def main() -> None:
    cli = argparse.ArgumentParser(description="Kretov PLEROMA-27 Ω")
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--tokens", type=int, default=52488)
    cli.add_argument("--threads", type=int, default=1)
    cli.add_argument("--test-only", action="store_true")
    cli.add_argument(
        "--packed",
        action="store_true",
        help="Use XOR/POPCNT instead of decoded integer gathers",
    )
    cli.add_argument("--compile", action="store_true")
    cli.add_argument("--backend", default="aot_eager")
    args = cli.parse_args()
    if args.tokens < 50000 or args.threads < 1:
        cli.error("--tokens >= 50000, --threads >= 1")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    m = KretovPleroma27Omega().to(device).eval()
    print(
        f"Kretov PLEROMA-27 Ω | torch {torch.__version__} | {device} | threads {args.threads}"
    )
    m.mix.packed_only = args.packed
    if args.compile:
        m.compile_cell(args.backend)
    self_test(m, device)
    online_test(device)
    noise_test(m, device)
    if not args.test_only:
        profile(m, device)
        stream_test(m, device, args.tokens)


if __name__ == "__main__":
    main()
