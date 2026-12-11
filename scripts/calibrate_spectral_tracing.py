#!/usr/bin/env python3
"""Offline calibration for Spectral Tracing (arXiv:2612.12113, Appendix B.2) on MiniMax-H3.

Implements Eqs. S2 (ring power), S4 (reliable rings), S5 (per-side affine VAE map) and
S8 (correlation length) and writes the JSON consumed by tela::model::spectral::Calib::parse_json.

Array indexing convention: every per-ring array (m_omega, sigma_omega, eps_omega, ell) is
indexed DIRECTLY by ring omega (length omega_max + 1). Rings 0 and 1 are unused by the method
and hold neutral fillers (m=0, sigma=1, eps=0, ell=1). Per-side arrays (a, lambda) are indexed
by position in `w_rings`; `r_cov` is the row-major |W|x|W| residual covariance.

Modes:
  --self-test                       pure numpy, no torch/GPU: synthetic end-to-end check.
  --precomputed-dir DIR             refit from per-sample .npz ring-power records (CPU only).
  --videos-dir / --latents-dir DIR  --vae-backend comfyui: run the real VAE (h3box, GPU), resumable.

Eq. (2): T_delta(P) = 1 / (1 + sqrt(delta / (P (1 + P - delta)))); Eq. (S3): F(t) is its exact
inverse; q(t) = ((1-t)/t)^2 (used by Eq. S4) is `snr_gain`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = 1
LAMBDA_MIN = 0.05
RIDGE = 1e-6
ELL_LO, ELL_HI = 0.05, 20.0
OMEGA_MIN = 2
TINY = 1e-30


# ----------------------------------------------------------------------------- geometry


def round_to_step(x: float, step: int) -> int:
    return max(step, int(round(x / step)) * step)


def size_for_side(side: int, full_h: int, full_w: int, step: int = 2) -> tuple[int, int]:
    """Aspect-preserving (h, w), both multiples of `step`; `side` is the shorter edge."""
    if side >= min(full_h, full_w):
        return (full_h, full_w) if side >= max(full_h, full_w) or full_h <= full_w else (full_h, full_w)
    if full_h <= full_w:
        return round_to_step(side, step), round_to_step(side * full_w / full_h, step)
    return round_to_step(side * full_h / full_w, step), round_to_step(side, step)


def candidate_sides(n_min: int, full_side: int, step: int) -> list[int]:
    sides = list(range(min(n_min, full_side), full_side, step))
    sides.append(full_side)
    return sides


# ----------------------------------------------------------------------------- Eq. S2


def ring_index(h: int, w: int) -> np.ndarray:
    fy = np.fft.fftfreq(h) * h
    fx = np.fft.fftfreq(w) * w
    return np.rint(np.hypot(fy[:, None], fx[None, :])).astype(np.int64)


def omega_max_for(h: int, w: int) -> int:
    return int(ring_index(h, w).max())


def _as_cthw(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z)
    if z.ndim == 3:
        z = z[:, None]
    if z.ndim != 4:
        raise ValueError(f"latent must be (C,T,H,W) or (C,H,W), got {z.shape}")
    return z


def ring_inner(f: np.ndarray, g: np.ndarray | None = None) -> np.ndarray:
    """<f, g>_omega for omega = 0..omega_max: mean of Re(F conj G) over C, T and the ring."""
    f = _as_cthw(f)
    ff = np.fft.fft2(f, axes=(-2, -1), norm="ortho")
    if g is None:
        cross = (ff.real**2 + ff.imag**2).mean(axis=(0, 1))
    else:
        gg = np.fft.fft2(_as_cthw(g), axes=(-2, -1), norm="ortho")
        cross = (ff * np.conj(gg)).real.mean(axis=(0, 1))
    ring = ring_index(f.shape[-2], f.shape[-1])
    n = ring.max() + 1
    sums = np.bincount(ring.ravel(), weights=cross.ravel(), minlength=n)
    cnt = np.bincount(ring.ravel(), minlength=n)
    return sums / np.maximum(cnt, 1)


def ring_powers(z: np.ndarray) -> np.ndarray:
    return ring_inner(z, None)


# ----------------------------------------------------------------------------- Eq. 2 helpers


def snr_gain(t: float) -> float:
    """q(t) = ((1 - t) / t)^2, the flow-matching signal-to-noise gain at time t."""
    t = min(max(float(t), 1e-6), 1.0 - 1e-6)
    return ((1.0 - t) / t) ** 2


def noise_floor(t: float, delta: float) -> float:
    """Eq. (S3): F(t), the exact inverse of T_delta. F(transition_time(P, delta), delta) == P."""
    if t >= 1.0:
        return math.inf
    if t <= 0.0:
        return 0.0
    q = ((1.0 - t) / t) ** 2
    if q == 0.0:
        return math.inf
    return 0.5 * (math.sqrt((1.0 - delta) ** 2 + 4.0 * delta / q) - (1.0 - delta))


def transition_time(power: float, delta: float) -> float:
    """Eq. (2): T_delta(P) = 1 / (1 + sqrt(delta / (P (1 + P - delta)))), for P > 0, 0 < delta < 1."""
    if not 0.0 < delta < 1.0:
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    p = max(float(power), TINY)
    denom = p * (1.0 + p - delta)
    if denom <= 0.0:
        raise ValueError("1 + P - delta must be > 0")
    return 1.0 / (1.0 + math.sqrt(delta / denom))


# ----------------------------------------------------------------------------- statistics


def log_power_stats(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """p: (N, R) ring powers -> (m, sigma, p_bar) per ring."""
    lp = np.log(np.maximum(p, TINY))
    ddof = 1 if p.shape[0] > 1 else 0
    return lp.mean(0), lp.std(0, ddof=ddof), p.mean(0)


def fit_ell(logp: np.ndarray, omega_max: int) -> np.ndarray:
    """Eq. S8: per-target-ring correlation length, 1D grid + golden-section, no scipy."""
    n, r = logp.shape
    ell = np.ones(r)
    rings = np.arange(OMEGA_MIN, omega_max + 1)
    if n < 3 or len(rings) < 3:
        return ell
    d = logp[:, rings] - logp[:, rings].mean(0)
    sd = d.std(0, ddof=1)
    ok = sd > 1e-12
    z = np.where(ok, d / np.where(ok, sd, 1.0), 0.0)
    with np.errstate(all="ignore"):  # macOS Accelerate raises spurious FP flags on clean data
        corr = (z.T @ z) / (n - 1)
    corr[~ok, :] = 0.0
    corr[:, ~ok] = 0.0
    lw = np.log(rings.astype(float))
    dist = np.abs(lw[:, None] - lw[None, :])
    grid = np.exp(np.linspace(math.log(ELL_LO), math.log(ELL_HI), 160))
    model = np.exp(-dist[None] / grid[:, None, None])  # (G, K, K)
    sqerr = (corr[None] - model) ** 2
    off = ~np.eye(len(rings), dtype=bool)

    def loss_at(ell_v: float, mask: np.ndarray) -> float:
        return float((((corr - np.exp(-dist / ell_v)) ** 2) * mask).sum())

    last = 1.0
    for wt in rings:
        mask = off & (rings[:, None] < wt) & (rings[None, :] < wt)
        if mask.sum() == 0:
            ell[wt] = last
            continue
        losses = (sqerr * mask[None]).sum((1, 2))
        gi = int(np.argmin(losses))
        lo, hi = grid[max(gi - 1, 0)], grid[min(gi + 1, len(grid) - 1)]
        gr = (math.sqrt(5) - 1) / 2
        c, dd = hi - gr * (hi - lo), lo + gr * (hi - lo)
        fc, fd = loss_at(c, mask), loss_at(dd, mask)
        for _ in range(40):
            if fc < fd:
                hi, dd, fd = dd, c, fc
                c = hi - gr * (hi - lo)
                fc = loss_at(c, mask)
            else:
                lo, c, fc = c, dd, fd
                dd = lo + gr * (hi - lo)
                fd = loss_at(dd, mask)
        ell[wt] = float(np.clip((lo + hi) / 2, ELL_LO, ELL_HI))
        last = ell[wt]
    ell[:OMEGA_MIN] = 1.0
    return ell


def reliable_rings(p_bar: np.ndarray, eps: np.ndarray, n: int, delta: float) -> tuple[list[int], float]:
    """Eq. S4: W_n = [2 .. omega_W], omega_W = max{omega in [2, n/2-1]: q(t_c) Pbar >= eps}."""
    half = n // 2
    t_c = transition_time(p_bar[min(half, len(p_bar) - 1)], delta)
    q = snr_gain(t_c)
    hi = max(OMEGA_MIN, half - 1)
    ok = [w for w in range(OMEGA_MIN, min(hi, len(p_bar) - 1) + 1) if q * p_bar[w] >= eps[w]]
    if ok:
        w_max = max(ok)
    else:
        print(f"warning: no reliable ring for side {n}; falling back to rings 2..{max(2, half - 2)}", file=sys.stderr)
        w_max = max(OMEGA_MIN, half - 2)
    return list(range(OMEGA_MIN, w_max + 1)), t_c


def fit_side(
    side: int, h: int, w: int, rings: list[int], d_all: np.ndarray, c_all: np.ndarray
) -> dict:
    """Eq. S5: regress c on d per ring; residual covariance R with a tiny SPD ridge."""
    n = d_all.shape[0]
    a = np.zeros(len(rings))
    lam = np.ones(len(rings))
    resid = np.zeros((n, len(rings)))
    for i, om in enumerate(rings):
        d, c = d_all[:, om], c_all[:, om]
        dc = d - d.mean()
        var = float((dc * dc).sum())
        slope = float((dc * (c - c.mean())).sum() / var) if var > 1e-12 else 1.0
        slope = max(slope, LAMBDA_MIN)
        a[i] = c.mean() - slope * d.mean()
        lam[i] = slope
        resid[:, i] = c - (a[i] + slope * d)
    rc = resid - resid.mean(0)
    with np.errstate(all="ignore"):
        cov = (rc.T @ rc) / max(n - 1, 1) + RIDGE * np.eye(len(rings))
    return {
        "side": int(side),
        "h": int(h),
        "w": int(w),
        "w_rings": [int(r) for r in rings],
        "a": a.tolist(),
        "lambda": lam.tolist(),
        "r_cov": cov.ravel().tolist(),
    }


# ----------------------------------------------------------------------------- records + fit
#
# A "record" is one calibration sample:
#   P  : ring powers of u_j = E(D(z_j))                      (omega_max+1,)
#   E  : ring numerator <u2_j - u_j, u2_j - u_j>_omega        (omega_max+1,)
#   side_<n> : ring powers of the coarse latent E(A_n(D(z_j))) for each candidate side n
# stored as .npz so the fit can be rerun on CPU without the VAE.


def make_record(u: np.ndarray, u2: np.ndarray, coarse: dict[int, np.ndarray]) -> dict[str, np.ndarray]:
    rec = {"P": ring_powers(u), "E": ring_inner(u2 - u)}
    for n, lat in coarse.items():
        rec[f"side_{n}"] = ring_powers(lat)
    return rec


def fit_calibration(
    records: list[dict[str, np.ndarray]],
    *,
    full_h: int,
    full_w: int,
    n_min: int = 30,
    delta_step: int = 2,
    delta_calib: float = 0.01,
    model_tag: str = "h3_video_vae",
) -> dict:
    if not records:
        raise ValueError("no calibration records")
    full_side = min(full_h, full_w)
    p = np.stack([r["P"] for r in records])
    e_num = np.stack([r["E"] for r in records])
    omega_max = p.shape[1] - 1
    m, sigma, p_bar = log_power_stats(p)
    eps = e_num.sum(0) / np.maximum(p.sum(0), TINY)
    ell = fit_ell(np.log(np.maximum(p, TINY)), omega_max)
    for arr, fill in ((m, 0.0), (sigma, 1.0), (eps, 0.0)):
        arr[:OMEGA_MIN] = fill
    d_all = np.log(np.maximum(p, TINY)) - m

    sides = []
    for n in candidate_sides(n_min, full_side, delta_step):
        h, w = size_for_side(n, full_h, full_w, delta_step)
        rings, _ = reliable_rings(p_bar, eps, n, delta_calib)
        key = f"side_{n}"
        if n == full_side:
            c_all = d_all  # identity map: the coarse latent IS the full-res latent
        else:
            if key not in records[0]:
                raise KeyError(f"records lack coarse ring powers for side {n}")
            cp = np.stack([r[key] for r in records])
            width = max(cp.shape[1], omega_max + 1)
            cp = np.pad(cp, ((0, 0), (0, width - cp.shape[1])), constant_values=TINY)
            c_all = np.log(np.maximum(cp, TINY))[:, : omega_max + 1] - m
        rings = [r for r in rings if r <= c_all.shape[1] - 1]
        sides.append(fit_side(n, h, w, rings, d_all, c_all))

    return {
        "version": SCHEMA_VERSION,
        "model_tag": model_tag,
        "full_h": int(full_h),
        "full_w": int(full_w),
        "full_side": int(full_side),
        "delta_step": int(delta_step),
        "delta_calib": float(delta_calib),
        "num_samples": len(records),
        "m_omega": m.tolist(),
        "sigma_omega": sigma.tolist(),
        "eps_omega": eps.tolist(),
        "ell": ell.tolist(),
        "sides": sides,
    }


# ----------------------------------------------------------------------------- validation

_TOP_KEYS = (
    "version model_tag full_h full_w full_side delta_step delta_calib num_samples "
    "m_omega sigma_omega eps_omega ell sides"
).split()
_SIDE_KEYS = "side h w w_rings a lambda r_cov".split()


def validate_calib(d: dict) -> list[str]:
    """Return a list of schema/numeric problems (empty list == valid)."""
    bad: list[str] = []
    for k in _TOP_KEYS:
        if k not in d:
            bad.append(f"missing key {k}")
    if bad:
        return bad
    if d["version"] != SCHEMA_VERSION:
        bad.append("version != 1")
    n_om = len(d["m_omega"])
    for k in ("sigma_omega", "eps_omega", "ell"):
        if len(d[k]) != n_om:
            bad.append(f"{k} length {len(d[k])} != {n_om}")
    for k in ("m_omega", "sigma_omega", "eps_omega", "ell"):
        if not np.all(np.isfinite(d[k])):
            bad.append(f"{k} not finite")
    if any(s <= 0 for s in d["sigma_omega"]):
        bad.append("sigma_omega must be > 0")
    if any(v <= 0 for v in d["ell"]):
        bad.append("ell must be > 0")
    last = -1
    for s in d["sides"]:
        for k in _SIDE_KEYS:
            if k not in s:
                bad.append(f"side missing {k}")
        if bad:
            return bad
        if s["side"] <= last:
            bad.append("sides not strictly increasing")
        last = s["side"]
        nr = len(s["w_rings"])
        if nr == 0 or len(s["a"]) != nr or len(s["lambda"]) != nr or len(s["r_cov"]) != nr * nr:
            bad.append(f"side {s['side']}: inconsistent lengths")
            continue
        if s["h"] % d["delta_step"] or s["w"] % d["delta_step"]:
            bad.append(f"side {s['side']}: h/w not multiples of delta_step")
        if max(s["w_rings"]) >= n_om:
            bad.append(f"side {s['side']}: w_rings exceed ring arrays")
        if not (np.all(np.isfinite(s["a"])) and np.all(np.isfinite(s["lambda"])) and np.all(np.isfinite(s["r_cov"]))):
            bad.append(f"side {s['side']}: non-finite values")
            continue
        if min(s["lambda"]) < LAMBDA_MIN - 1e-12:
            bad.append(f"side {s['side']}: lambda below {LAMBDA_MIN}")
        r = np.array(s["r_cov"]).reshape(nr, nr)
        if not np.allclose(r, r.T, atol=1e-9):
            bad.append(f"side {s['side']}: r_cov not symmetric")
        try:
            np.linalg.cholesky(r)
        except np.linalg.LinAlgError:
            bad.append(f"side {s['side']}: r_cov not SPD")
    if d["sides"] and d["sides"][-1]["side"] != d["full_side"]:
        bad.append("last side != full_side")
    return bad


# ----------------------------------------------------------------------------- Algorithm 1 mirror


def estimate_full_log_power(side: dict, calib: dict, coarse_logp: np.ndarray, target_ring: int) -> float:
    """Invert the per-side affine map on W_n, then extrapolate log P along log omega to `target_ring`."""
    rings = np.array(side["w_rings"])
    a, lam = np.array(side["a"]), np.array(side["lambda"])
    m = np.array(calib["m_omega"])[rings]
    c = coarse_logp[rings] - np.array(calib["m_omega"])[rings]
    log_p = m + (c - a) / lam
    if len(rings) < 2:
        return float(log_p[-1])
    slope, icpt = np.polyfit(np.log(rings.astype(float)), log_p, 1)
    return float(icpt + slope * math.log(max(target_ring, 1)))


def plan_transitions(calib: dict, coarse_by_side: dict[int, np.ndarray], delta: float) -> list[float]:
    """Python mirror of Algorithm 1: for each side n_i -> n_{i+1} the (descending) flow time at
    which the estimated power of the first new ring (n_{i+1}/2) crosses the noise floor."""
    out: list[float] = []
    prev = 1.0
    sides = calib["sides"]
    for cur, nxt in zip(sides[:-1], sides[1:]):
        lp = np.log(np.maximum(coarse_by_side[cur["side"]], TINY))
        est = estimate_full_log_power(cur, calib, lp, nxt["side"] // 2)
        t = min(transition_time(math.exp(est), delta), prev)
        out.append(t)
        prev = t
    return out


# ----------------------------------------------------------------------------- synthetic self-test


def fourier_resize(z: np.ndarray, h: int, w: int) -> np.ndarray:
    """Ideal low-pass (area-downsample surrogate): keep the central h x w frequency block."""
    hh, ww = z.shape[-2:]
    f = np.fft.fftshift(np.fft.fft2(z, axes=(-2, -1), norm="ortho"), axes=(-2, -1))
    y0, x0 = (hh - h) // 2, (ww - w) // 2
    f = f[..., y0 : y0 + h, x0 : x0 + w] * math.sqrt((h * w) / (hh * ww))
    return np.fft.ifft2(np.fft.ifftshift(f, axes=(-2, -1)), axes=(-2, -1), norm="ortho").real


def synth_latent(rng: np.random.Generator, c: int, t: int, h: int, w: int) -> tuple[np.ndarray, float, float]:
    """Power-law latent: P(omega) = A^2 * omega^-s, per-sample random A and s."""
    s = rng.uniform(1.2, 3.0)
    log_a2 = rng.uniform(math.log(3.0), math.log(300.0))
    ring = ring_index(h, w).astype(float)
    filt = np.exp(0.5 * log_a2) * np.maximum(ring, 1.0) ** (-s / 2)
    spec = np.fft.fft2(rng.standard_normal((c, t, h, w)), axes=(-2, -1), norm="ortho") * filt
    return np.fft.ifft2(spec, axes=(-2, -1), norm="ortho").real, s, log_a2


def simulate_vae_roundtrip(z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """E(D(z)): mild high-frequency loss + small noise (so round-trips differ slightly)."""
    h, w = z.shape[-2:]
    ring = ring_index(h, w).astype(float)
    atten = 1.0 / (1.0 + (ring / (0.9 * ring.max())) ** 4)
    out = np.fft.ifft2(np.fft.fft2(z, axes=(-2, -1), norm="ortho") * atten, axes=(-2, -1), norm="ortho").real
    return out + 0.01 * z.std() * rng.standard_normal(z.shape)


def simulate_coarse_encode(z: np.ndarray, n: int, full_side: int, h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """E(A_n(D(z))): area-downsample + non-scale-equivariant gain shift + tiny noise."""
    lat = fourier_resize(z, h, w) * (n / full_side) ** -0.25
    return lat + 0.01 * lat.std() * rng.standard_normal(lat.shape)


def run_self_test(out_path: Path, n_samples: int = 64, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    c, t, fh, fw = 24, 4, 46, 80
    full_side, step = min(fh, fw), 2
    sides = [n for n in candidate_sides(30, full_side, step) if n != full_side]
    records, truth = [], []
    for _ in range(n_samples):
        z, s, la = synth_latent(rng, c, t, fh, fw)
        u = simulate_vae_roundtrip(z, rng)
        u2 = simulate_vae_roundtrip(u, rng)
        coarse = {}
        for n in sides:
            h, w = size_for_side(n, fh, fw, step)
            coarse[n] = simulate_coarse_encode(u, n, full_side, h, w, rng)
        records.append(make_record(u, u2, coarse))
        truth.append((s, la))
    calib = fit_calibration(records, full_h=fh, full_w=fw, n_min=30, delta_step=step)
    out_path.write_text(json.dumps(calib, indent=1))
    reloaded = json.loads(out_path.read_text())
    problems = validate_calib(reloaded)
    if problems:
        raise SystemExit("self-test FAILED schema: " + "; ".join(problems))

    # Algorithm 1 ordering: high-detail samples must expand earlier than low-detail ones.
    first_t = []
    for r in records:
        coarse_by_side = {n: r[f"side_{n}"] for n in sides}
        coarse_by_side[full_side] = r["P"]
        first_t.append(plan_transitions(reloaded, coarse_by_side, reloaded["delta_calib"])[0])
    detail = np.array([la - s * math.log(23) for s, la in truth])  # true log P at ring 23
    order = np.argsort(detail)
    q = max(n_samples // 4, 1)
    low_t, high_t = float(np.mean(np.array(first_t)[order[:q]])), float(np.mean(np.array(first_t)[order[-q:]]))
    corr = float(np.corrcoef(detail, first_t)[0, 1])
    print(f"self-test: samples={n_samples} sides={[s['side'] for s in reloaded['sides']]}")
    print(f"self-test: first-transition t  low-detail={low_t:.3f}  high-detail={high_t:.3f}  corr(detail,t)={corr:.3f}")
    if not high_t > low_t + 0.02 or corr < 0.5:
        raise SystemExit("self-test FAILED: high-detail samples did not expand earlier")
    print(f"self-test: OK -> {out_path}")
    return reloaded


# ----------------------------------------------------------------------------- real backends


def load_precomputed(path: Path) -> list[dict[str, np.ndarray]]:
    files = sorted(path.glob("*.npz"))
    if not files:
        raise SystemExit(f"no .npz records in {path}")
    return [{k: v for k, v in np.load(f).items()} for f in files]


class ComfyVae:
    """Thin adapter over a ComfyUI VAE; torch/comfy are imported lazily (h3box only, GPU)."""

    def __init__(self, vae_path: str, comfy_dir: str | None):
        if comfy_dir:
            sys.path.insert(0, comfy_dir)
        import torch  # type: ignore  # noqa: PLC0415
        import comfy.sd  # type: ignore  # noqa: PLC0415
        import comfy.utils  # type: ignore  # noqa: PLC0415

        self.torch = torch
        self.vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))

    def decode(self, z: np.ndarray) -> Any:
        lat = self.torch.from_numpy(_as_cthw(z)[None].astype(np.float32))
        with self.torch.no_grad():
            out = self.vae.decode(lat)
        return out[0] if out.ndim == 5 else out  # (T, H, W, 3) in [0, 1]

    def encode(self, px: Any) -> np.ndarray:
        if px.ndim == 5 and px.shape[0] == 1:
            px = px[0]
        with self.torch.no_grad():
            z = self.vae.encode(px)  # comfy crops dims (1, 2): needs 4D (T, H, W, 3)
        if z.ndim == 5:
            z = z[0]
        return z.float().cpu().numpy()  # (C, T, h, w)

    def area_down(self, px: Any, h_px: int, w_px: int) -> Any:
        if px.ndim == 5 and px.shape[0] == 1:
            px = px[0]
        with self.torch.no_grad():
            x = self.torch.nn.functional.interpolate(px.permute(0, 3, 1, 2), size=(h_px, w_px), mode="area")
            return x.permute(0, 2, 3, 1).contiguous()  # (T, h_px, w_px, 3)


def load_latent_file(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path)
    if path.suffix == ".npz":
        d = np.load(path)
        return d["latent"] if "latent" in d else d[d.files[0]]
    raise SystemExit(f"unsupported latent file {path} (use .npy/.npz)")


def encode_video_file(vae: ComfyVae, path: Path, frames: int, hw_px: tuple[int, int]) -> np.ndarray:
    import cv2  # noqa: PLC0415

    cap = cv2.VideoCapture(str(path))
    imgs = []
    while len(imgs) < frames:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(cv2.resize(bgr, (hw_px[1], hw_px[0]), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        imgs.append(rgb.astype(np.float32) / 255.0)
    if not imgs:
        raise SystemExit(f"could not read frames from {path}")
    return vae.encode(vae.torch.from_numpy(np.stack(imgs)))


def run_comfyui(args: argparse.Namespace) -> list[dict[str, np.ndarray]]:
    vae = ComfyVae(args.vae_path, args.comfy_dir)
    src = Path(args.latents_dir or args.videos_dir)
    files = sorted(p for p in src.iterdir() if p.is_file())
    if args.max_samples:
        files = files[: args.max_samples]
    work = Path(args.work_dir or (str(args.out) + ".work"))
    work.mkdir(parents=True, exist_ok=True)
    step = args.delta_step
    full_side = min(args.full_h, args.full_w)
    sides = [n for n in candidate_sides(args.n_min, full_side, step) if n != full_side]
    records = []
    for i, f in enumerate(files):
        ckpt = work / f"sample_{i:05d}.npz"
        if ckpt.exists():
            records.append({k: v for k, v in np.load(ckpt).items()})
            continue
        z = load_latent_file(f) if args.latents_dir else encode_video_file(
            vae, f, args.frames, (args.full_h * 16, args.full_w * 16))
        px = vae.decode(z)  # D(z_j)
        u = vae.encode(px)  # E(D(z_j))
        u2 = vae.encode(vae.decode(u))  # E(D(u_j))
        coarse = {}
        for n in sides:
            h, w = size_for_side(n, args.full_h, args.full_w, step)
            coarse[n] = vae.encode(vae.area_down(px, h * 16, w * 16))  # E(A_n(D(z_j)))
        rec = make_record(u, u2, coarse)
        np.savez(ckpt, **rec)
        records.append(rec)
        print(f"[{i + 1}/{len(files)}] {f.name} checkpointed -> {ckpt}", file=sys.stderr)
    return records


# ----------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true", help="synthetic CPU-only end-to-end check")
    ap.add_argument("--precomputed-dir", help="dir of per-sample .npz ring-power records")
    ap.add_argument("--videos-dir")
    ap.add_argument("--latents-dir")
    ap.add_argument("--vae-backend", choices=["comfyui"], default=None)
    ap.add_argument("--vae-path", help="H3 Video/Image VAE weights (comfyui backend)")
    ap.add_argument("--comfy-dir", help="ComfyUI checkout to import comfy.* from")
    ap.add_argument("--work-dir", help="checkpoint dir for resume (default <out>.work)")
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--frames", type=int, default=25, help="frames read per video (comfyui)")
    ap.add_argument("--full-h", type=int, default=46, help="full latent height (720p: 46)")
    ap.add_argument("--full-w", type=int, default=80, help="full latent width (720p: 80)")
    ap.add_argument("--n-min", type=int, default=30)
    ap.add_argument("--delta-step", type=int, default=2)
    ap.add_argument("--delta-calib", type=float, default=0.01)
    ap.add_argument("--model-tag", default="h3_video_vae", help="h3_video_vae | h3_image_vae")
    ap.add_argument("--save-records-dir", help="also dump the fitted records as .npz")
    ap.add_argument("-o", "--out", default="spectral_calib.json")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        out = Path(args.out) if args.out != "spectral_calib.json" else Path(tempfile.mkdtemp(prefix="spectral_selftest_")) / "calib.json"
        run_self_test(out)
        return 0
    if args.precomputed_dir:
        records = load_precomputed(Path(args.precomputed_dir))
    elif (args.videos_dir or args.latents_dir) and args.vae_backend == "comfyui":
        if not args.vae_path:
            raise SystemExit("--vae-path is required for --vae-backend comfyui")
        records = run_comfyui(args)
    else:
        raise SystemExit("choose --self-test, --precomputed-dir, or --videos-dir/--latents-dir with --vae-backend comfyui")
    if args.save_records_dir:
        Path(args.save_records_dir).mkdir(parents=True, exist_ok=True)
        for i, r in enumerate(records):
            np.savez(Path(args.save_records_dir) / f"rec_{i:05d}.npz", **r)
    calib = fit_calibration(
        records, full_h=args.full_h, full_w=args.full_w, n_min=args.n_min,
        delta_step=args.delta_step, delta_calib=args.delta_calib, model_tag=args.model_tag)
    problems = validate_calib(calib)
    if problems:
        raise SystemExit("calibration invalid: " + "; ".join(problems))
    Path(args.out).write_text(json.dumps(calib, indent=1))
    print(f"wrote {args.out} ({len(records)} samples, {len(calib['sides'])} sides)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
