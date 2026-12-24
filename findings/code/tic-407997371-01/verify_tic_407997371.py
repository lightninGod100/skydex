#!/usr/bin/env python3
"""Reproduce the main numbers for TIC 407997371.01 (P = 13.885997 d).

Downloads two public light curves from MAST (SPOC 2-min Sector 42, TESS-SPOC 200-s Sector 70), then:
  1. Reports the data gap and momentum-dump flags just before the Sector 42 transit.
  2. Measures the depth of each of the three transits and tests that they agree.
  3. Re-tests the Sector 42 dip using only data after ingress (constant, line and egress-step baselines).
  4. Checks for extra dips at half the period.
  5. Fits the three transits together (least squares, circular orbit, TIC stellar density prior).

From the small files next to this script it also:
  6. Tests the 23 Gaia DR4 velocities for constancy, for a field-of-view offset, and for an orbit at P.
  7. Averages the five saved TRICERATOPS runs and prints every scenario.
  8. Predicts upcoming transits as UTC arrival times at Earth's centre.

Not redone here: the MCMC posteriors, the TRICERATOPS simulations, the pixel-offset fits, the 686-star comparison
and the archival-image check. Their results are quoted in the finding. Steps 2, 4 and 5 use a simpler noise estimate
and optimiser than the published analysis, so expect small differences (each line prints the published value).

Dependencies: numpy, scipy, astropy, requests
"""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import numpy as np
import requests
from astropy import units as u
from astropy.coordinates import SkyCoord, get_body_barycentric
from astropy.io import fits
from astropy.time import Time
from scipy.ndimage import median_filter
from scipy.optimize import brentq, least_squares
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
MAST = "https://mast.stsci.edu/api/v0.1/Download/file?uri="
URIS = {
    42: "mast:TESS/product/tess2021232031932-s0042-0000000407997371-0213-s_lc.fits",
    70: "mast:HLSP/tess-spoc/s0070/target/0000/0004/0799/7371/"
        "hlsp_tess-spoc_tess_phot_0000000407997371-s0070_tess_v1_lc.fits",
}
# Published joint-fit medians (BTJD = BJD_TDB - 2457000)
P, T0, K, B, RHO = 13.885997, 3211.21247, 0.04976, 0.547, 5.393
R_STAR, M_STAR = 0.429191, 0.424002  # solar units, TIC v8.2
RHO_PRIOR = (5.363, 0.27)  # stellar density, solar units
LIMB = (0.25, 0.30)  # quadratic limb darkening
EVENTS = {"S42": (42, -54), "S70 first": (70, 0), "S70 second": (70, 1)}  # sector, orbit number
DESAT = 32  # TESS quality bit: reaction-wheel desaturation (momentum dump)

# Equal-area points covering the planet's disc, used to integrate the starlight it blocks
_n = 300
_r = np.sqrt((np.arange(_n) + 0.5) / _n)
_a = np.arange(_n) * np.pi * (3 - np.sqrt(5))
DISC_X, DISC_Y = _r * np.cos(_a), _r * np.sin(_a)


def a_over_rstar(rho: float, period: float) -> float:
    return (rho * (period / 365.25) ** 2) ** (1 / 3) * 215.03


def transit(t: np.ndarray, tc: float, k: float, b: float, rho: float, period: float, exp: float) -> np.ndarray:
    """Fractional flux change (<= 0) for a circular orbit, averaged over the exposure time."""
    a = a_over_rstar(rho, period)
    out = np.zeros(len(t))
    for shift in (np.arange(5) - 2) / 5 * exp:
        phase = 2 * np.pi * (t + shift - tc) / period
        x, y = a * np.sin(phase), b * np.cos(phase)
        near = np.where((np.hypot(x, y) < 1 + k) & (np.cos(phase) > 0))[0]
        r2 = (x[near, None] + k * DISC_X) ** 2 + (y[near, None] + k * DISC_Y) ** 2
        mu = np.sqrt(np.clip(1 - r2, 0, None))
        light = np.where(r2 < 1, 1 - LIMB[0] * (1 - mu) - LIMB[1] * (1 - mu) ** 2, 0.0)
        out[near] -= k**2 * light.mean(1) / (1 - LIMB[0] / 3 - LIMB[1] / 6) / 5
    return out


def duration_h(k: float, b: float, rho: float, period: float) -> float:
    return period / np.pi * np.arcsin(np.sqrt((1 + k) ** 2 - b**2) / a_over_rstar(rho, period)) * 24


def mad(x: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def load(sector: int) -> dict:
    r = requests.get(MAST + URIS[sector], timeout=120)
    r.raise_for_status()
    with fits.open(io.BytesIO(r.content), memmap=False) as hdul:
        d = hdul[1].data
        time, quality = np.array(d["TIME"], float), np.array(d["QUALITY"], int)
        flux = {c: np.array(d[c], float) for c in ("PDCSAP_FLUX", "SAP_FLUX")}
    ok = np.isfinite(time) & np.isfinite(flux["PDCSAP_FLUX"]) & (quality == 0)
    t, f = time[ok], flux["PDCSAP_FLUX"][ok] / np.median(flux["PDCSAP_FLUX"][ok])
    cadence = float(np.median(np.diff(t)))
    # Noise per point, inflated by the extra scatter seen in 1 h and 2 h averages
    flat = f - median_filter(f, size=int(0.8 / cadence) | 1, mode="nearest")
    sigma, beta = mad(flat), 1.0
    for hours in (1.0, 2.0):
        n = int(round(hours / 24 / cadence))
        bins = np.floor(t * 24 / hours).astype(int)
        means = [flat[bins == q].mean() for q in np.unique(bins) if (bins == q).sum() >= 0.8 * n]
        beta = max(beta, mad(np.array(means)) / (sigma / np.sqrt(n)))
    return dict(time=time, quality=quality, flux=flux, t=t, f=f, cad=cadence, sigma=sigma * beta)


def depth_at(lc: dict, tc: float, half_window: float = 0.4) -> tuple[float, float] | None:
    """Mid-transit depth and error (ppm) for the published transit shape on a straight-line baseline."""
    w = np.abs(lc["t"] - tc) < half_window
    x = lc["t"][w] - tc
    if (np.abs(x) < 0.046).sum() < 0.6 * 0.092 / lc["cad"] or min((x < -0.046).sum(), (x > 0.046).sum()) < 0.05 / lc["cad"]:
        return None
    shape = -transit(lc["t"][w], tc, K, B, RHO, P, lc["cad"])
    shape /= -transit(np.array([tc]), tc, K, B, RHO, P, lc["cad"])[0]
    A = np.vstack([np.ones(w.sum()), x, -shape]).T
    coef = np.linalg.lstsq(A, lc["f"][w], rcond=None)[0]
    return coef[2] * 1e6, np.sqrt(np.linalg.inv(A.T @ A)[2, 2]) * lc["sigma"] * 1e6


def egress_only(lc: dict) -> None:
    """Sector 42 depth using only data after ingress to reduce sensitivity to post-gap settling ramps."""
    tc, half = 2461.3685, 2.219 / 48

    def stats(t: np.ndarray, f: np.ndarray, x0: float) -> list[float]:
        inside = np.abs(t - x0) < 0.85 * half
        after = (t > x0 + 1.15 * half) & (t < x0 + 0.6)
        if inside.sum() < 45 or after.sum() < 250:
            return [np.nan] * 3
        line = np.polyfit(t[after] - x0, f[after], 1)
        early = (t > x0 + 1.15 * half) & (t < x0 + 3.15 * half)
        late = (t > x0 - 0.15 * half) & (t < x0 + 0.85 * half)
        return [f[after].mean() - f[inside].mean(), np.polyval(line, t[inside] - x0).mean() - f[inside].mean(),
                f[early].mean() - f[late].mean()]

    for col in ("PDCSAP_FLUX", "SAP_FLUX"):
        ok = np.isfinite(lc["time"]) & np.isfinite(lc["flux"][col]) & (lc["quality"] == 0)
        t, f = lc["time"][ok], lc["flux"][col][ok] / np.median(lc["flux"][col][ok])
        rng = np.random.default_rng(3)
        null = np.array([stats(t, f, x) for x in rng.uniform(t[0] + 0.1, t[-1] - 0.65, 200)])
        null = null[np.isfinite(null[:, 0])]
        for name, value, err in zip(("constant", "line", "egress step"), stats(t, f, tc), [mad(c) for c in null.T]):
            print(f"  {col:12s} {name:12s} {value * 1e6:5.0f} +/- {err * 1e6:3.0f} ppm ({value / err:.1f} sigma)")


def joint_fit(lcs: dict) -> None:
    segments = []
    for sector, n in EVENTS.values():
        lc, tc = lcs[sector], T0 + n * P
        w = np.abs(lc["t"] - tc) < 0.45
        t, f = lc["t"][w], lc["f"][w]
        keep = np.abs(f - np.median(f)) < 5 * mad(f)
        base = np.linalg.qr(np.vstack([np.ones(keep.sum()), t[keep] - tc]).T)[0]
        segments.append((t[keep], f[keep] - 1, lc["sigma"], base, lc["cad"]))

    def residuals(p: np.ndarray) -> np.ndarray:
        period, t0, k, b, rho = P + p[0] * 1e-4, T0 + p[1] * 1e-3, p[2], abs(p[3]), p[4]
        parts = [[(rho - RHO_PRIOR[0]) / RHO_PRIOR[1]]]
        for t, f, sigma, base, cad in segments:
            r = f - transit(t, t0, k, b, rho, period, cad)
            parts.append((r - base @ (base.T @ r)) / sigma)
        return np.concatenate(parts)

    fit = least_squares(residuals, [0.0, 0.0, K, 0.5, RHO], x_scale=[1, 2, 0.002, 0.1, 0.3], diff_step=1e-3)
    period, t0, k, b, rho = P + fit.x[0] * 1e-4, T0 + fit.x[1] * 1e-3, fit.x[2], abs(fit.x[3]), fit.x[4]
    print(f"  P = {period:.6f} d (published 13.885997 +/- 0.000068), T0 = BTJD {t0:.4f} (3211.2125 +0.0018/-0.0025)")
    print(f"  Rp = {k * R_STAR * 109.076:.2f} Earth radii (2.33 +/- 0.13), b = {b:.2f} (0.55 +0.05/-0.08), "
          f"T14 = {duration_h(k, b, rho, period):.2f} h (2.23 +0.10/-0.08)")


def gaia_velocities() -> None:
    with open(HERE / "gaia_dr4_epoch_rv.csv", newline="") as fh:
        rows = list(csv.DictReader(line for line in fh if not line.startswith("#")))
    t, v, e = (np.array([float(r[c]) for r in rows]) for c in ("btjd", "rv_kms", "err_kms"))
    fov = np.array([int(r["fov"]) for r in rows])

    def mean(sel: np.ndarray, err: np.ndarray) -> tuple[float, float]:
        w = 1 / err[sel] ** 2
        return float((v[sel] * w).sum() / w.sum()), float(w.sum() ** -0.5)

    everything = np.ones(len(v), bool)
    x2 = (((v - mean(everything, e)[0]) / e) ** 2).sum()

    def excess(j: float) -> float:
        s = np.hypot(e, j)
        return (((v - mean(everything, s)[0]) / s) ** 2).sum() - (len(v) - 1)

    jitter = brentq(excess, 0, 15)
    (m0, e0), (m1, e1) = mean(fov == 0, e), mean(fov == 1, e)
    x2_fov = (((v - np.where(fov == 0, m0, m1)) / e) ** 2).sum()
    print(f"  {len(v)} epochs; constant velocity: chi2 = {x2:.1f}, p = {chi2.sf(x2, len(v) - 1):.3f}, extra scatter {jitter:.2f} km/s")
    print(f"  FOV-2 minus FOV-1 = {m1 - m0:.2f} +/- {np.hypot(e0, e1):.2f} km/s; with it removed p = {chi2.sf(x2_fov, len(v) - 2):.3f}")
    s = np.hypot(e, jitter)
    for label, extra in (("no offset term", []), ("offset fitted", [(fov == 1).astype(float)])):
        A = np.vstack([np.ones(len(v)), -np.sin(2 * np.pi * (t - T0) / P), *extra]).T
        cov = np.linalg.inv((A.T / s**2) @ A)
        amp, err = (cov @ ((A.T / s**2) @ v))[1], cov[1, 1] ** 0.5
        top = max(amp, 0) + 3 * err
        mass = brentq(lambda m: m**3 / (M_STAR + m) ** 2 - 1.0361e-7 * P * top**3, 1e-9, 50) * 1047.57
        print(f"  Orbit at P, {label}: K = {amp:.2f} +/- {err:.2f} km/s; 3-sigma limit {top:.2f} km/s = {mass:.0f} Jupiter masses")
    print(f"  A 0.08 Msun star would give {212.9 * 0.08 / ((M_STAR + 0.08) ** (2 / 3) * P ** (1 / 3)):.1f} km/s")


def triceratops_summary() -> None:
    saved = json.loads((HERE / "triceratops_runs.json").read_text())
    runs = saved["runs"]
    fpp = np.array([r["FPP"] for r in runs])
    print(f"  {len(runs)} runs of {saved['draws_per_run']:,} draws: FPP = {fpp.mean():.4f} +/- {fpp.std(ddof=1):.4f}, "
          f"NFPP = {np.mean([r['NFPP'] for r in runs]):.3f}")
    names = sorted(runs[0]["scenarios"], key=lambda n: -np.mean([r["scenarios"][n] for r in runs]))
    total = 0.0
    for name in names:
        p = np.array([r["scenarios"][name] for r in runs]) * 100
        total += p.mean()
        print(f"    {name:7s} {p.mean():10.5f} +/- {p.std(ddof=1):.5f} %")
    print(f"    Sum     {total:10.5f} %")


def next_transits(first: int = 86, count: int = 4) -> None:
    star = SkyCoord(359.72106, -4.68194, unit="deg").cartesian.xyz.value  # position at 2027.0
    for n in range(first, first + count):
        bjd = Time(2457000.0, T0 + n * P, format="jd", scale="tdb")
        earth = get_body_barycentric("earth", bjd).xyz.to_value(u.au)
        arrival = bjd - (earth @ star) * 499.004784 * u.s + 30 * u.s  # +30 s rounds to the nearest minute
        print(f"  BJD_TDB {bjd.jd:.4f}  =  {arrival.utc.strftime('%Y-%m-%d %H:%M')} UTC (+/- 11 min)")


def main() -> None:
    lcs = {s: load(s) for s in URIS}
    s42 = lcs[42]
    tc42 = T0 - 54 * P
    before = s42["t"][s42["t"] < tc42]
    gap = int(np.argmax(np.diff(before)))
    dumps = s42["time"][((s42["quality"] & DESAT) > 0) & (np.abs(s42["time"] - tc42) < 0.5)]
    print(f"1. Sector 42: {before[gap + 1] - before[gap]:.1f} d gap ends {(tc42 - before[gap + 1]) * 24:.1f} h before mid-transit; "
          f"momentum-dump flags {(tc42 - dumps.max()) * 24:.1f} to {(tc42 - dumps.min()) * 24:.1f} h before")

    print("2. Depths (published 3297 +/- 459, 2795 +/- 387, 2518 +/- 387 ppm; equal-depth p = 0.43)")
    depths = []
    for name, (sector, n) in EVENTS.items():
        depths.append(depth_at(lcs[sector], T0 + n * P))
        print(f"  {name:10s} {depths[-1][0]:5.0f} +/- {depths[-1][1]:3.0f} ppm")
    d, e = np.array(depths).T
    x2 = (((d - (d / e**2).sum() / (1 / e**2).sum()) / e) ** 2).sum()
    print(f"  Equal depth: chi2 = {x2:.2f} for 2 dof, p = {chi2.sf(x2, 2):.2f}")

    print("3. Sector 42 without any pre-ingress data (published 5.2 to 6.3 sigma)")
    egress_only(s42)

    print("4. Extra dips needed if the true period were P/2 (published -19 +/- 279 ppm)")
    extra = [depth_at(lcs[s], T0 + (n + 0.5) * P) for s, n in ((42, -54), (70, 1))]
    d, e = np.array([x for x in extra if x]).T
    print(f"  {len(d)} usable: mean {(d / e**2).sum() / (1 / e**2).sum():.0f} +/- {(1 / e**2).sum() ** -0.5:.0f} ppm")

    print("5. Joint least-squares fit")
    joint_fit(lcs)
    print("6. Gaia DR4 epoch velocities")
    gaia_velocities()
    print("7. TRICERATOPS (saved runs)")
    triceratops_summary()
    print("8. Next transits")
    next_transits()


if __name__ == "__main__":
    main()
