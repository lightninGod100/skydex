"""Standalone reproduction script for TIC 107018378.02 (unpromoted inner candidate to TOI-4556.01).

Downloads public SPOC 2-minute PDCSAP light curves (Sectors 10, 37, 63, 90, 101) via MAST/lightkurve,
masks the known outer candidate TOI-4556.01 (P = 3.792456 d), runs BLS + fine grid refinement,
performs single-pass transit-masked Savitzky-Golay detrending on original normalized flux, fits a
quadratic limb-darkened circular transit model (Claret 2017 TESS-band u1=0.25, u2=0.45; fixed TIC v8.2
stellar density a/R* = 19.952), computes:
  - exact finite-planet circular T14_max and T14,
  - per-sector transit depths & O-C linear ephemeris uncertainties,
  - true out-of-sample Sector 101 recovery at SPOC's S1-S96 TCE_2 ephemeris AND 4-sector (S10-S90) fit,
  - odd/even & phase-0.5 secondary checks,
  - 1,000 fixed-period phase-shifted null controls (~57 independent windows),
  - exact binned & model arrays for both diagnostic plot and Skydex viewer_data.

Dependencies: lightkurve, astropy, numpy, scipy, matplotlib.
"""
from __future__ import annotations

import json
import math
import pathlib
import warnings
import numpy as np
from scipy.optimize import minimize
from scipy.signal import savgol_filter
from scipy.stats import chi2 as chi2_dist
from astropy.timeseries import BoxLeastSquares
import lightkurve as lk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

TIC_ID = 107018378
TARGET_SECTORS = [10, 37, 63, 90, 101]

# Known outer candidate TOI-4556.01 (ExoFOP-TESS)
P_01 = 3.7924559544461482
T0_01 = 2458570.930851 - 2457000.0  # 1570.930851 BTJD
DUR_01 = 1.226492223943402 / 24.0   # days

# Prior SPOC S1-S96 DV TCE_2 ephemeris (MAST tess2018206190142-s0001-s0096-..._dvt.fits)
P_SPOC_TCE2 = 2.434753631
T0_SPOC_TCE2 = 1571.67474

# Host parameters (TIC v8.2)
M_STAR = 0.187676       # M_sun
R_STAR = 0.218553       # R_sun
R_STAR_REL_ERR = 0.03   # ~3% typical M-dwarf radius uncertainty
R_SUN_TO_R_EARTH = 109.076

# Claret (2017) TESS-band quadratic LD for Teff ~ 3300 K, log g ~ 5.0
U1_LD, U2_LD = 0.25, 0.45

OUT_DIR = pathlib.Path(__file__).resolve().parent


def phase_dist(t: np.ndarray, p: float, t0: float) -> np.ndarray:
    return np.abs(((t - t0 + 0.5 * p) % p) - 0.5 * p)


def quad_ld_transit(
    dt: np.ndarray,
    rp_rs: float,
    a_rs: float,
    b: float,
    p: float,
    u1: float = U1_LD,
    u2: float = U2_LD,
) -> np.ndarray:
    """Small-planet quadratic limb-darkened transit model (circular orbit)."""
    phi = 2.0 * np.pi * dt / p
    cos_i = b / a_rs
    z = a_rs * np.sqrt(np.sin(phi) ** 2 + (cos_i * np.cos(phi)) ** 2)
    flux = np.ones_like(dt, dtype=float)
    in_tr = (np.cos(phi) > 0) & (z < 1.0 + rp_rs)
    if not np.any(in_tr):
        return flux
    zi = z[in_tr]
    k = rp_rs
    norm = 1.0 - u1 / 3.0 - u2 / 6.0
    area = np.zeros_like(zi)
    full = zi <= (1.0 - k)
    part = (zi > (1.0 - k)) & (zi < (1.0 + k))
    area[full] = np.pi * k * k
    if np.any(part):
        zp = zi[part]
        kap0 = np.arccos(np.clip((k * k + zp * zp - 1.0) / (2.0 * k * zp), -1.0, 1.0))
        kap1 = np.arccos(np.clip((1.0 + zp * zp - k * k) / (2.0 * zp), -1.0, 1.0))
        sq = np.sqrt(np.clip(4.0 * zp * zp - (1.0 + zp * zp - k * k) ** 2, 0.0, None))
        area[part] = k * k * kap0 + kap1 - 0.5 * sq
    r_eff = np.clip(np.where(full, zi, 0.5 * (1.0 + np.maximum(0.0, zi - k))), 0.0, 0.9999)
    mu = np.sqrt(np.clip(1.0 - r_eff * r_eff, 0.0, 1.0))
    I_mu = 1.0 - u1 * (1.0 - mu) - u2 * (1.0 - mu) ** 2
    flux[in_tr] = 1.0 - (area / np.pi) * (I_mu / norm)
    return flux


def exact_circular_t14_hours(p_days: float, a_rs: float, k: float, b: float) -> float:
    """Exact circular total transit duration T14 (hours) including finite planet radius k = Rp/R*."""
    num = max((1.0 + k) ** 2 - b ** 2, 0.0)
    den = max(a_rs ** 2 - b ** 2, 1e-12)
    return (p_days * 24.0 / np.pi) * math.asin(min(1.0, math.sqrt(num / den)))


def detrend_sector(t: np.ndarray, f: np.ndarray, mask_transits: np.ndarray) -> np.ndarray:
    """Single-pass Savitzky-Golay detrending (window ~ 0.5 d) with transits masked."""
    dt = np.diff(t)
    splits = np.where(dt > 0.5)[0] + 1
    chunks = np.split(np.arange(len(t)), splits)
    trend = np.ones_like(f)
    for idx in chunks:
        if len(idx) < 25:
            trend[idx] = np.nanmedian(f[idx])
            continue
        ti, fi, mi = t[idx], f[idx], mask_transits[idx]
        oot = ~mi
        if oot.sum() < 15:
            trend[idx] = np.nanmedian(fi)
            continue
        f_interp = np.interp(ti, ti[oot], fi[oot])
        cad_d = float(np.median(np.diff(ti)))
        win = int(round(0.5 / max(cad_d, 1e-4)))
        if win % 2 == 0:
            win += 1
        win = max(15, min(win, len(idx) if len(idx) % 2 == 1 else len(idx) - 1))
        trend[idx] = savgol_filter(f_interp, window_length=win, polyorder=2)
    return f / trend


def main() -> None:
    sr = lk.search_lightcurve(f"TIC {TIC_ID}", mission="TESS", author="SPOC", exptime=120)
    print(f"Found {len(sr)} SPOC 120s light curves", flush=True)

    sec_list = []
    crowdsap_by_sec = {}
    raw_t, raw_f, raw_e, raw_s = [], [], [], []
    init_f = []

    for i in range(len(sr)):
        lc = sr[i].download()
        sec = int(lc.sector)
        if sec not in TARGET_SECTORS:
            continue
        cs = lc.meta.get("CROWDSAP", np.nan)
        fl = lc.meta.get("FLFRCSAP", np.nan)
        crowdsap_by_sec[sec] = {
            "crowdsap": float(cs) if cs is not None else np.nan,
            "flfrcsap": float(fl) if fl is not None else np.nan,
        }

        t = np.asarray(lc.time.value, dtype=float)
        f = np.asarray(lc.pdcsap_flux.value, dtype=float)
        fe = np.asarray(lc.pdcsap_flux_err.value, dtype=float)
        q = np.asarray(lc.quality)
        good = (q == 0) & np.isfinite(t) & np.isfinite(f) & np.isfinite(fe) & (f > 0)
        t, f, fe = t[good], f[good], fe[good]
        med = np.nanmedian(f)
        f = f / med
        fe = fe / med

        # Mask TOI-4556.01 transits (+/- 1.5 * dur_01)
        m01 = phase_dist(t, P_01, T0_01) <= 1.5 * DUR_01
        t, f, fe = t[~m01], f[~m01], fe[~m01]

        # Initial detrending only for BLS discovery (original normalized flux preserved in raw_f)
        out_m = np.abs(f - np.nanmedian(f)) > 4.0 * 1.4826 * np.nanmedian(np.abs(f - np.nanmedian(f)))
        f_init = detrend_sector(t, f, out_m)

        raw_t.append(t)
        raw_f.append(f)
        raw_e.append(fe)
        raw_s.append(np.full(len(t), sec, dtype=int))
        init_f.append(f_init)
        sec_list.append(sec)

    t = np.concatenate(raw_t)
    f_raw = np.concatenate(raw_f)
    f_init = np.concatenate(init_f)
    fe = np.concatenate(raw_e)
    sec_arr = np.concatenate(raw_s)
    order = np.argsort(t)
    t, f_raw, f_init, fe, sec_arr = t[order], f_raw[order], f_init[order], fe[order], sec_arr[order]

    # Fine BLS on all 5 sectors
    bls = BoxLeastSquares(t, f_init, fe)
    periods = np.linspace(2.4340, 2.4355, 15000)
    durations = np.linspace(0.020, 0.045, 26)
    res = bls.power(periods, durations)
    ib = int(np.argmax(res.power))
    p_best = float(res.period[ib])
    t0_best = float(res.transit_time[ib])
    dur_best = float(res.duration[ib])
    depth_bls = float(res.depth[ib])

    # Single-pass transit-masked detrending directly on ORIGINAL normalized flux f_raw
    m_cand = phase_dist(t, p_best, t0_best) <= 1.2 * dur_best
    f_clean = np.empty_like(f_raw)
    for s in sorted(set(sec_arr)):
        ms = sec_arr == s
        f_clean[ms] = detrend_sector(t[ms], f_raw[ms], m_cand[ms])

    # Orbital a/R* from Kepler's third law (TIC v8.2 M*, R*)
    G_SI = 6.67430e-11
    M_SUN_SI = 1.98847e30
    R_SUN_SI = 6.957e8
    a_m = (G_SI * (M_STAR * M_SUN_SI) * (p_best * 86400.0) ** 2 / (4.0 * np.pi ** 2)) ** (1.0 / 3.0)
    a_rs_kepler = a_m / (R_STAR * R_SUN_SI)

    # Limb-darkened fit around transit windows (+/- 0.15 d)
    near = phase_dist(t, p_best, t0_best) <= 0.15
    tn, fn, fen = t[near], f_clean[near], fe[near]
    oot_mask = phase_dist(t, p_best, t0_best) > 1.5 * dur_best
    oot_mad = float(1.4826 * np.nanmedian(np.abs(f_clean[oot_mask] - 1.0)))

    def neg_loglike(params):
        dp, dt0, rp_rs, b = params
        if not (0.01 < rp_rs < 0.25 and 0.0 <= b < 0.99):
            return 1e12
        p_cur = p_best + dp
        t0_cur = t0_best + dt0
        dt_ph = ((tn - t0_cur + 0.5 * p_cur) % p_cur) - 0.5 * p_cur
        mod = quad_ld_transit(dt_ph, rp_rs, a_rs_kepler, b, p_cur)
        return float(np.sum(((fn - mod) / fen) ** 2))

    best_opt = None
    for b_init in [0.0, 0.3, 0.5, 0.7, 0.85]:
        opt = minimize(
            neg_loglike,
            [0.0, 0.0, math.sqrt(depth_bls), b_init],
            method="Nelder-Mead",
            options={"maxiter": 2500, "xatol": 1e-7, "fatol": 1e-4},
        )
        if best_opt is None or opt.fun < best_opt.fun:
            best_opt = opt

    dp_fit, dt0_fit, rprs_fit, b_fit = best_opt.x
    p_fit = p_best + dp_fit
    t0_fit = t0_best + dt0_fit
    t14_fit_h = exact_circular_t14_hours(p_fit, a_rs_kepler, rprs_fit, b_fit)
    t14_max_finite_h = exact_circular_t14_hours(p_fit, a_rs_kepler, rprs_fit, 0.0)
    t14_max_point_h = exact_circular_t14_hours(p_fit, a_rs_kepler, 0.0, 0.0)
    rp_rearth = rprs_fit * R_STAR * R_SUN_TO_R_EARTH

    # Estimate formal k uncertainty from Δχ² = 1 profile (at fixed b_fit) + stellar R* 3%
    def k_chi2(k_val):
        return neg_loglike([dp_fit, dt0_fit, k_val, b_fit]) - best_opt.fun
    k_grid = np.linspace(rprs_fit - 0.008, rprs_fit + 0.008, 81)
    k_dc = np.array([k_chi2(kv) for kv in k_grid])
    k_1sig = k_grid[k_dc <= 1.0]
    k_err = 0.5 * float(k_1sig[-1] - k_1sig[0]) if len(k_1sig) >= 2 else 0.0021
    rp_err = rp_rearth * math.hypot(k_err / rprs_fit, R_STAR_REL_ERR)

    # Profile χ² over fixed b values (under fixed TIC circular density prior)
    b_profile = {}
    for bf in [0.0, 0.3, 0.5, 0.7, 0.85, 0.92]:
        o = minimize(lambda x: neg_loglike([x[0], x[1], x[2], bf]), [dp_fit, dt0_fit, rprs_fit], method="Nelder-Mead")
        b_profile[f"b={bf:.2f}"] = {
            "chi2": round(float(o.fun), 2),
            "dchi2": round(float(o.fun - best_opt.fun), 2),
            "rp_rs": round(float(o.x[2]), 5),
        }

    # Per-sector mid-transit timing fit -> linear ephemeris uncertainties & O-C
    sec_ep_list, sec_tc_list, sec_err_list = [], [], []
    for s in sorted(set(sec_arr)):
        ms = (sec_arr == s) & near
        ts, fs, fes = t[ms], f_clean[ms], fe[ms]
        ep_med = int(round((np.median(ts) - t0_fit) / p_fit))
        tc_nom = t0_fit + ep_med * p_fit
        shifts = np.linspace(-0.015, 0.015, 121)
        c2s = []
        for sh in shifts:
            dt_s = ((ts - (tc_nom + sh) + 0.5 * p_fit) % p_fit) - 0.5 * p_fit
            mod = quad_ld_transit(dt_s, rprs_fit, a_rs_kepler, b_fit, p_fit)
            c2s.append(float(np.sum(((fs - mod) / fes) ** 2)))
        c2s = np.array(c2s)
        ib_s = int(np.argmin(c2s))
        tc_best_s = tc_nom + float(shifts[ib_s])
        ok = shifts[c2s - c2s[ib_s] <= 1.0]
        tc_err_s = max(0.5 * float(ok[-1] - ok[0]), 0.0005) if len(ok) >= 2 else 0.002
        sec_ep_list.append(ep_med)
        sec_tc_list.append(tc_best_s)
        sec_err_list.append(tc_err_s)
    ep_a = np.array(sec_ep_list, dtype=float)
    tc_a = np.array(sec_tc_list, dtype=float)
    te_a = np.array(sec_err_list, dtype=float)
    w_a = 1.0 / (te_a ** 2)
    A = np.vstack([np.ones_like(ep_a), ep_a]).T
    cov = np.linalg.inv((A.T * w_a) @ A)
    beta = cov @ ((A.T * w_a) @ tc_a)
    t0_lin, p_lin = float(beta[0]), float(beta[1])
    t0_lin_err, p_lin_err = float(math.sqrt(cov[0, 0])), float(math.sqrt(cov[1, 1]))
    oc_min = (tc_a - (t0_lin + ep_a * p_lin)) * 1440.0
    oc_chi2 = float(np.sum(((tc_a - (t0_lin + ep_a * p_lin)) / te_a) ** 2))

    # True out-of-sample Sector 101 tests
    dur_box = t14_fit_h / 24.0
    m_s101 = sec_arr == 101
    t101, f101 = t[m_s101], f_clean[m_s101]
    oot101_mad = float(1.4826 * np.nanmedian(np.abs(f101[phase_dist(t101, p_fit, t0_fit) > 1.5 * dur_box] - 1.0)))

    # (a) Blind evaluation of SPOC's pre-existing S1-S96 TCE_2 ephemeris on S101
    im_spoc101 = phase_dist(t101, P_SPOC_TCE2, T0_SPOC_TCE2) <= 0.5 * dur_box
    d_spoc101 = float(1.0 - np.nanmean(f101[im_spoc101]))
    e_spoc101 = float(oot101_mad / np.sqrt(im_spoc101.sum()))
    snr_spoc101 = d_spoc101 / e_spoc101

    # (b) Retrospective 4-sector (S10, S37, S63, S90) BLS -> fixed evaluation on S101
    m_4sec = sec_arr != 101
    bls4 = BoxLeastSquares(t[m_4sec], f_init[m_4sec], fe[m_4sec])
    res4 = bls4.power(periods, durations)
    i4 = int(np.argmax(res4.power))
    p4, t04, dur4 = float(res4.period[i4]), float(res4.transit_time[i4]), float(res4.duration[i4])
    im_4to101 = phase_dist(t101, p4, t04) <= 0.5 * dur4
    d_4to101 = float(1.0 - np.nanmean(f101[im_4to101]))
    e_4to101 = float(oot101_mad / np.sqrt(im_4to101.sum()))
    snr_4to101 = d_4to101 / e_4to101

    # Box measurements, per-transit, odd/even, secondary, per-sector
    in_m = phase_dist(t, p_fit, t0_fit) <= 0.5 * dur_box
    oot_m = phase_dist(t, p_fit, t0_fit) > 1.5 * dur_box
    all_depth = float(1.0 - np.nanmean(f_clean[in_m]))
    all_err = float(oot_mad / np.sqrt(in_m.sum()))
    all_snr = all_depth / all_err

    epochs = np.round((t - t0_fit) / p_fit).astype(int)
    per_tr = []
    for ep in sorted(set(epochs[in_m])):
        tc = t0_fit + ep * p_fit
        im = np.abs(t - tc) <= 0.5 * dur_box
        om = (np.abs(t - tc) >= 1.5 * dur_box) & (np.abs(t - tc) <= 5.0 * dur_box)
        if im.sum() >= 5 and om.sum() >= 20:
            d_ep = float(np.nanmean(f_clean[om]) - np.nanmean(f_clean[im]))
            sec_ep = int(np.median(sec_arr[im]))
            per_tr.append({"epoch": int(ep), "sector": sec_ep, "depth_ppm": round(d_ep * 1e6, 1), "n_in": int(im.sum())})

    ep_depths = np.array([x["depth_ppm"] for x in per_tr])
    emp_mean = float(np.mean(ep_depths))
    emp_sem = float(np.std(ep_depths, ddof=1) / np.sqrt(len(ep_depths)))
    emp_snr = emp_mean / emp_sem

    odd_d = np.array([x["depth_ppm"] for x in per_tr if x["epoch"] % 2 != 0])
    even_d = np.array([x["depth_ppm"] for x in per_tr if x["epoch"] % 2 == 0])
    odd_mean, odd_sem = float(np.mean(odd_d)), float(np.std(odd_d, ddof=1) / np.sqrt(len(odd_d)))
    even_mean, even_sem = float(np.mean(even_d)), float(np.std(even_d, ddof=1) / np.sqrt(len(even_d)))
    oe_sigma = abs(odd_mean - even_mean) / math.hypot(odd_sem, even_sem)

    sec_in = phase_dist(t, p_fit, t0_fit + 0.5 * p_fit) <= 0.5 * dur_box
    sec_depth = float(1.0 - np.nanmean(f_clean[sec_in]))
    sec_err = float(oot_mad / np.sqrt(sec_in.sum()))
    sec_snr = sec_depth / sec_err

    per_sector = []
    for s in sorted(set(sec_arr)):
        ms = sec_arr == s
        ims = ms & in_m
        oms = ms & oot_m
        s_mad = float(1.4826 * np.nanmedian(np.abs(f_clean[oms] - 1.0)))
        s_d = float(1.0 - np.nanmean(f_clean[ims]))
        s_e = float(s_mad / np.sqrt(ims.sum()))
        n_ep = sum(1 for x in per_tr if x["sector"] == s)
        per_sector.append({
            "sector": int(s),
            "n_transits": n_ep,
            "depth_ppm": round(s_d * 1e6, 1),
            "err_ppm": round(s_e * 1e6, 1),
            "snr": round(s_d / s_e, 2),
            "crowdsap": crowdsap_by_sec[int(s)]["crowdsap"],
        })
    sd_arr = np.array([x["depth_ppm"] for x in per_sector])
    se_arr = np.array([x["err_ppm"] for x in per_sector])
    w_mean = float(np.sum(sd_arr / se_arr ** 2) / np.sum(1.0 / se_arr ** 2))
    sec_chi2 = float(np.sum(((sd_arr - w_mean) / se_arr) ** 2))
    sec_chi2_p = float(chi2_dist.sf(sec_chi2, df=len(per_sector) - 1))

    # 1,000 fixed-period, fixed-duration phase-shifted null controls (~57 independent windows)
    rng = np.random.default_rng(42)
    null_snrs = []
    for _ in range(1000):
        ph_off = rng.uniform(0.08, 0.92)
        im_n = phase_dist(t, p_fit, t0_fit + ph_off * p_fit) <= 0.5 * dur_box
        if im_n.sum() >= 50:
            dn = float(1.0 - np.nanmean(f_clean[im_n]))
            en = float(oot_mad / np.sqrt(im_n.sum()))
            null_snrs.append(dn / en)
    null_snrs = np.array(null_snrs)
    n_null_ge = int(np.sum(null_snrs >= all_snr))
    max_null = float(np.max(null_snrs))
    n_indep_win = int(round(0.84 * p_fit / dur_box))

    # Build exact 40-bin phase-fold array ([-2.5, +2.5] h, 7.5-min bins) used for BOTH figure AND viewer_data
    dt_h = (((t - t0_fit + 0.5 * p_fit) % p_fit) - 0.5 * p_fit) * 24.0
    bins = np.linspace(-2.5, 2.5, 41)
    binned_pts = []
    for j in range(len(bins) - 1):
        mb = (dt_h >= bins[j]) & (dt_h < bins[j + 1])
        if mb.sum() > 2:
            binned_pts.append([
                round(float(0.5 * (bins[j] + bins[j + 1])), 3),
                round(float((np.nanmean(f_clean[mb]) - 1.0) * 1e6), 1),
                round(float(oot_mad * 1e6 / np.sqrt(mb.sum())), 1),
            ])
    tg = np.linspace(-2.5, 2.5, 61)
    mg = (quad_ld_transit(tg / 24.0, rprs_fit, a_rs_kepler, b_fit, p_fit) - 1.0) * 1e6
    model_pts = [[round(float(x), 3), round(float(y), 1)] for x, y in zip(tg, mg)]
    (OUT_DIR / "viewer_pts.json").write_text(json.dumps({"binned": binned_pts, "model": model_pts}), encoding="utf-8")

    # Save detrended transit-window light curve for reproducible TRICERATOPS runs
    np.savez_compressed(OUT_DIR / "detrended_5sec.npz", time=t, flux=f_clean, flux_err=fe, sector=sec_arr)

    # Diagnostic plot directly from the exact same binned_pts & model_pts
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    win = np.abs(dt_h) <= 2.5
    ax1.scatter(dt_h[win], (f_clean[win] - 1.0) * 1e6, s=3, alpha=0.15, color="gray", label="2-min PDCSAP (TOI-4556.01 masked)")
    bx = [pt[0] for pt in binned_pts]
    by = [pt[1] for pt in binned_pts]
    be = [pt[2] for pt in binned_pts]
    ax1.errorbar(bx, by, yerr=be, fmt="o", ms=4, color="navy", lw=1.0, label="7.5-min binned")
    ax1.plot(tg, mg, "r-", lw=2.0, label=f"LD fit (Rp={rp_rearth:.2f}±{rp_err:.2f} R⊕, b={b_fit:.2f})")
    ax1.set_xlabel("Time from mid-transit (hours)")
    ax1.set_ylabel("Relative flux (ppm)")
    ax1.set_title(f"TIC 107018378.02 (P = {p_fit:.6f} d, 5 sectors)")
    ax1.set_ylim(-5500, 3500)
    ax1.legend(fontsize=8)

    secs = [x["sector"] for x in per_sector]
    ds = [x["depth_ppm"] for x in per_sector]
    es = [x["err_ppm"] for x in per_sector]
    ax2.errorbar(range(len(secs)), ds, yerr=es, fmt="s", ms=7, color="teal", capsize=4)
    ax2.axhline(all_depth * 1e6, color="red", ls="--", label=f"Combined: {all_depth*1e6:.0f} ppm")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xticks(range(len(secs)))
    ax2.set_xticklabels([f"S{s}" for s in secs])
    ax2.set_ylabel("Transit depth (ppm)")
    ax2.set_title(f"Per-sector depth consistency (χ²={sec_chi2:.2f}, p={sec_chi2_p:.2f})")
    ax2.legend(fontsize=8)

    fig.savefig(OUT_DIR / "tic_107018378_02_diagnostic.png", dpi=150)
    plt.close(fig)

    summary = {
        "tic_id": TIC_ID,
        "sectors": sec_list,
        "period_days": round(p_fit, 7),
        "period_err_days": round(p_lin_err, 7),
        "t0_btjd": round(t0_fit, 6),
        "t0_err_days": round(t0_lin_err, 6),
        "t0_bjd": round(t0_fit + 2457000.0, 6),
        "linear_ephem_period_days": round(p_lin, 7),
        "linear_ephem_t0_btjd": round(t0_lin, 6),
        "sector_oc_minutes": [round(float(x), 2) for x in oc_min],
        "sector_oc_chi2": round(oc_chi2, 2),
        "bls_duration_hours": round(dur_best * 24.0, 3),
        "ld_t14_hours": round(t14_fit_h, 3),
        "t14_max_circular_finite_planet_hours": round(t14_max_finite_h, 3),
        "t14_max_circular_point_planet_hours": round(t14_max_point_h, 3),
        "a_rs_kepler": round(a_rs_kepler, 3),
        "ld_coeffs_claret2017": [U1_LD, U2_LD],
        "rp_rs_ld": round(rprs_fit, 5),
        "rp_rs_err": round(k_err, 5),
        "b_fit": round(b_fit, 3),
        "rp_rearth_ld": round(rp_rearth, 2),
        "rp_rearth_err": round(rp_err, 2),
        "box_depth_ppm": round(all_depth * 1e6, 1),
        "box_err_ppm": round(all_err * 1e6, 1),
        "box_snr": round(all_snr, 2),
        "n_transits_measured": len(per_tr),
        "n_transits_positive": int(np.sum(ep_depths > 0)),
        "empirical_depth_ppm": round(emp_mean, 1),
        "empirical_sem_ppm": round(emp_sem, 1),
        "empirical_snr": round(emp_snr, 2),
        "odd_depth_ppm": round(odd_mean, 1),
        "odd_sem_ppm": round(odd_sem, 1),
        "even_depth_ppm": round(even_mean, 1),
        "even_sem_ppm": round(even_sem, 1),
        "odd_even_sigma": round(oe_sigma, 2),
        "secondary_depth_ppm": round(sec_depth * 1e6, 1),
        "secondary_err_ppm": round(sec_err * 1e6, 1),
        "secondary_snr": round(sec_snr, 2),
        "spoc_tce2_blind_s101": {
            "depth_ppm": round(d_spoc101 * 1e6, 1),
            "err_ppm": round(e_spoc101 * 1e6, 1),
            "snr": round(snr_spoc101, 2),
        },
        "retrospective_4sec_to_s101": {
            "p_4sec": round(p4, 7),
            "t0_4sec": round(t04, 6),
            "dur_4sec_h": round(dur4 * 24.0, 3),
            "depth_ppm": round(d_4to101 * 1e6, 1),
            "err_ppm": round(e_4to101 * 1e6, 1),
            "snr": round(snr_4to101, 2),
        },
        "phase_control_trials": int(len(null_snrs)),
        "phase_control_indep_windows": n_indep_win,
        "phase_control_exceedances": n_null_ge,
        "phase_control_max_snr": round(max_null, 2),
        "b_profile_fixed_tic_circular": b_profile,
        "per_sector": per_sector,
        "sector_depth_chi2": round(sec_chi2, 2),
        "sector_depth_chi2_p": round(sec_chi2_p, 3),
        "period_ratio_vs_toi4556_01": round(P_01 / p_fit, 4),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
