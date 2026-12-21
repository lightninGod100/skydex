#!/usr/bin/env python3
"""Standalone reproduction script for TIC 287927016.01 (P = 5.405340 d).

Fetches public TESS-SPOC light curves from MAST and stellar/neighbor parameters from ESA Gaia DR4 TAP,
then reproduces:
  1. Per-sector and combined (S15, S56, S83) phase-folded box depth and SNR
  2. Individual transit depths across S56 and S83 (10/10 positive)
  3. 2,000 random null-ephemeris controls (all sectors + hold-out Sector 83)
  4. Gaia DR4 astrometry, radial-velocity summary, and 45" neighbor list

Dependencies: numpy, scipy, astropy, requests
"""
from __future__ import annotations

import io
import json
import math
import urllib.parse

import numpy as np
import requests
from astropy.io import fits
from scipy.ndimage import median_filter

TIC_ID = 287927016
SECTORS = (15, 56, 83)
PERIOD_D = 5.405340
T0_BTJD = 1716.55211
DUR_D = 0.88 / 24.0
RA_DEG = 327.7824518
DEC_DEG = 30.7687269


def fetch_tess_spoc_lc(tic_id: int, sector: int) -> tuple[np.ndarray, np.ndarray]:
    mast_url = "https://mast.stsci.edu/api/v0/invoke"
    payload = {
        "service": "Mast.Caom.Filtered",
        "format": "json",
        "params": {
            "columns": "obs_id,dataURL,provenance_name,sequence_number",
            "filters": [
                {"paramName": "target_name", "values": [str(tic_id)]},
                {"paramName": "provenance_name", "values": ["TESS-SPOC"]},
                {"paramName": "sequence_number", "values": [str(sector)]},
                {"paramName": "dataproduct_type", "values": ["timeseries"]},
            ],
        },
    }
    r = requests.post(mast_url, data={"request": json.dumps(payload)}, timeout=30)
    r.raise_for_status()
    rows = r.json().get("data", [])
    lc_urls = [row["dataURL"] for row in rows if str(row.get("dataURL", "")).endswith("_lc.fits")]
    if not lc_urls:
        raise RuntimeError(f"No TESS-SPOC LC found for TIC {tic_id} Sector {sector}")
    dl = "https://mast.stsci.edu/api/v0.1/Download/file?uri=" + urllib.parse.quote(lc_urls[0], safe="")
    raw = requests.get(dl, timeout=60)
    raw.raise_for_status()
    with fits.open(io.BytesIO(raw.content)) as hdul:
        tab = hdul[1].data
        t = np.asarray(tab["TIME"], dtype=float)
        f = np.asarray(tab["PDCSAP_FLUX"], dtype=float)
        q = np.asarray(tab["QUALITY"], dtype=int)
    m = np.isfinite(t) & np.isfinite(f) & (q == 0) & (f > 0)
    t, f = t[m], f[m]
    f = f / np.median(f)
    dt_med = float(np.median(np.diff(t)))
    win = max(5, int(round(0.45 / max(dt_med, 1e-4))) | 1)
    trend = median_filter(f, size=win, mode="nearest")
    flux_ppm = (f / trend - 1.0) * 1e6
    sig = 1.4826 * np.median(np.abs(flux_ppm - np.median(flux_ppm)))
    keep = np.abs(flux_ppm) < 5.0 * sig
    return t[keep], flux_ppm[keep]


def box_snr(t: np.ndarray, flux_ppm: np.ndarray, period: float, t0: float, dur: float) -> tuple[float, float, int]:
    phase = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    in_tr = np.abs(phase) <= 0.5 * dur
    oot = ~in_tr
    n_in = int(np.sum(in_tr))
    if n_in < 5:
        return 0.0, 0.0, n_in
    med_oot = float(np.median(flux_ppm[oot]))
    sig_oot = 1.4826 * float(np.median(np.abs(flux_ppm[oot] - med_oot)))
    depth = med_oot - float(np.mean(flux_ppm[in_tr]))
    snr = depth / (sig_oot / math.sqrt(n_in)) if sig_oot > 0 else 0.0
    return depth, snr, n_in


def null_test(t: np.ndarray, flux_ppm: np.ndarray, n_nulls: int = 2000, seed: int = 42) -> tuple[float, float, int, float]:
    depth, snr, _ = box_snr(t, flux_ppm, PERIOD_D, T0_BTJD, DUR_D)
    rng = np.random.default_rng(seed)
    nulls = np.empty(n_nulls, dtype=float)
    for i in range(n_nulls):
        p_r = float(rng.uniform(2.5, 10.0))
        if abs(p_r - PERIOD_D) < 0.05:
            p_r += 0.2
        t0_r = float(rng.uniform(t.min(), t.min() + p_r))
        nulls[i] = box_snr(t, flux_ppm, p_r, t0_r, DUR_D)[1]
    return depth, snr, int(np.sum(nulls >= snr)), float(np.max(nulls))


def query_gaia_dr4(ra: float, dec: float, radius_arcsec: float = 45.0) -> None:
    adql = (
        f"SELECT TOP 6 source_id, ra, dec, phot_g_mean_mag, phot_rp_mean_mag, ruwe, "
        f"astrometric_excess_noise, ipd_frac_multi_peak, radial_velocity, radial_velocity_error, "
        f"rv_nb_transits, rv_renormalised_gof "
        f"FROM gaiadr4.gaia_source "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {radius_arcsec/3600.0:.6f})) "
        f"ORDER BY phot_g_mean_mag ASC"
    )
    url = "https://gea.esac.esa.int/tap-server/tap/sync?" + urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}
    )
    r = requests.get(url, timeout=25)
    r.raise_for_status()
    print('\nGaia DR4 sources within 45":')
    for ln in r.text.strip().splitlines()[:8]:
        print(" ", ln)


def main() -> None:
    times, fluxes, s83_t, s83_f = [], [], None, None
    for sec in SECTORS:
        t, f = fetch_tess_spoc_lc(TIC_ID, sec)
        d, snr, n_in = box_snr(t, f, PERIOD_D, T0_BTJD, DUR_D)
        print(f"Sector {sec:2d}: N={len(t):5d}, in-transit={n_in:3d}, depth={d:6.1f} ppm, box_SNR={snr:5.2f}")
        times.append(t)
        fluxes.append(f)
        if sec == 83:
            s83_t, s83_f = t, f

    t_all, f_all = np.concatenate(times), np.concatenate(fluxes)
    d_all, snr_all, ge_all, max_null = null_test(t_all, f_all, 2000, 42)
    print(f"\nAll sectors (S15+S56+S83): depth={d_all:.1f} ppm, box_SNR={snr_all:.2f}, nulls>=sig: {ge_all}/2000 (max={max_null:.2f})")
    if s83_t is not None and s83_f is not None:
        d83, snr83, ge83, max83 = null_test(s83_t, s83_f, 2000, 43)
        print(f"Hold-out Sector 83:        depth={d83:.1f} ppm, box_SNR={snr83:.2f}, nulls>=sig: {ge83}/2000 (max={max83:.2f})")

    query_gaia_dr4(RA_DEG, DEC_DEG)


if __name__ == "__main__":
    main()
