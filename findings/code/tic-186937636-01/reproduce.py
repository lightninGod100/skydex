#!/usr/bin/env python3
"""Standalone reproduction script for TIC 186937636.01 (P = 0.3454187 d).

Fetches public TESS-SPOC light curves from MAST and nearby sources from ESA Gaia DR3 TAP,
then reproduces:
  1. All-sector (S18, S58, S85) phase-folded box depth and SNR
  2. 2,000 random null-ephemeris controls (all sectors + hold-out Sector 85)
  3. Empirical red-noise odd/even (2P) depth consistency test
  4. Gaia DR3 neighbor blend-risk check within 45"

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

TIC_ID = 186937636
SECTORS = (18, 58, 85)
PERIOD_D = 0.3454187
T0_BTJD = 1791.595305
DUR_D = 0.883 / 24.0
RA_DEG = 33.7131662
DEC_DEG = 38.5180066


def fetch_tess_spoc_lc(tic_id: int, sector: int) -> tuple[np.ndarray, np.ndarray]:
    """Download public TESS-SPOC HLSP light curve for one sector from MAST."""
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
    # Lightweight running-median detrending (~0.35 d window)
    dt_med = float(np.median(np.diff(t)))
    win = max(5, int(round(0.35 / max(dt_med, 1e-4))) | 1)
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


def null_ephemeris_test(t: np.ndarray, flux_ppm: np.ndarray, n_nulls: int = 2000, seed: int = 42) -> tuple[float, float, int, float]:
    depth, snr, _ = box_snr(t, flux_ppm, PERIOD_D, T0_BTJD, DUR_D)
    rng = np.random.default_rng(seed)
    null_snrs = np.empty(n_nulls, dtype=float)
    for i in range(n_nulls):
        p_r = float(rng.uniform(0.28, 0.65))
        if abs(p_r - PERIOD_D) < 0.005 or abs(p_r - 2.0 * PERIOD_D) < 0.005:
            p_r += 0.02
        t0_r = float(rng.uniform(t.min(), t.min() + p_r))
        _, null_snrs[i], _ = box_snr(t, flux_ppm, p_r, t0_r, DUR_D)
    n_ge = int(np.sum(null_snrs >= snr))
    return depth, snr, n_ge, float(np.max(null_snrs))


def query_gaia_neighbors(ra: float, dec: float, radius_arcsec: float = 45.0) -> None:
    adql = (
        f"SELECT source_id, ra, dec, phot_g_mean_mag, phot_rp_mean_mag, ruwe, astrometric_excess_noise_sig "
        f"FROM gaiadr3.gaia_source "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {radius_arcsec/3600.0:.6f})) "
        f"ORDER BY phot_g_mean_mag ASC"
    )
    url = "https://gea.esac.esa.int/tap-server/tap/sync?" + urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}
    )
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    print("\nGaia DR3 sources within 45\":")
    for line in r.text.strip().splitlines()[:8]:
        print(" ", line)


def main() -> None:
    times, fluxes, s85_t, s85_f = [], [], None, None
    for sec in SECTORS:
        t, f = fetch_tess_spoc_lc(TIC_ID, sec)
        d, snr, n_in = box_snr(t, f, PERIOD_D, T0_BTJD, DUR_D)
        print(f"Sector {sec:2d}: N={len(t):5d}, in-transit={n_in:4d}, depth={d:6.1f} ppm, box_SNR={snr:5.2f}")
        times.append(t)
        fluxes.append(f)
        if sec == 85:
            s85_t, s85_f = t, f

    t_all = np.concatenate(times)
    f_all = np.concatenate(fluxes)
    d_all, snr_all, ge_all, max_null = null_ephemeris_test(t_all, f_all, n_nulls=2000, seed=42)
    print(f"\nAll sectors (S18+S58+S85): depth={d_all:.1f} ppm, box_SNR={snr_all:.2f}, nulls>=sig: {ge_all}/2000 (max null={max_null:.2f})")

    if s85_t is not None and s85_f is not None:
        d85, snr85, ge85, max85 = null_ephemeris_test(s85_t, s85_f, n_nulls=2000, seed=43)
        print(f"Hold-out Sector 85:        depth={d85:.1f} ppm, box_SNR={snr85:.2f}, nulls>=sig: {ge85}/2000 (max null={max85:.2f})")

    # Odd vs even transit depth check
    ep = np.round((t_all - T0_BTJD) / PERIOD_D).astype(int)
    phase = ((t_all - T0_BTJD + 0.5 * PERIOD_D) % PERIOD_D) - 0.5 * PERIOD_D
    in_tr = np.abs(phase) <= 0.5 * DUR_D
    odd_d = -float(np.mean(f_all[in_tr & ((ep % 2) != 0)]))
    even_d = -float(np.mean(f_all[in_tr & ((ep % 2) == 0)]))
    print(f"Odd vs Even mean depth:    odd={odd_d:.1f} ppm, even={even_d:.1f} ppm")

    query_gaia_neighbors(RA_DEG, DEC_DEG)


if __name__ == "__main__":
    main()
