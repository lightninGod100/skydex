#!/usr/bin/env python3
"""Standalone reproduction script for TIC 92350382.02 (P = 7.3666526 d).

Fetches public TESS-SPOC light curves from MAST and nearby sources from ESA Gaia DR3 TAP,
then reproduces:
  1. All-sector (S1, S27, S68) fold and individual transit depths (8/8 positive)
  2. Reciprocal masking test proving independence from Zenodo PHANTOM 2.90369 d
  3. 2,000 random null-ephemeris controls (all sectors + hold-out Sector 68)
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

TIC_ID = 92350382
SECTORS = (1, 27, 68)
PERIOD_D = 7.3666526
T0_BTJD = 1332.905358
DUR_D = 2.347 / 24.0
ZENODO_PERIOD_D = 2.90369
ZENODO_T0_BTJD = 1328.11377
ZENODO_DUR_D = 1.6 / 24.0
RA_DEG = 313.6851504
DEC_DEG = -33.0954106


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
    dt_med = float(np.median(np.diff(t)))
    win = max(5, int(round(0.60 / max(dt_med, 1e-4))) | 1)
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
    if n_in < 3:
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
        p_r = float(rng.uniform(3.5, 13.0))
        if abs(p_r - PERIOD_D) < 0.05:
            p_r += 0.25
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
    times, fluxes, s68_t, s68_f = [], [], None, None
    for sec in SECTORS:
        t, f = fetch_tess_spoc_lc(TIC_ID, sec)
        d, snr, n_in = box_snr(t, f, PERIOD_D, T0_BTJD, DUR_D)
        print(f"Sector {sec:2d}: N={len(t):5d}, in-transit={n_in:3d}, depth={d:6.1f} ppm, box_SNR={snr:5.2f}")
        times.append(t)
        fluxes.append(f)
        if sec == 68:
            s68_t, s68_f = t, f

    t_all = np.concatenate(times)
    f_all = np.concatenate(fluxes)

    # Individual transits
    print("\nIndividual transits (P = 7.3666526 d):")
    ep_min = int(math.floor((t_all.min() - T0_BTJD) / PERIOD_D))
    ep_max = int(math.ceil((t_all.max() - T0_BTJD) / PERIOD_D))
    for ep in range(ep_min, ep_max + 1):
        tc = T0_BTJD + ep * PERIOD_D
        in_m = np.abs(t_all - tc) <= 0.5 * DUR_D
        if np.sum(in_m) >= 3:
            oot_m = (np.abs(t_all - tc) > 0.75 * DUR_D) & (np.abs(t_all - tc) <= 3.0 * DUR_D)
            d_ep = float(np.median(f_all[oot_m]) - np.mean(f_all[in_m]))
            print(f"  Epoch {ep:3d} (BTJD {tc:8.3f}): n={int(np.sum(in_m)):2d}, depth={d_ep:6.1f} ppm")

    # Reciprocal masking vs Zenodo PHANTOM 2.90369 d
    ph_z = ((t_all - ZENODO_T0_BTJD + 0.5 * ZENODO_PERIOD_D) % ZENODO_PERIOD_D) - 0.5 * ZENODO_PERIOD_D
    keep_no_z = np.abs(ph_z) > 1.5 * ZENODO_DUR_D
    d_mz, snr_mz, n_mz = box_snr(t_all[keep_no_z], f_all[keep_no_z], PERIOD_D, T0_BTJD, DUR_D)
    print(f"\n7.367 d after masking 2.904 d: depth={d_mz:.1f} ppm, SNR={snr_mz:.2f}, n_in={n_mz}")

    ph_o = ((t_all - T0_BTJD + 0.5 * PERIOD_D) % PERIOD_D) - 0.5 * PERIOD_D
    keep_no_o = np.abs(ph_o) > 1.5 * DUR_D
    d_mo, snr_mo, n_mo = box_snr(t_all[keep_no_o], f_all[keep_no_o], ZENODO_PERIOD_D, ZENODO_T0_BTJD, ZENODO_DUR_D)
    print(f"2.904 d after masking 7.367 d: depth={d_mo:.1f} ppm, SNR={snr_mo:.2f}, n_in={n_mo}")

    # Null ephemeris controls
    d_all, snr_all, ge_all, max_null = null_ephemeris_test(t_all, f_all, n_nulls=2000, seed=42)
    print(f"\nAll sectors (S1+S27+S68): depth={d_all:.1f} ppm, box_SNR={snr_all:.2f}, nulls>=sig: {ge_all}/2000 (max null={max_null:.2f})")

    if s68_t is not None and s68_f is not None:
        d68, snr68, ge68, max68 = null_ephemeris_test(s68_t, s68_f, n_nulls=2000, seed=43)
        print(f"Hold-out Sector 68:       depth={d68:.1f} ppm, box_SNR={snr68:.2f}, nulls>=sig: {ge68}/2000 (max null={max68:.2f})")

    query_gaia_neighbors(RA_DEG, DEC_DEG)


if __name__ == "__main__":
    main()
