---
parent: tic-186937636-01
id: gaia-dr4-and-triceratops
title: "Gaia DR4 astrometry/RVs and TRICERATOPS statistical validation (FPP = 0.036, NFPP = 0.0002)"
kind: follow-up
author: "Saurabh Prakash (@lightninGod100)"
date: "2026-12-21"
summary: "Gaia DR4 clears the DR3 astrometric excess noise (RUWE 1.025, AEN = 0.000 mas, 30 flat RVs, 0 NSS solutions), and TRICERATOPS yields FPP = 0.0361 ± 0.0015 and NFPP = 0.00021 with >99.97% total planet probability."
evidence:
  - label: "Gaia DR4 astrometry"
    value: "RUWE = 1.025 (down from DR3 1.264); astrometric_excess_noise = 0.000 mas; ipd_frac_multi_peak = 0; 0 rows in all 4 DR4 NSS orbit/acceleration/resolved-pair tables"
  - label: "Gaia DR4 radial velocities"
    value: "30 RVS transits; RV = −73.34 ± 0.49 km/s; rv_renormalised_gof = −0.047 (flat); rv_assumed_sb2 = false — rules out any stellar or brown-dwarf eclipsing companion on the target"
  - label: "TRICERATOPS (3 × 100k draws, 3×3 aperture)"
    value: "FPP = 0.0361 ± 0.0015 (runs: 0.0364, 0.0378, 0.0341); NFPP = 0.00021 ± 0.00001; target fluxratio = 0.971"
  - label: "TRICERATOPS scenario breakdown"
    value: "TP = 79.40%, PTP = 16.85%, DTP = 0.34% (96.59% planet on target); STP = 3.37% (planet on unseen bound companion); all EB scenarios combined < 0.03%"
---

## Summary of follow-up checks

We ran two independent statistical validation checks on `TIC 186937636.01` (`P = 0.3454187 d`):

1. **Gaia DR4 (`gaiadr4.gaia_source` & NSS tables):** Over the 5.5-year DR4 baseline (`373` astrometric observations), the DR3 astrometric excess noise disappears completely (`RUWE = 1.025`, `astrometric_excess_noise = 0.000 mas`, `ipd_frac_multi_peak = 0`), with zero entries in `nss_two_body_orbit`, `nss_acceleration_astro`, `nss_resolved_pair`, or `nss_multiple_orbits`. Thirty Gaia RVS transits give a flat radial velocity (`−73.34 ± 0.49 km/s`, `rv_renormalised_gof = −0.047`, `rv_assumed_sb2 = false`), excluding a stellar or brown-dwarf eclipsing companion on the target.
2. **TRICERATOPS (`3` independent runs × `100,000` draws, Gaia background population, 3×3 TESS aperture):** Using the published 34-bin phase-folded curve without any contrast-curve prior yields **`FPP = 0.0361 ± 0.0015`** and **`NFPP = 0.00021`**. Planet scenarios account for `99.97%` of the posterior (`96.59%` on the target star, `3.37%` on an unseen bound companion `STP`), while all eclipsing binary scenarios combined are `< 0.03%`.

This remains a **likely planet** (`0.01 < FPP < 0.05` before contrast-curve priors) rather than a formally validated planet; a single high-resolution speckle or AO image ruling out a close bound companion would push `FPP` below `0.01`.
