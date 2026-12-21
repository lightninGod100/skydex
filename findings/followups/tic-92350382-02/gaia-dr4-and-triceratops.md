---
parent: tic-92350382-02
id: gaia-dr4-and-triceratops
title: "Gaia DR4 astrometry/RVs and TRICERATOPS statistical validation (FPP = 0.033, NFPP = 0.0000)"
kind: follow-up
author: "Saurabh Prakash (@lightninGod100)"
date: "2026-12-21"
summary: "Gaia DR4 resolves the DR3 excess noise (RUWE 1.033, ipd_frac_multi_peak = 0, 29 flat RVs, 0 NSS solutions), and TRICERATOPS yields FPP = 0.0333 ± 0.0056 and NFPP = 0.00000 with >99.99% total planet probability."
evidence:
  - label: "Gaia DR4 astrometry"
    value: "RUWE = 1.033 (down from DR3 1.147); astrometric_excess_noise = 0.041 mas (down from 0.141 mas); ipd_frac_multi_peak = 0 (down from 3); 0 rows in all 4 DR4 NSS tables"
  - label: "Gaia DR4 radial velocities"
    value: "29 RVS transits (SNR 95.6); RV = −82.75 ± 0.30 km/s; rv_renormalised_gof = −0.269 (flat); rv_assumed_sb2 = false — rules out any stellar or brown-dwarf eclipsing companion"
  - label: "TRICERATOPS (3 × 100k draws, 3×3 aperture)"
    value: "FPP = 0.0333 ± 0.0056 (runs: 0.0326, 0.0269, 0.0405); NFPP = 0.00000 (4 × 10⁻⁸); target fluxratio = 0.9986"
  - label: "TRICERATOPS scenario breakdown"
    value: "TP = 82.32%, PTP = 13.36%, DTP = 0.28% (95.95% planet on target); STP = 4.04% (planet on unseen bound companion); all EB scenarios combined < 0.0002%"
---

## Summary of follow-up checks

We ran two independent statistical validation checks on `TIC 92350382.02` (`P = 7.3666526 d`):

1. **Gaia DR4 (`gaiadr4.gaia_source` & NSS tables):** Over the 5.5-year DR4 baseline (`383` astrometric observations), the DR3 astrometric flags drop to single-star levels (`RUWE = 1.033`, `astrometric_excess_noise = 0.041 mas`, `ipd_frac_multi_peak = 0`), with zero entries in `nss_two_body_orbit`, `nss_acceleration_astro`, `nss_resolved_pair`, or `nss_multiple_orbits`. Twenty-nine Gaia RVS transits (`SNR = 95.6`) give a flat radial velocity (`−82.75 ± 0.30 km/s`, `rv_renormalised_gof = −0.269`, `rv_assumed_sb2 = false`), ruling out a stellar or brown-dwarf eclipsing companion on the target.
2. **TRICERATOPS (`3` independent runs × `100,000` draws, Gaia background population, 3×3 TESS aperture):** Using the published 34-bin phase-folded curve with no contrast-curve or multiplicity prior yields **`FPP = 0.0333 ± 0.0056`** and **`NFPP = 0.00000`** (`4 × 10⁻⁸`). Planet scenarios account for `99.99%` of the posterior (`95.95%` on the target star, `4.04%` on an unseen bound companion `STP`), while all eclipsing binary scenarios combined are `< 0.0002%`.

This remains a **likely planet** (`0.01 < FPP < 0.05` before contrast-curve or multi-planet multiplicity priors); a single high-resolution speckle/AO image ruling out a close bound companion would push `FPP` well below `0.01`.
