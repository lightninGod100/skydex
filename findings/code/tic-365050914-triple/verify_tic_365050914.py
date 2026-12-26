#!/usr/bin/env python3
"""Check the TIC 365050914 triple-star finding from the small tables next to this file (numpy + scipy, about 10 minutes).

It repeats the key steps with code that is separate from the discovery fit: its own three-body equations and a different
integrator (DOP853). It starts from measured eclipse times and image offsets, not from TESS images. It also re-derives the
period aliases, the posterior ranges and convergence numbers (from saved chain summaries) and the 2027 forecasts. Every
line prints the value and PASS or FAIL. If the package `rebound` is installed, a 5,000-year stability run is added."""
import csv, json, pathlib, sys
import numpy as np
from scipy.integrate import DOP853, solve_ivp
from scipy.optimize import brentq, least_squares
from scipy.stats import pearsonr

HERE = pathlib.Path(__file__).resolve().parent
G, C_AU, KMS = 2.9591220828559115e-4, 173.1446326846693, 1731.456836805556  # AU, Msun, day
P0 = 1.800741
bad = 0


def table(name):
    with open(HERE / f"tic365050914_{name}.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def check(label, value, lo, hi, fmt="%.4g"):
    global bad
    ok = bool(lo <= value <= hi)
    bad += not ok
    print(("PASS " if ok else "FAIL ") + label + ": " + fmt % value + "   (expected " + fmt % lo + " to " + fmt % hi + ")")


def lsq(A, y, e):
    c = np.linalg.lstsq(A / e[:, None], y / e, rcond=None)[0]
    return c, float(np.sum(((y - A @ c) / e) ** 2))


# ---------------------------------------------------------------- 0. clocks
E = table("eclipse_times")
MODEL = json.loads((HERE / "tic365050914_model.json").read_text(encoding="utf-8"))
print("0. Clocks: times are barycentric for the star's own position, seen from the Earth's centre (not from TESS itself)")
check("shift of the TESScut/TARS stamps, smallest among the eclipses (s)", E["stamp_shift_s"].min(), -57, -50, "%.1f")
check("   largest (s)", E["stamp_shift_s"].max(), 44, 49, "%.1f")
check("light time from the Earth's centre to TESS that is left out, largest (s; positions from JPL Horizons)", np.abs(E["tess_light_s"]).max(), .5, 1.3, "%.2f")
check("   median timing error of one eclipse, our photometry (s)", np.median(E["err_d"][E["source"] == 1]) * 86400, 20, 28, "%.1f")
check("   largest share of any eclipse's own timing error", np.max(np.abs(E["tess_light_s"]) / 86400 / E["err_d"]), 0, .06, "%.3f")

# ---------------------------------------------------------------- 1. eclipse times against a constant period
names = {1: "our cutout photometry", 2: "QLP", 3: "TARS"}
S = {}
print("\n1. Eclipse times against a constant period, and primary against secondary shifts (groups of about five eclipses)")
for src, (lo, hi), rlo in ((1, (600, 660), .85), (2, (590, 645), .74), (3, (680, 740), .76)):
    u = E["source"] == src
    t, e, k, sec = E["btjd_tdb"][u], E["err_d"][u], E["kind"][u], E["sector"][u]
    n = np.round((t - 1713.4048 - 0.5 * P0 * k) / P0)
    A = np.c_[np.ones(len(t)), n, k]
    c, chi = lsq(A, t, e)
    oc, er = (t - A @ c) * 1440, e * 1440
    pairs = []
    for s in np.unique(sec):
        q = np.where((k == 0) & (sec == s))[0]
        q = q[np.argsort(t[q])]
        for j in np.array_split(q, max(1, round(len(q) / 5))):
            j1 = np.where((k == 1) & (t > t[j].min() - .1) & (t < t[j].max() + .95))[0]
            if len(j) > 1 and len(j1) > 1:
                m = [(np.average(oc[x], weights=er[x] ** -2.), np.sum(er[x] ** -2.) ** -.5) for x in (j, j1)]
                pairs.append((*m[0], *m[1]))
    p = np.array(pairs)
    v = p[:, 1] ** 2 + p[:, 3] ** 2
    chi_pm = [float(np.sum((d - np.average(d, weights=1 / v)) ** 2 / v)) for d in (p[:, 0] - p[:, 2], p[:, 0] + p[:, 2])]
    print(f"   {names[src]}: {len(t)} times, mean period {c[1]:.6f} d, secondary at phase {c[2] / c[1]:.4f}")
    check("chi2 of a constant period", chi, lo, hi, "%.0f")
    check(f"correlation of primary and secondary shifts ({len(p)} groups)", pearsonr(p[:, 0], p[:, 2])[0], rlo, .95, "%.2f")
    check("chi2 if both shift equally / chi2 if they shift in opposite directions (starspots)", chi_pm[0] / chi_pm[1], 0, .2, "%.2f")
    S[src] = (t, e, k, n, A)
t, e, k, n, A = S[1]
sc = E["tess_light_s"][E["source"] == 1] / 86400


# ---------------------------------------------------------------- 2. blind search for the outer period
def kepler(tt, P, Tp, ecc):
    Mn = (2 * np.pi * (tt - Tp) / P + np.pi) % (2 * np.pi) - np.pi
    Ec = Mn + ecc * np.sin(Mn)
    for _ in range(40):
        Ec = Ec - (Ec - ecc * np.sin(Ec) - Mn) / (1 - ecc * np.cos(Ec))
    return np.cos(Ec) - ecc, np.sqrt(1 - ecc ** 2) * np.sin(Ec)


print("\n2. Outer period from the TESS times alone (eccentric light-travel orbit, no Gaia input)")
grid = 1 / np.arange(1 / 700, 1 / 60, 1 / 1900 / 10)
scan = []
for P in grid:
    cand = [(0, 0)] + [(ec, T) for ec in (.3, .6) for T in np.arange(0, 1, 1 / 12)]
    scan.append(min(lsq(np.c_[A, np.stack(kepler(t, P, 2500 + T * P, ec), 1)], t, e)[1] for ec, T in cand))
scan = np.array(scan)
b = scan.argmin()
far = np.abs(1 / grid - 1 / grid[b]) > .8 / 1900
check("best outer period, 60 to 700 d (d)", grid[b], 208, 219, "%.1f")
check("chi2 at that period", scan[b], 280, 305, "%.0f")
EMAX = .9
print(f"   Every minimum is now refined with period, periastron and eccentricity free, all with the same bounds 0 <= e <= {EMAX}")


def polish(P, shift=0., first=None):
    """Refine one minimum of the scan; the period stays inside that minimum. Returns values, errors, chi2."""
    y0 = (t + shift - P0 * n) / e
    A5 = np.c_[A[:, 0], n / 500, k]

    def res(q):
        X = np.c_[A5, np.stack(kepler(t + shift, *q), 1)] / e[:, None]
        return y0 - X @ np.linalg.lstsq(X, y0, rcond=None)[0]

    df = .8 / 1900
    seeds = [first] if first is not None else sorted(
        ((P, 2500 + T * P, ec) for ec in (.05, .3, .6, .8) for T in np.arange(0, 1, 1 / 12)), key=lambda q: np.sum(res(q) ** 2))[:8]
    fits = [least_squares(res, q, x_scale=[P * .003, P * .02, .1], xtol=1e-10, ftol=1e-10,
                          bounds=([1 / (1 / P + df), q[1] - .6 * P, 0], [1 / (1 / P - df), q[1] + .6 * P, EMAX])) for q in seeds]
    q = min(fits, key=lambda z: z.cost)
    return q.x, np.sqrt(np.diag(np.linalg.pinv(q.jac.T @ q.jac))), 2 * q.cost


tops = []
for q in np.argsort(scan):
    if all(abs(1 / grid[q] - f) > 1 / 1900 for f in tops):
        tops.append(1 / grid[q])
    if len(tops) == 5:
        break
fits = sorted((polish(1 / f) for f in tops), key=lambda z: z[2])
for x, s, c in fits:
    print(f"      P {x[0]:7.2f} +- {s[0]:5.2f} d, e {x[2]:.3f}{' (at the bound)' if x[2] > EMAX - 1e-3 else ''}: chi2 {c:.2f}, worse by {c - fits[0][2]:.2f}")
KEP, KERR, KCHI = fits[0]
check("refined period (d)", KEP[0], 213.5, 213.8, "%.2f")
check("   its error (d)", KERR[0], .45, .55, "%.2f")
check("   eccentricity", KEP[2], .60, .65, "%.3f")
check("   chi2", KCHI, 287.8, 288.8, "%.2f")
check("next best period (d)", fits[1][0][0], 320, 323, "%.1f")
check("   chi2 worse by", fits[1][2] - KCHI, 17, 18, "%.2f")
check("the same orbit with exact TESS positions instead of the Earth's centre: change of period (d)", polish(KEP[0], sc, KEP)[0][0] - KEP[0], -.05, .05, "%.4f")
check("   change of chi2", polish(KEP[0], sc, KEP)[2] - KCHI, -1, 1, "%.3f")
quad = np.c_[A, (n / 500) ** 2]
fine = 1 / np.arange(1 / 700, 1 / 60, 1 / 1900 / 60)
loose = np.array([lsq(np.c_[quad, *[f(2 * np.pi * h * (t - 2500) / P) for h in (1, 2) for f in (np.sin, np.cos)]], t, e)[1] for P in fine])
twice = (fine > 400) & (fine < 470)
check("looser search (two free sine waves and a drift, fine grid): best period (d)", fine[loose.argmin()], 212, 217, "%.1f")
check(f"   about twice that period ({fine[twice][loose[twice].argmin()]:.0f} d) is worse by only", loose[twice].min() - loose.min(), 2.7, 3.2, "%.2f")

# ---------------------------------------------------------------- 3. direct three-body integration
AST, H, V, I = table("gaia_dr4_astrometry"), table("gaia_dr4_g"), table("gaia_dr4_rv"), table("inclination")
ta = AST["btjd_tdb"]
TREF, TMIN, TMAX = 2000.0, -140.0, 3650.0


def elements(mu, P, k1, h1, inc, Om, L):
    ecc, w = np.hypot(k1, h1), np.arctan2(h1, k1)
    Mn = (L - w + np.pi) % (2 * np.pi) - np.pi
    Ec = brentq(lambda x: x - ecc * np.sin(x) - Mn, -np.pi - 1, np.pi + 1, xtol=1e-15)
    nn = 2 * np.pi / P
    a = (mu / nn ** 2) ** (1 / 3)
    r, s = 1 - ecc * np.cos(Ec), np.sqrt(1 - ecc ** 2)
    X, U = a * np.array([np.cos(Ec) - ecc, s * np.sin(Ec)]), a * nn / r * np.array([-np.sin(Ec), s * np.cos(Ec)])
    cw, sw, cO, sO, ci, si = np.cos(w), np.sin(w), np.cos(Om), np.sin(Om), np.cos(inc), np.sin(inc)
    B = np.array([[cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci], [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci],
                  [sw * si, cw * si]])  # x = north, y = east, z = away from us
    return B @ X, B @ U


def start(p):
    mA = p["mEB"] / (1 + p["q"])
    m = np.array([mA, p["mEB"] - mA, p["mC"]])
    M12, M = m[0] + m[1], m.sum()
    r0, v0 = elements(G * M12, p["P1"], p["k1"], p["h1"], p["i1"], p["Om2"] + p["dOm"], p["L1"])
    R0, U0 = elements(G * M, p["P2"], p["k2"], p["h2"], p["i2"], p["Om2"], p["L2"])
    x = np.array([-m[1] / M12 * r0 - m[2] / M * R0, m[0] / M12 * r0 - m[2] / M * R0, M12 / M * R0])
    v = np.array([-m[1] / M12 * v0 - m[2] / M * U0, m[0] / M12 * v0 - m[2] / M * U0, M12 / M * U0])
    return m, x, v


# mass scale and light share used as priors in the joint fit: Mann et al. (2019) and Pecaut & Mamajek (2013, updated)
_mk = np.linspace(4.2, 11, 2000)
_m = 10 ** np.polyval([-2.13e-4, 1.42e-4, 7.87e-3, -8.43e-4, -.208, -.642], _mk - 7.5)
_gm = np.array([.093, .102, .123, .162, .184, .23, .27, .37, .40, .44, .47, .50, .54, .57])
_gM = np.array([14.40, 14.26, 13.35, 12.45, 12.04, 11.21, 10.87, 10.05, 9.67, 9.29, 8.98, 8.82, 8.44, 8.16])


def prior_penalty(p):
    pr, m = MODEL["priors"], start(p)[0]
    ks = -2.5 * np.log10(np.sum(10 ** (-.4 * np.interp(np.clip(m, .075, .75), _m[::-1], _mk[::-1]))))
    fl = 10 ** (-.4 * np.interp(np.clip(m, .093, .57), _gm, _gM))
    z = [(p["q"] - pr["q"][0]) / pr["q"][1], (p["h1"] - pr["h1"][0]) / pr["h1"][1], (ks - pr["Ks_total_mag"][0]) / pr["Ks_total_mag"][1],
         np.log(p["eps"] / (fl[2] / fl.sum())) / pr["ln_light_share_minus_main_sequence"][1]]
    return float(np.sum(np.square(z)))


def closest_f(_, y):  # sky separation of the pair is smallest when this crosses zero upwards
    return (y[3] - y[0]) * (y[12] - y[9]) + (y[4] - y[1]) * (y[13] - y[10])


def closest_b(_, y):
    return closest_f(_, y)


closest_f.direction, closest_b.direction = 1, -1


def integrate(p):
    """Mid-eclipse times (light travel included), kinds (0 = star A hidden), |cos i| at each, star C at the Gaia times, velocity of the pair."""
    m, x, v = start(p)
    M12 = m[0] + m[1]

    def rhs(_, y):
        q = y[:9].reshape(3, 3)
        a01, a02, a12 = (G * d / (d @ d) ** 1.5 for d in (q[1] - q[0], q[2] - q[0], q[2] - q[1]))
        return np.concatenate([y[9:], m[1] * a01 + m[2] * a02, -m[0] * a01 + m[2] * a12, -m[0] * a02 - m[1] * a12])

    y0 = np.concatenate([x.ravel(), v.ravel()])
    opt = dict(method="DOP853", rtol=1e-12, atol=1e-14)
    tg = np.unique(np.concatenate([ta, V["btjd_tdb"]]))
    fw = solve_ivp(rhs, (TREF, TMAX), y0, events=closest_f, **opt)
    bw = solve_ivp(rhs, (TREF, TMIN), y0, events=closest_b, t_eval=tg[::-1], **opt)
    Te = np.concatenate([bw.t_events[0][::-1], fw.t_events[0]])
    Y = np.concatenate([bw.y_events[0][::-1], fw.y_events[0]])
    kind = np.where(Y[:, 5] - Y[:, 2] < 0, 0, 1)
    a_in = (G * M12 * (p["P1"] / 2 / np.pi) ** 2) ** (1 / 3)
    cosi = np.hypot(Y[:, 3] - Y[:, 0], Y[:, 4] - Y[:, 1]) / a_in
    Te = Te + (m[0] * Y[:, 2] + m[1] * Y[:, 5]) / M12 / C_AU
    yb = bw.y[:, ::-1]
    return dict(m=m, Te=Te, kind=kind, cosi=cosi, C=yb[6:9][:, np.searchsorted(tg, ta)],
                vz=-m[2] / M12 * yb[17][np.searchsorted(tg, V["btjd_tdb"])] * KMS, a_in=a_in)


def nearest(x, y):
    j = np.clip(np.searchsorted(x, y), 1, len(x) - 1)
    return j - (np.abs(x[j - 1] - y) < np.abs(x[j] - y))


def etv_chi2(r):
    te = np.empty(len(t))
    for kk in (0, 1):
        x = r["Te"][r["kind"] == kk]
        te[k == kk] = x[nearest(x, t[k == kk])]
    return float(np.sum(((t - te) / e) ** 2)), (t - te) * 1440


Cinv = np.linalg.inv(np.array(MODEL["eclipse_geometry"]["cos_i_covariance"]))


def geo_chi2(r):
    j = np.clip(np.searchsorted(r["Te"], I["btjd_tdb"]), 5, len(r["Te"]) - 6)
    d = I["abs_cos_i"] - np.array([r["cosi"][x - 5:x + 5].mean() for x in j])
    return float(d @ Cinv @ d)


yr = (ta - 936.875) / 365.25
sn, cs = np.sin(np.radians(AST["scan_angle_deg"])), np.cos(np.radians(AST["scan_angle_deg"]))
five = np.c_[sn, cs, sn * yr, cs * yr, AST["parallax_factor"]]  # position, proper motion, parallax
ea = np.hypot(AST["err_mas"], 0.06)  # 0.06 mas added to Gaia's errors, as in the fit


def tilt(p):
    return np.degrees(np.arccos(np.cos(p["i1"]) * np.cos(p["i2"]) + np.sin(p["i1"]) * np.sin(p["i2"]) * np.cos(p["dOm"])))


print("\n3. Three-body integration of the two published least-squares solutions (nothing fitted here except position, motion and parallax)")
total = {}
single = lsq(five, AST["along_scan_mas"], ea)[1]
check("Gaia astrometry, chi2 of a single star (82 transits)", single, 700, 730, "%.0f")
for name, lim in (("co_rotating", (32, 36)), ("counter_rotating", (140, 145))):
    p = MODEL["parameters_" + name]
    r = integrate(p)
    MODEL[name] = r
    chi, res = etv_chi2(r)
    f = MODEL["parallax_mas"] * (p["eps"] - (1 - p["eps"]) * p["mC"] / p["mEB"])  # light centre per AU of star C's orbit
    s1, chi1 = lsq(five, AST["along_scan_mas"] - f * (r["C"][1] * sn + r["C"][0] * cs), ea)
    print(f"   {name.replace('_', '-')} solution: outer period {p['P2']:.2f} d, e {np.hypot(p['k2'], p['h2']):.2f}, masses {r['m'][0]:.2f} + {r['m'][1]:.2f} + {r['m'][2]:.2f} Msun")
    check("tilt between the orbits (deg)", tilt(p), *lim, "%.1f")
    pub = MODEL["fit_statistics"][name]
    for lab, v, key in (("310 eclipse times", chi, "eclipse_times"), ("82 Gaia transits", chi1, "gaia_astrometry"), ("the inclination in 12 sectors", geo_chi2(r), "inclination")):
        w = pub["observational_chi2"][key]
        check(f"JOINT fit: chi2 of {lab} (published {w:.2f})", v, w - .15, w + .15, "%.2f")
    pen = prior_penalty(p)
    check(f"JOINT fit: penalty from the priors (published {pub['prior_penalty']:.2f})", pen, pub["prior_penalty"] - .1, pub["prior_penalty"] + .1, "%.2f")
    total[name] = (chi + chi1 + geo_chi2(r), pen)
    check("parallax (mas)", s1[4], 6.18, 6.25, "%.3f")

d_obs = total["co_rotating"][0] - total["counter_rotating"][0]
check("co- minus counter-rotating, observational chi2 only", d_obs, .9, 1.7, "%.2f")
check("co- minus counter-rotating, penalised objective (observations + priors)", d_obs + total["co_rotating"][1] - total["counter_rotating"][1], .5, 1.1, "%.2f")

# ---------------------------------------------------------------- 4. the pair's orbit is turning
print("\n4. Inclination of the pair, measured from the shape of the eclipses")
W = np.linalg.inv(np.array(MODEL["eclipse_geometry"]["cos_i_covariance"]))
yy, ci = (I["btjd_tdb"] - 2800) / 365.25, I["abs_cos_i"]
for nm, X, lo, hi in (("chi2 of a constant inclination (12 sectors)", np.ones((12, 1)), 150, 240), ("chi2 of a steady change", np.c_[np.ones(12), yy], 4, 12)):
    Cv = np.linalg.inv(X.T @ W @ X)
    s = Cv @ X.T @ W @ ci
    check(nm, float((ci - X @ s) @ W @ (ci - X @ s)), lo, hi, "%.1f")
check("change of cos i per year", s[1], -.0037, -.0025, "%.5f")
check("   significance under the adopted eclipse geometry and covariance (sigma)", -s[1] / np.sqrt(Cv[1, 1]), 13, 15, "%.1f")


def slope_sigma(keep, X):
    Wi = np.linalg.inv(np.array(MODEL["eclipse_geometry"]["cos_i_covariance"])[np.ix_(keep, keep)])
    V = np.linalg.pinv(X.T @ Wi @ X)
    return float(-(V @ X.T @ Wi @ ci[keep])[1] / np.sqrt(V[1, 1]))


base = np.c_[np.ones(12), yy]
check("   lowest value when any one sector is left out", min(slope_sigma(np.arange(12) != q, base[np.arange(12) != q]) for q in range(12)), 11, 12, "%.1f")
chip = I["camera"] * 10 + I["ccd"]
check("   with a free offset for each camera/CCD", slope_sigma(np.arange(12), np.c_[base, *[(chip == q).astype(float) for q in np.unique(chip)[1:]]]), 10, 12, "%.1f")

# ---------------------------------------------------------------- 5. prediction from TESS alone
def sky(x, y):  # size and orientation on the sky (four constants) are free: eclipse times cannot give them
    return np.c_[five, x * sn, y * sn, x * cs, y * cs]


def shares(pred, P, e2, lim_p, lim_t):
    rng = np.random.default_rng(1)
    rp = [lsq(sky(*kepler(ta, 10 ** rng.uniform(np.log10(80), np.log10(800)), 3000 * rng.random(), e2)), AST["along_scan_mas"], ea)[1] for _ in range(3000)]
    rt = [lsq(sky(*kepler(ta, P, P * rng.random(), e2)), AST["along_scan_mas"], ea)[1] for _ in range(1000)]
    check("   share of 3,000 random periods (80 to 800 d) that do as well", np.mean(np.array(rp) <= pred), 0, lim_p, "%.4f")
    check("   share of random phases at the same period that do as well", np.mean(np.array(rt) <= pred), 0, lim_t, "%.3f")


print("\n5a. PREDICTION from eclipse times ALONE: the light-travel orbit refined in part 2, against Gaia astrometry it never saw")
print(f"   P {KEP[0]:.2f} d, e {KEP[2]:.3f}; no eclipse shapes, masses or Gaia values were used, not even as a start")
pred = lsq(sky(*kepler(ta, *KEP)), AST["along_scan_mas"], ea)[1]
check("chi2 of 82 Gaia transits", pred, 82, 84, "%.1f")
shares(pred, KEP[0], KEP[2], .003, .06)

print("\n5b. PREDICTION from the three-body fit to TESS data (Gaia epoch astrometry withheld). Not timing-only: uses eclipse shapes (inclinations),")
print("   2MASS Ks mass scale with Gaia's 6.215 mas parallax, and fixed sky node 135.8 deg. Eight of 16 successful starts used timing-derived P/phase/e.")
for key, lim, times in (("parameters_tess_only", (75, 76.5), (281, 283)), ("parameters_tess_only_early_stop", (77, 79), (282, 286))):
    p = MODEL[key]
    r = integrate(p)
    e2 = np.hypot(p["k2"], p["h2"])
    if key.endswith("stop"):
        print("   the first draft's version of this fit, Gaia-informed start and stopped before it converged (for the record only)")
    print(f"   P {p['P2']:.2f} d, e {e2:.2f}")
    check("that fit: chi2 of 310 eclipse times", etv_chi2(r)[0], *times, "%.1f")
    nrm = np.linalg.svd(r["C"].T, full_matrices=False)
    xy = nrm[0][:, :2] * nrm[1][:2]
    pred = lsq(sky(*xy.T), AST["along_scan_mas"], ea)[1]
    check("chi2 of 82 Gaia transits", pred, *lim, "%.1f")
    if not key.endswith("stop"):
        shares(pred, p["P2"], e2, .003, .02)

# ---------------------------------------------------------------- 6. which star is eclipsed?
D = table("centroids")
Am, y, Wt = [], [], np.zeros((2 * len(D["sector"]),) * 2)
for q in range(len(D["sector"])):
    Am += [[1, 0, D["theta_deg"][q] * D["out_E"][q]], [0, 1, D["theta_deg"][q] * D["out_N"][q]]]
    y += [D["dE"][q], D["dN"][q]]
    Wt[2 * q:2 * q + 2, 2 * q:2 * q + 2] = np.linalg.inv([[D["sE"][q] ** 2 + .3 ** 2, D["cEN"][q]], [D["cEN"][q], D["sN"][q] ** 2 + .3 ** 2]])
Am, y = np.array(Am), np.array(y)
Cv = np.linalg.inv(Am.T @ Wt @ Am)
s = Cv @ Am.T @ Wt @ y
chi = float((y - Am @ s) @ Wt @ (y - Am @ s))
Cv *= max(1, chi / (len(y) - 3))
Si = np.linalg.inv(Cv[:2, :2])
nb = np.array([D["neighbour_E"].mean(), D["neighbour_N"].mean()])
print("\n6. Position of the light lost in eclipse, 12 sectors, one colour term fitted (TESS shifts red light outward)")
print("   raw offsets (arcsec): " + ", ".join(f"S{int(a)} {np.hypot(b1, c1):.1f}" for a, b1, c1 in zip(D["sector"], D["dE"], D["dN"])))
check("offset from TIC 365050914 (arcsec)", float(np.hypot(*s[:2])), 0, .5, "%.2f")
check("offset from TIC 365050914 (sigma)", float(np.sqrt(s[:2] @ Si @ s[:2])), 0, 2.5, "%.1f")
check("offset from the G = 14.9 neighbour 19 arcsec away (sigma)", float(np.sqrt((s[:2] - nb) @ Si @ (s[:2] - nb))), 50, 200, "%.0f")

r = MODEL["co_rotating"]
j = nearest(r["Te"], H["btjd_tdb"])
dt = (H["btjd_tdb"] - r["Te"][j]) * 24
rel = H["flux"] / np.median(H["flux"][np.abs(dt) > 1.35])
print("   Gaia G photometry of this one source, which Gaia separates from the neighbour. Not used in any fit:")
for q in np.where(np.abs(dt) < .55)[0]:
    print(f"      BTJD {H['btjd_tdb'][q]:9.3f}  {dt[q]:+.2f} h from predicted {'secondary' if r['kind'][j[q]] else 'primary'} eclipse: {100 * (rel[q] - 1):+.1f}%")
check("Gaia measurements within 0.55 h of a predicted eclipse", int(np.sum(np.abs(dt) < .55)), 5, 5, "%d")
check("   the shallowest of them (%)", 100 * (rel[np.abs(dt) < .55].max() - 1), -6, -3, "%.1f")
check("   the deepest of them (%)", 100 * (rel[np.abs(dt) < .55].min() - 1), -28, -23, "%.1f")
check("faintest of all measurements more than 1.35 h from eclipse (%)", 100 * (rel[np.abs(dt) > 1.35].min() - 1), -2.5, 0, "%.1f")

# ---------------------------------------------------------------- 7. Gaia velocities (weak test)
nall, nfin, u = len(V["rv_kms"]), int(np.isfinite(V["rv_kms"]).sum()), V["used"] == 1
vv, ev, tv = V["rv_kms"][u], np.hypot(V["err_kms"][u], 5), V["btjd_tdb"][u]
prim = r["Te"][r["kind"] == 0]
ph = 2 * np.pi * (tv - prim[nearest(prim, tv)]) / P0
Kab = 2 * np.pi * r["a_in"] / P0 * KMS
KA, KB = Kab * r["m"][1] / r["m"][:2].sum(), Kab * r["m"][0] / r["m"][:2].sum()


def rvchi(shift):
    sph = np.sin(ph + shift)
    a, b_ = (np.subtract.outer(vv - r["vz"][u] - q, np.linspace(-80, 60, 281)) for q in (-KA * sph, KB * sph))
    return float((np.minimum(a ** 2, b_ ** 2) / ev[:, None] ** 2).sum(0).min())


print(f"\n7. Gaia velocities: {nall} epochs, {nfin} with a velocity, {int(u.sum())} usable (valid by Gaia's flag and not marked an outlier).")
print("   5 km/s is added in quadrature to each error. The lines of the two stars are blended, so each value is compared with whichever star fits better")
check("epochs in the Gaia table", nall, 51, 51, "%d")
check("   with a finite velocity", nfin, 48, 48, "%d")
check("   usable: valid flag set, outlier flag 0, finite", int(np.sum((V["gaia_valid"] == 1) & (V["gaia_outlier"] == 0) & np.isfinite(V["rv_kms"]) & u)), 11, 11, "%d")
check("chi2 of a constant velocity", float(np.sum(((vv - np.average(vv, weights=ev ** -2.)) / ev) ** 2)), 235, 255, "%.0f")
c0 = rvchi(0)
check("chi2 of the predicted pair velocities (only the zero point fitted)", c0, 15, 32, "%.0f")
check("share of random phases that do as well (weak evidence only)", np.mean([rvchi(q) <= c0 for q in np.arange(0, 2 * np.pi, .02)]), 0, .1, "%.3f")

# ---------------------------------------------------------------- 8. stability
print("\n8. Stability (Mardling & Aarseth 2001), without their bonus for tilted orbits")
for name in ("co_rotating", "counter_rotating"):
    p = MODEL["parameters_" + name]
    a1 = (G * p["mEB"] * (p["P1"] / 2 / np.pi) ** 2) ** (1 / 3)
    a2 = (G * (p["mEB"] + p["mC"]) * (p["P2"] / 2 / np.pi) ** 2) ** (1 / 3)
    e2 = np.hypot(p["k2"], p["h2"])
    crit = 2.8 * ((1 + p["mC"] / p["mEB"]) * (1 + e2) / np.sqrt(1 - e2)) ** .4
    print(f"   {name.replace('_', '-')} solution")
    check("outer closest approach / inner orbit size", a2 * (1 - e2) / a1, 14, 17, "%.1f")
    check("   limit on that ratio", crit, 3.4, 4, "%.2f")
    check("outer / inner semi-major axis", a2 / a1, 24.5, 26, "%.1f")
    check("   the same limit as a semi-major-axis ratio, divided by (1 - e)", crit / (1 - e2), 5.4, 6.6, "%.2f")
    try:
        import rebound
    except ImportError:
        print("   SKIPPED 5,000-year integration (package rebound is not installed)")
        continue
    m, x, v = start(p)
    sim = rebound.Simulation()
    sim.G, sim.integrator, sim.dt = G, "whfast", P0 / 25
    for mm, xx, uu in zip(m, x, v):
        sim.add(m=mm, x=xx[0], y=xx[1], z=xx[2], vx=uu[0], vy=uu[1], vz=uu[2])
    a, ee = [], []
    for tt in np.linspace(0, 5000 * 365.25, 1500):
        sim.integrate(tt, exact_finish_time=0)
        o = sim.orbits()[1]
        a.append(o.a)
        ee.append(o.e)
    check("5,000 years: spread of the outer orbit size", np.ptp(a) / np.mean(a), 0, .01, "%.4f")
    check("5,000 years: spread of the outer eccentricity", np.ptp(ee), 0, .02, "%.4f")

# ---------------------------------------------------------------- 9. posterior
print("\n9. Posterior ranges and convergence, from the saved chain summaries (medians and 68% ranges; these are not the least-squares values of part 3)")
DR, MO, AC = table("posterior_draws"), table("chain_moments"), table("chain_autocorrelation")
TH = [q for q in DR if q not in ("solution", "walker")]


def derived(d):
    mA = d["mEB"] / (1 + d["q"])
    return dict(P_out_d=d["P2"], e_out=np.hypot(d["k2"], d["h2"]), tilt_deg=tilt(d), M_C=d["mC"], M_A=mA, M_B=d["mEB"] - mA)


for sol, name in ((1, "co_rotating"), (2, "counter_rotating")):
    print(f"   {name.replace('_', '-')} solution")
    d = {q: v[DR["solution"] == sol] for q, v in DR.items()}
    for q, v in derived(d).items():
        w = MODEL["mcmc"]["published"][name][q]
        lo, md, hi = np.percentile(v, [15.87, 50, 84.13])
        sg = (w["plus"] + w["minus"]) / 2
        check(f"{q}: median ({md:.4g} +{hi - md:.2g} -{md - lo:.2g}) minus published ({w['median']:.4g} +{w['plus']:.2g} -{w['minus']:.2g}), in sigma", (md - w["median"]) / sg, -.15, .15, "%.3f")
        check("   68% width / published width", (hi - lo) / (2 * sg), .88, 1.12, "%.3f")
    u, m = MO["solution"] == sol, MO["n_steps"][0]
    rh = {}
    for q in [c[:-5] for c in MO if c.endswith("_mean")]:
        w = MO[q + "_var"][u].mean()
        rh[q] = np.sqrt((w * (m - 1) / m + MO[q + "_mean"][u].var(ddof=1)) / w)
    w = MODEL["mcmc"]["split_rhat_max"][name]
    check(f"largest split R-hat, {max(rh, key=rh.get)} (published {w:.3f}; target 1.01)", max(rh.values()), w - .002, w + .002, "%.4f")
    u, tau = AC["solution"] == sol, []
    for q in TH:
        cs = 2 * np.cumsum(AC[q][u]) - 1
        tau.append(cs[np.argmax(np.arange(len(cs)) >= 5 * cs)])
    w = MODEL["mcmc"]["tau_max"][name]
    check(f"longest autocorrelation time, {TH[int(np.argmax(tau))]} (published {w:.1f} steps)", max(tau), w * .99, w * 1.01, "%.1f")
    check("run length in autocorrelation times (target 50)", MODEL["mcmc"]["steps_after_burn"][name] / max(tau), 35, 60, "%.0f")

# ---------------------------------------------------------------- 10. forecasts
print("\n10. Forecast primary eclipses: 60 posterior draws per solution, integrated to 2027 all at once with DOP853")
FC = MODEL["forecasts"]
NF = np.array([f["epoch"] for f in FC])


def batch_times(ps, tend):
    """Eclipse times of many parameter sets, integrated together. Returns one (times, kinds) pair per set."""
    st = [start(p) for p in ps]
    N, m = len(ps), np.array([q[0] for q in st]).T
    y0 = np.concatenate([np.array([q[1] for q in st]).reshape(N, 9).T, np.array([q[2] for q in st]).reshape(N, 9).T]).ravel()
    out = [[] for _ in ps]

    def rhs(_, y):
        y = y.reshape(6, 3, N)
        a01, a02, a12 = (G * d / np.sum(d * d, 0) ** 1.5 for d in (y[1] - y[0], y[2] - y[0], y[2] - y[1]))
        return np.concatenate([y[3:], (m[1] * a01 + m[2] * a02)[None], (-m[0] * a01 + m[2] * a12)[None], (-m[0] * a02 - m[1] * a12)[None]]).ravel()

    def g(y):
        y = y.reshape(6, 3, N)
        return (y[1, 0] - y[0, 0]) * (y[4, 0] - y[3, 0]) + (y[1, 1] - y[0, 1]) * (y[4, 1] - y[3, 1])

    sg = np.sign(tend - TREF)
    so = DOP853(rhs, TREF, y0, tend, rtol=1e-12, atol=1e-14, max_step=P0 / 8)
    g0 = sg * g(so.y)
    while so.status == "running":
        so.step()
        g1 = sg * g(so.y)
        q = np.where((g0 < 0) & (g1 >= 0))[0]
        if len(q):
            f = so.dense_output()
            a, b, ga, gb = np.full(len(q), so.t_old), np.full(len(q), so.t), g0[q], g1[q]
            for it in range(9):  # false position with halving (Illinois)
                x = (a * gb - b * ga) / (gb - ga)
                Y = f(x).reshape(18, N, len(q))[:, q, np.arange(len(q))]
                gx = sg * ((Y[3] - Y[0]) * (Y[12] - Y[9]) + (Y[4] - Y[1]) * (Y[13] - Y[10]))
                up = gx >= 0
                b, gb, ga = np.where(up, x, b), np.where(up, gx, gb), np.where(up, ga / 2, ga)
                a, ga, gb = np.where(up, a, x), np.where(up, ga, gx), np.where(up, gb, gb / 2)
            lt = (m[0][q] * Y[2] + m[1][q] * Y[5]) / (m[0][q] + m[1][q]) / C_AU
            for j, kk, tt in zip(q, np.where(Y[5] < Y[2], 0, 1), x + lt):
                out[j].append((tt, kk))
        g0 = g1
    return out


FR = {}
for sol, name in ((1, "co_rotating"), (2, "counter_rotating")):
    u = np.where(DR["solution"] == sol)[0]
    u = u[np.linspace(0, len(u) - 1, 60).astype(int)]
    ps = [dict(MODEL["mcmc"]["reference"][name], **{q: DR[q][j] for q in TH}) for j in u]
    late, early = batch_times(ps, FC[-1][("pro", "ret")[sol - 1]]["btjd"] + 3), batch_times(ps, t.min() - 3)
    T, Vc = [], []
    for j, p in enumerate(ps):
        a = np.array(sorted(early[j] + late[j]))
        te = np.empty(len(t))
        for kk in (0, 1):
            x = a[a[:, 1] == kk, 0]
            te[k == kk] = x[nearest(x, t[k == kk])]
        s = np.hypot(e, np.exp(p["ljt"]) / 86400)  # same free jitter as in the fit
        X = np.c_[np.ones(len(t)), n / 500, k] / s[:, None]
        C3 = np.linalg.inv(X.T @ X)
        c = C3 @ X.T @ ((t - te) / s)  # epoch, period and secondary offset: marginalised in the fit, so their covariance counts below
        x = a[a[:, 1] == 0, 0]
        nx = np.round((x - 1713.4048) / P0)
        z = np.array([np.where(nx == q)[0][0] for q in NF])
        B = np.c_[np.ones(len(NF)), NF / 500]
        T.append(x[z] + B @ c[:2])
        Vc.append(np.einsum("ij,jk,ik->i", B, C3[:2, :2], B))
    T, Vc = np.array(T), np.mean(Vc, 0)
    FR[name] = np.median(T, 0)
    key = ("pro", "ret")[sol - 1]
    print(f"   {name.replace('_', '-')} solution")
    for j, f in enumerate(FC):
        w = f[key]
        check(f"BJD {w['btjd'] + 2457000:.4f} (epoch {f['epoch']}): recomputed minus published (min)", (FR[name][j] - w["btjd"]) * 1440, -.06, .06, "%.3f")
        check(f"   total 1-sigma error (min; published {w['err_min']:.3f})", np.sqrt(T[:, j].var(ddof=1) + Vc[j]) * 1440, .75 * w["err_min"], 1.3 * w["err_min"], "%.3f")
        check("   part from the pair's own epoch and period (min)", np.sqrt(Vc[j]) * 1440, .055, .075, "%.3f")

print("\nALL CHECKS PASSED" if not bad else f"\n{bad} CHECK(S) FAILED")
sys.exit(bool(bad))
