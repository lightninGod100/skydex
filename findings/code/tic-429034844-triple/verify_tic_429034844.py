#!/usr/bin/env python3
"""Check the TIC 429034844 compact-triple finding from the small tables next to this file (numpy + scipy, a few minutes).

It repeats the key steps with code that is separate from the discovery fit: its own three-body equations and a different
integrator (DOP853). It starts from measured eclipse times, not from TESS images. Every line prints the value and PASS or FAIL."""
import csv, json, pathlib, sys
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, least_squares
from scipy.stats import pearsonr

HERE = pathlib.Path(__file__).resolve().parent
G, C_AU, KMS = 2.9591220828559115e-4, 173.1446326846693, 1731.456836805556  # AU, Msun, day
bad = 0


def table(name):
    with open(HERE / name, encoding="utf-8") as f:
        rows = list(csv.DictReader(l for l in f if not l.startswith("#")))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def check(label, value, lo, hi, fmt="%.4g"):
    global bad
    ok = lo <= value <= hi
    bad += not ok
    print(("PASS " if ok else "FAIL ") + label + ": " + fmt % value + "   (expected " + fmt % lo + " to " + fmt % hi + ")")


def lsq(A, y, e):
    c = np.linalg.lstsq(A / e[:, None], y / e, rcond=None)[0]
    return c, float(np.sum(((y - A @ c) / e) ** 2))


# ---------------------------------------------------------------- 1. eclipse times against a constant period
E = table("tic429034844_eclipse_times.csv")
t, e, k = E["btjd_tdb"], E["err_d"], E["kind"]
P0 = 0.93399
n = np.round((t - t.min() - np.where(k == 1, 0.469, 0)) / P0)
A = np.c_[np.ones(len(t)), n, k]
c, chi_line = lsq(A, t, e)
oc = (t - A @ c) * 1440
print(f"\n1. {len(t)} eclipses ({int((k == 0).sum())} primary, {int((k == 1).sum())} secondary), mean period {c[1]:.7f} d, "
      f"secondary at phase {c[2] / c[1]:.4f}")
check("chi2 of a constant period (114 times)", chi_line, 4000, 5200, "%.0f")
check("rms of observed minus constant period (min)", oc.std(), 4.5, 5.4)

# ---------------------------------------------------------------- 2. do primary and secondary move together?
o = np.argsort(t)
pairs = []
for i in np.where(k == 0)[0]:
    j = np.where((k == 1) & (np.abs(t - t[i]) < 0.6 * P0))[0]
    if len(j) == 2:
        pairs.append((oc[i], oc[j].mean()))
pairs = np.array(pairs)
print(f"\n2. {len(pairs)} primaries with a secondary on each side")
check("correlation of primary and secondary shifts", pearsonr(*pairs.T)[0], 0.95, 0.99)

# ---------------------------------------------------------------- 3. outer period from TESS alone, no orbit model
tr = t - t.mean()
f = np.arange(1 / 40, 1 / 8, 1 / 750 / 12)
eh = np.hypot(e, 0.14 / 1440)
chi = np.array([lsq(np.c_[A, *[g(2 * np.pi * h * q * tr) for h in (1, 2, 3) for g in (np.sin, np.cos)]], t, eh)[1] for q in f])
b = chi.argmin()
far = np.abs(1 / f - 1 / f[b]) > 0.3
print("\n3. Fourier scan, 8 to 40 d, three harmonics, Gaia not used")
check("best outer period (d)", 1 / f[b], 23.33, 23.42, "%.3f")
check("chi2 at the best period", chi[b], 80, 140, "%.0f")
check("chi2 of the next best alias minus the best", chi[far].min() - chi[b], 40, 100, "%.0f")

# ---------------------------------------------------------------- 4. direct three-body integration
MODEL = json.loads((HERE / "tic429034844_model.json").read_text(encoding="utf-8"))
p = MODEL["parameters"]
V = table("tic429034844_gaia_dr4_rv.csv")
use = V["used"] == 1
tv, vv, ev = V["btjd_tdb"][use], V["rv_kms"][use], V["err_kms"][use]
AST = table("tic429034844_gaia_dr4_astrometry.csv")
ta = AST["btjd_tdb"]
UNI = np.arange(20.0, 3240.0, 0.5)
T0, TMIN, TMAX = 2473.0, -125.0, 3240.0  # Gaia photometry starts at BTJD -109.6


def elements(mu, P, k1, h1, inc, Om, L):
    ecc, w = np.hypot(k1, h1), np.arctan2(h1, k1)
    Mn = (L - w + np.pi) % (2 * np.pi) - np.pi
    Ec = brentq(lambda x: x - ecc * np.sin(x) - Mn, -np.pi - 1, np.pi + 1, xtol=1e-15)
    nn = 2 * np.pi / P
    a = (mu / nn ** 2) ** (1 / 3)
    r = 1 - ecc * np.cos(Ec)
    s = np.sqrt(1 - ecc ** 2)
    X, V = a * np.array([np.cos(Ec) - ecc, s * np.sin(Ec)]), a * nn / r * np.array([-np.sin(Ec), s * np.cos(Ec)])
    cw, sw, cO, sO, ci, si = np.cos(w), np.sin(w), np.cos(Om), np.sin(Om), np.cos(inc), np.sin(inc)
    B = np.array([[cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci], [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci],
                  [sw * si, cw * si]])  # x = north, y = east, z = away from us
    return B @ X, B @ V


def closest_forward(_, y):  # sky-plane separation of the pair is smallest when this crosses zero upwards
    return (y[3] - y[0]) * (y[12] - y[9]) + (y[4] - y[1]) * (y[13] - y[10])


def closest_backward(_, y):
    return closest_forward(_, y)


closest_forward.direction, closest_backward.direction = 1, -1


def integrate(p):
    """Eclipse times and kinds, then (times, states) on the grid. States: positions and velocities of A, B, C."""
    mA = p["mEB"] / (1 + p["q"])
    m = np.array([mA, p["mEB"] - mA, p["mC"]])
    M12, M = m[0] + m[1], m.sum()
    r0, v0 = elements(G * M12, p["P1"], p["k1"], p["h1"], p["i1"], p["Om2"] + p["dOm"], p["L1"])
    R0, U0 = elements(G * M, p["P2"], p["k2"], p["h2"], p["i2"], p["Om2"], p["L2"])
    x = np.array([-m[1] / M12 * r0 - m[2] / M * R0, m[0] / M12 * r0 - m[2] / M * R0, M12 / M * R0])
    v = np.array([-m[1] / M12 * v0 - m[2] / M * U0, m[0] / M12 * v0 - m[2] / M * U0, M12 / M * U0])

    def rhs(_, y):
        q = y[:9].reshape(3, 3)
        d01, d02, d12 = q[1] - q[0], q[2] - q[0], q[2] - q[1]
        a01, a02, a12 = (G * d / (d @ d) ** 1.5 for d in (d01, d02, d12))
        return np.concatenate([y[9:], m[1] * a01 + m[2] * a02, -m[0] * a01 + m[2] * a12, -m[0] * a02 - m[1] * a12])

    y0 = np.concatenate([x.ravel(), v.ravel()])
    opt = dict(method="DOP853", rtol=1e-11, atol=1e-13)
    grid = np.unique(np.concatenate([UNI, tv, ta]))
    fw = solve_ivp(rhs, (T0, TMAX), y0, events=closest_forward, t_eval=grid[grid >= T0], **opt)
    bw = solve_ivp(rhs, (T0, TMIN), y0, events=closest_backward, t_eval=grid[grid < T0][::-1], **opt)
    Te = np.concatenate([bw.t_events[0][::-1], fw.t_events[0]])
    Ye = np.concatenate([bw.y_events[0][::-1], fw.y_events[0]])
    kind = np.where(Ye[:, 5] - Ye[:, 2] < 0, 0, 1)
    Te = Te + (m[0] * Ye[:, 2] + m[1] * Ye[:, 5]) / M12 / C_AU  # light-travel time across the outer orbit
    return m, Te, kind, np.concatenate([bw.t[::-1], fw.t]), np.concatenate([bw.y[:, ::-1], fw.y], axis=1)


def residuals(Te, kind):
    return t - np.array([Te[kind == kk][np.abs(Te[kind == kk] - tt).argmin()] for tt, kk in zip(t, k)])


m, Te, kind, tg, Yg = integrate(p)
M12, M = m[0] + m[1], m.sum()
res = residuals(Te, kind)
print("\n4. Three-body integration of the published joint-fit parameters (nothing fitted here)")
check("chi2 of 114 eclipse times", float(np.sum((res / e) ** 2)), 100, 120, "%.1f")
check("rms residual (min)", res.std() * 1440, 0.6, 1.0)

# ---------------------------------------------------------------- 5. Gaia velocities, two separate tests
w = 1 / (ev ** 2 + 4.0 ** 2)  # 4 km/s added for Gaia scatter, as in the fit


def rv_chi2(tg, Yg):
    mv = Yg[17][np.searchsorted(tg, tv)] * KMS
    gam = np.sum((vv - mv) * w) / w.sum()
    return float(np.sum((vv - mv - gam) ** 2 * w)), mv


chi_joint, mv = rv_chi2(tg, Yg)
_, TeT, kindT, tgT, YgT = integrate(MODEL["parameters_tess_times_only"])
chi_pred = rv_chi2(tgT, YgT)[0]
print("\n5. Gaia DR4 epoch velocities of the bright star (25 velocities, zero point free)")
check("chi2 of a constant velocity", float(np.sum((vv - np.sum(vv * w) / w.sum()) ** 2 * w)), 290, 312, "%.1f")
check("chi2, JOINT fit (these velocities were part of the fit)", chi_joint, 32, 35, "%.1f")
check("chi2, PREDICTION from the orbit fitted to TESS eclipse times only", chi_pred, 35, 40, "%.1f")
check("   that TESS-only orbit: chi2 of 114 eclipse times", float(np.sum((residuals(TeT, kindT) / e) ** 2)), 105, 118, "%.1f")

# ---------------------------------------------------------------- 6. Gaia along-scan astrometry, 65 transits
yr = (ta - 936.875) / 365.25
sn, cs = np.sin(np.radians(AST["scan_angle_deg"])), np.cos(np.radians(AST["scan_angle_deg"]))
five = np.c_[sn, cs, sn * yr, cs * yr, AST["parallax_factor"]]  # position, proper motion, parallax
C = Yg[6:9][:, np.searchsorted(tg, ta)]  # star C about the barycentre, au
path = p["phot_scale"] * (C[1] * sn + C[0] * cs)
s0, chi0 = lsq(five, AST["along_scan_mas"], AST["err_mas"])
s1, chi1 = lsq(five, AST["along_scan_mas"] - path, AST["err_mas"])
print("\n6. Gaia DR4 epoch astrometry (Gaia errors as published; position, proper motion and parallax refitted each time)")
check("number of transits", len(ta), 65, 65, "%d")
check("chi2 of a single star", chi0, 1205, 1226, "%.1f")
check("chi2 with the three-body orbit added (joint fit)", chi1, 57, 62, "%.1f")
check("parallax (mas)", s1[4], 8.6, 8.9, "%.2f")

# ---------------------------------------------------------------- 7. outer period, precession, and Gaia's fixed ellipse
rel = Yg[6:9] - (m[0] * Yg[0:3] + m[1] * Yg[3:6]) / M12
vel = Yg[15:18] - (m[0] * Yg[9:12] + m[1] * Yg[12:15]) / M12
g_ = np.isin(tg, UNI)
tu, rel, vel = tg[g_], rel[:, g_].T, vel[:, g_].T
nrm = np.cross(rel, vel)
nrm /= np.linalg.norm(nrm, axis=1)[:, None]
node = np.cross([0, 0, 1.0], nrm)
node /= np.linalg.norm(node, axis=1)[:, None]
lon = np.unwrap(np.arctan2((rel * np.cross(nrm, node)).sum(1), (rel * node).sum(1)))  # longitude in the orbital plane, from the node
r = np.linalg.norm(rel, axis=1)
tp = []
for j in np.where((r[1:-1] < r[:-2]) & (r[1:-1] <= r[2:]))[0] + 1:
    q = np.polyfit(tu[j - 1:j + 2] - tu[j], r[j - 1:j + 2], 2)
    tp.append(tu[j] - q[1] / 2 / q[0])
tp = np.array(tp)
sid = 2 * np.pi / np.polyfit(tu, lon, 1)[0]
anom = np.polyfit(np.arange(len(tp)), tp, 1)[0]
om = np.unwrap(np.interp(tp, tu, lon) % (2 * np.pi))
REF, gaiaP, gaiaT = 936.875, 23.344925, 936.875 + 6.448
near, late = tp[np.abs(tp - gaiaT).argmin()], tp[np.abs(tp - 2464.5).argmin()]
print("\n7. Outer orbit")
check("sidereal outer period from orbital-plane longitude (d)", sid, 23.343, 23.351, "%.4f")
check("periastron-to-periastron period (d)", anom, 23.380, 23.392, "%.4f")
check("apsidal precession (deg per year)", np.degrees(np.polyfit(tp, om, 1)[0]) * 365.25, 8.5, 10.2, "%.2f")
check("2021 periastron minus Gaia's fixed ephemeris (d)", (late - gaiaT + gaiaP / 2) % gaiaP - gaiaP / 2, 3.4, 4.0, "%.2f")
check("same comparison at Gaia's own epoch (d, Gaia error 0.75)", near - gaiaT, 0.7, 1.5, "%.2f")


def kepler(tt, P, Tp, ecc):
    Mn = 2 * np.pi * (tt - REF - Tp) / P
    Ec = Mn + ecc * np.sin(Mn)
    for _ in range(30):
        Ec = Ec - (Ec - ecc * np.sin(Ec) - Mn) / (1 - ecc * np.cos(Ec))
    return np.cos(Ec) - ecc, np.sqrt(1 - ecc ** 2) * np.sin(Ec)


def rv_fixed(q):
    ecc = min(np.hypot(q[2], q[3]), 0.9)
    X, Y = kepler(tv, q[0], q[1], ecc)
    nu, om_ = np.arctan2(Y, X), np.arctan2(q[3], q[2])
    return q[5] + q[4] * (np.cos(nu + om_) + ecc * np.cos(om_))


def sky_fixed(q):  # any fixed ellipse on the sky is linear in four Thiele-Innes constants
    X, Y = kepler(ta, q[0], q[1], np.clip(q[2], 0, 0.9))
    return np.c_[five, X * sn, Y * sn, X * cs, Y * cs]


def best(fun, starts, scale):
    return min((least_squares(fun, s, x_scale=scale, max_nfev=80) for s in starts), key=lambda o: o.cost).x


q = best(lambda q: (mv - rv_fixed(q)) * np.sqrt(w), [[23.34, T, -0.2, 0.3, 33, 0] for T in (4.5, 6.5, 8.5)], [.01, 1, .2, .2, 5, 5])
ours = [q[0], q[1], np.hypot(q[2], q[3]), np.degrees(np.arctan2(q[3], q[2])) % 360, q[4]]
gaia, gerr = [23.344925, 6.448, 0.4307, 129.08, 33.84], [0.01257, 0.746, 0.1216, 12.06, 3.88]
z = best(lambda z: (path - sky_fixed(z) @ lsq(sky_fixed(z), path, AST["err_mas"])[0]) / AST["err_mas"], [[23.345, T, .35] for T in (5, 7, 9)], [.01, 1, .1])
b_, g_, a_, f_ = lsq(sky_fixed(z), path, AST["err_mas"])[0][5:]
uu, ww = (a_ ** 2 + b_ ** 2 + f_ ** 2 + g_ ** 2) / 2, a_ * g_ - b_ * f_
ours2 = [*z, np.degrees(np.arccos(ww / (uu + np.sqrt(uu ** 2 - ww ** 2)))),
         np.degrees(np.arctan2(b_ - f_, a_ + g_) + np.arctan2(-b_ - f_, a_ - g_)) / 2 % 180]
gaia2, gerr2 = [23.339196, 7.588, 0.358, 94.42, 152.2], [0.01397, 0.738, 0.105, 2.11, 10.2]
print("   A fixed ellipse fitted to our precessing model at Gaia's own epochs, as Gaia does, against Gaia DR4:")
for title, names, o1, g1, e1, lim in (("velocity orbit (SB1)", ("P", "Tp", "e", "omega", "K"), ours, gaia, gerr, 0.9),
                                      ("astrometric orbit", ("P", "Tp", "e", "i", "omega"), ours2, gaia2, gerr2, 1.0)):
    pull = [(b - a) / c for a, b, c in zip(o1, g1, e1)]
    print(f"   {title}: " + ", ".join(f"{n} {a:.4g} vs {b:.4g} ({c:+.2f} sigma)" for n, a, b, c in zip(names, o1, g1, pull)))
    check(f"largest difference, {title} (sigma)", max(map(abs, pull)), 0, lim, "%.2f")

# ---------------------------------------------------------------- 8. which star is eclipsed?
D = table("tic429034844_centroids.csv")
Am, y, W = [], [], np.zeros((6, 6))
for q in range(3):
    g = D["colour_slope"][q] * D["theta_deg"][q]
    Am += [[1, 0, g * D["out_E"][q]], [0, 1, g * D["out_N"][q]]]
    y += [D["dE"][q], D["dN"][q]]
    W[2 * q:2 * q + 2, 2 * q:2 * q + 2] = np.linalg.inv([[D["sE"][q] ** 2 + .25 ** 2, D["cEN"][q]], [D["cEN"][q], D["sN"][q] ** 2 + .25 ** 2]])
Am, y = np.array(Am), np.array(y)
Cv = np.linalg.inv(Am.T @ W @ Am)
s = Cv @ Am.T @ W @ y
S = np.linalg.inv(Cv[:2, :2])
nb = np.array([D["companion_E"].mean(), D["companion_N"].mean()])
print("\n8. Position of the light lost in eclipse, after the colour term measured on field stars")
print("   raw offsets (arcsec):", ", ".join(f"S{int(a)} {np.hypot(b1, c1):.2f}" for a, b1, c1 in zip(D["sector"], D["dE"], D["dN"])))
check("offset from TIC 429034844 (arcsec)", float(np.hypot(*s[:2])), 0, 0.6, "%.2f")
check("offset from TIC 429034844 (sigma)", float(np.sqrt(s[:2] @ S @ s[:2])), 0, 2.5, "%.1f")
check("offset from the 2.2 arcsec companion (sigma)", float(np.sqrt((s[:2] - nb) @ S @ (s[:2] - nb))), 6, 11, "%.1f")

H = table("tic429034844_gaia_dr4_g.csv")
near_ = np.clip(np.searchsorted(Te, H["btjd_tdb"]), 1, len(Te) - 1)
near_ -= np.abs(Te[near_ - 1] - H["btjd_tdb"]) < np.abs(Te[near_] - H["btjd_tdb"])
check("largest error of the tabulated hours from eclipse, all Gaia epochs back to BTJD -110 (h)", float(np.abs((H["btjd_tdb"] - Te[near_]) * 24 - H["hours_from_eclipse"]).max()), 0, 0.01, "%.4f")
for star, name in ((1, "TIC 429034844"), (2, "companion")):
    q = H["star"] == star
    tt, dt, fl = H["btjd_tdb"][q], H["hours_from_eclipse"][q], H["flux"][q]
    out, dip = np.abs(dt) > 0.7, np.abs(dt) < 0.35
    f1 = (fl / np.median(fl[out]) - 1) * 100
    print(f"   Gaia G flux of {name} during two eclipses: " + ", ".join(f"{a:+.2f}%" for a in f1[dip]) + f"  (faintest of {out.sum()} baseline points {f1[out].min():+.2f}%)")
    check(f"baseline points of {name}, more than 0.7 h from eclipse", int(out.sum()), 68, 68, "%d")
    check(f"mean in-eclipse change of {name} (%)", float(f1[dip].mean()), *((-1.8, -0.9) if star == 1 else (-0.5, 1.5)), "%.2f")
    if star == 1:
        rows = []  # one sinusoid of unknown period (1.4 to 10 d) for the star's own variation; keep all that fit nearly as well as the best
        for fr in np.linspace(0.1, 0.714, 16000):
            B = np.c_[np.ones(len(tt)), np.sin(2 * np.pi * fr * tt), np.cos(2 * np.pi * fr * tt)]
            d = f1 - B @ np.linalg.lstsq(B[out], f1[out], rcond=None)[0]
            rows.append((np.sum(d[out] ** 2), *(-d[dip] / d[out].std())))
        rows = np.array(rows)
        ok = out.sum() * np.log(rows[:, 0] / rows[:, 0].min()) < 10
        check("weakest significance of dip 1 for any acceptable period (sigma)", rows[ok, 1].min(), 2.9, 3.6, "%.1f")
        check("weakest significance of dip 2 for any acceptable period (sigma)", rows[ok, 2].min(), 2.2, 2.9, "%.1f")

# ---------------------------------------------------------------- 9. stability and light-travel time
a1, a2 = (G * M12 * (p["P1"] / 2 / np.pi) ** 2) ** (1 / 3), (G * M * (p["P2"] / 2 / np.pi) ** 2) ** (1 / 3)
e2 = np.hypot(p["k2"], p["h2"])
crit = 2.8 * ((1 + m[2] / M12) * (1 + e2) / np.sqrt(1 - e2)) ** 0.4  # Mardling & Aarseth 2001: outer PERICENTRE / inner semi-major axis
print("\n9. Stability and size")
check("outer pericentre / inner semi-major axis", a2 * (1 - e2) / a1, 7, 8, "%.2f")
check("   Mardling-Aarseth limit on that ratio", crit, 5, 5.3, "%.2f")
check("outer / inner semi-major axis", a2 / a1, 11.4, 12.4, "%.2f")
check("   the same limit as a semi-major-axis ratio, divided by (1 - e)", crit / (1 - e2), 8, 8.35, "%.2f")
check("observed ratio over the limit (stable above 1)", a2 * (1 - e2) / a1 / crit, 1.3, 1.6, "%.2f")
check("largest light-travel shift this orbit allows (min); timing swings by +/-10", a2 * m[2] / M * (1 + e2) / C_AU * 1440, 0.8, 1.4, "%.2f")

print("\nALL CHECKS PASSED" if not bad else f"\n{bad} CHECK(S) FAILED")
sys.exit(bool(bad))
