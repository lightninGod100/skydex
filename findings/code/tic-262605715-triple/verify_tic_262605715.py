#!/usr/bin/env python3
"""Check the TIC 262605715 triple-star finding from the small tables next to this file (numpy + scipy, about 10 minutes).

It repeats every step with code that is separate from the discovery fit: its own three-body equations and a different
integrator (DOP853). It starts from measured eclipse times, folded eclipse shapes and image offsets, not from TESS images.
Every line prints the value and PASS or FAIL; the exit code is 0 only if all pass. If the package `rebound` is installed,
a 5,000-year stability run is added."""
import csv, json, pathlib, sys
import numpy as np
from scipy.integrate import DOP853
from scipy.optimize import brentq, least_squares

HERE = pathlib.Path(__file__).resolve().parent
G, C_AU, KMS, RSUN = 2.9591220828559115e-4, 173.1446326846693, 1731.456836805556, .00465047  # AU, Msun, day
C_KM = 299792.458
P0, T00, TREF = 2.32249, 1520.1765, 1510.0
STAR = np.radians([132.4503086, 0.2074035])
bad = 0


def table(name):
    with open(HERE / f"tic262605715_{name}.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def check(label, value, lo, hi, fmt="%.4g"):
    global bad
    ok = bool(lo <= value <= hi)
    bad += not ok
    print(("PASS " if ok else "FAIL ") + label + ": " + fmt % value + "   (expected " + fmt % lo + " to " + fmt % hi + ")", flush=True)


def same(label, value, published, tol, fmt="%.4g"):
    global bad
    ok = bool(abs(value - published) <= tol)
    bad += not ok
    print(("PASS " if ok else "FAIL ") + label + ": " + fmt % value + "   (published " + fmt % published + ")", flush=True)


def lsq(A, y, e):
    c = np.linalg.lstsq(A / e[:, None], y / e, rcond=None)[0]
    return c, float(np.sum(((y - A @ c) / e) ** 2))


MODEL = json.loads((HERE / "tic262605715_model.json").read_text(encoding="utf-8"))
E = table("eclipse_times")

# ---------------------------------------------------------------- 0. clocks
print("0. Clocks: barycentric for the star's own position, seen from TESS itself (spacecraft positions from JPL Horizons)")
CK = table("clock")
u = np.array([np.cos(STAR[1]) * np.cos(STAR[0]), np.cos(STAR[1]) * np.sin(STAR[0]), np.sin(STAR[1])])
raw = CK["tesscut_time"] - CK["tesscut_timecorr_d"]
earth = np.stack([CK[f"earth_{q}_km"] for q in "xyz"], 1)
tess = np.stack([CK[f"tess_{q}_km"] for q in "xyz"], 1)
mine = raw + (earth + tess) @ u / C_KM / 86400
shift = (mine - CK["tesscut_time"]) * 86400
for s in np.unique(CK["sector"]):
    q = CK["sector"] == s
    print(f"   S{int(s)}: TESScut/TARS stamps need {shift[q].min():+.2f} to {shift[q].max():+.2f} s")
check("recomputed stamps minus the stamps used, largest (ms)", np.abs(mine - CK["used_btjd_tdb"]).max() * 86400e3, 0, 5, "%.2f")
check("smallest TESScut/TARS shift (s)", shift.min(), -24.8, -24.6, "%.2f")
check("largest TESScut/TARS shift (s)", shift.max(), 33.1, 33.3, "%.2f")
q = np.isfinite(CK["tess_spoc_time"])
check("our stamps against TESS-SPOC, Sectors 8 and 34, largest difference (ms)", np.abs(mine - CK["tess_spoc_time"])[q].max() * 86400e3, 0, 6, "%.1f")
q = np.isfinite(CK["qlp_time"])
check("QLP stamps late by, median (s)", np.median((CK["qlp_time"] - mine)[q]) * 86400, 1.90, 1.96, "%.2f")
check("light time from the Earth's centre to TESS towards the star, at the eclipses: smallest (s)", E["tess_light_s"].min(), -.75, -.5, "%.2f")
check("   largest (s)", E["tess_light_s"].max(), .9, 1.2, "%.2f")
check("TESS distance from the Earth's centre, largest (light-seconds)", np.linalg.norm(tess, axis=1).max() / C_KM, 1.2, 1.33, "%.2f")

# ---------------------------------------------------------------- 1. constant period
names = {1: "CUT1.2", 2: "CUT1.6", 3: "CUT2.0", 4: "QLP", 5: "TARS", 6: "SPOC"}
S = {}
print("\n1. Eclipse times against a constant period (all six reductions; CUT1.2 is the primary one)")
for src, nm in names.items():
    u_ = (E["source"] == src) & (E["used"] == 1)
    t, e, k, n = (E[c][u_] for c in ("btjd_tdb", "err_d", "kind", "epoch"))
    A = np.c_[np.ones(len(t)), n / 300, k]
    c, chi = lsq(A, t - P0 * n, e)
    S[nm] = dict(t=t, e=e, k=k, n=n, A=A, sec=E["sector"][u_], d=E["depth_raw"][u_], ed=E["err_depth_raw"][u_], chi=chi)
    same(f"{nm}: chi2 of a constant period, {len(t)} times", chi, MODEL["timing_only"][nm + "|LT"]["chi2_constant"], .5, "%.1f")
D = S["CUT1.2"]
check("number of eclipse times used, primary set", len(D["t"]), 75, 75, "%d")
c, _ = lsq(np.c_[np.ones(len(D["t"])), D["n"], D["k"]], D["t"], D["e"])
print(f"   mean period {c[1]:.6f} d, first primary BTJD {c[0]:.4f}, secondary at phase {c[2] / c[1]:.4f}")
check("mean period (d)", c[1], 2.322480, 2.322495, "%.6f")
check("mean period / published 'planet' period (Eschen & Kunimoto: 1.161258 d)", c[1] / 1.161258, 1.99995, 2.00005, "%.6f")

print("\n1b. Leverage of Sector 99: constant period against a sinusoid at 80.96 d (free in every fit: epoch, period, offset of the secondaries)")
print("   'free offsets' = one free offset per sector instead of one epoch, so only the drift inside each sector counts")
S99 = MODEL["sector99_sensitivity"]


def nuisance(q, off):  # epoch or sector offsets, period, offset of the secondary eclipses
    sec = D["sec"][q]
    O = np.stack([1. * (sec == s) for s in np.unique(sec)], 1) if off else np.ones((q.sum(), 1))
    return np.c_[D["n"][q] / 300, D["k"][q], O]


GAIN = {}
for w in S99["rows"]:
    q = np.ones(len(D["t"]), bool) if w["times"] == "all sectors" else D["sec"] != 99
    off = w["free_sector_offsets"]
    A, y, f = nuisance(q, off), (D["t"] - P0 * D["n"] - T00)[q], 2 * np.pi * D["t"][q] / S99["sinusoid_period_d"]
    x0, x1 = lsq(A, y, D["e"][q])[1], lsq(np.c_[A, np.cos(f), np.sin(f)], y, D["e"][q])[1]
    lab = w["times"] + (", free offsets" if off else "") + f", {int(q.sum())} times"
    same(f"{lab}: chi2 of a constant period", x0, w["chi2_constant"], .1, "%.1f")
    same("   chi2 with the sinusoid", x1, w["chi2_sinusoid"], .1, "%.1f")
    same("   gain", x0 - x1, w["gain"], .1, "%.1f")
    GAIN[w["times"] == "all sectors", off] = x0 - x1
check("share of the gain that needs Sector 99", 1 - GAIN[False, False] / GAIN[True, False], .55, .65, "%.2f")
check("the same with free sector offsets (Sector 99 has HIGH leverage)", 1 - GAIN[False, True] / GAIN[True, True], .93, .98, "%.2f")


# ---------------------------------------------------------------- 2. period aliases from the times alone
def anomaly(tt, P, Tp, ecc):
    Mn = (2 * np.pi * (tt - Tp) / P + np.pi) % (2 * np.pi) - np.pi
    Ec = Mn + ecc * np.sin(Mn)
    for _ in range(60):
        Ec = Ec - (Ec - ecc * np.sin(Ec) - Mn) / (1 - ecc * np.cos(Ec))
    return Mn, Ec


def basis(tt, P, Tp, ecc, dyn):
    Mn, Ec = anomaly(tt, P, Tp, ecc)
    out = [np.cos(Ec) - ecc, np.sqrt(1 - ecc ** 2) * np.sin(Ec)]
    if dyn:
        nu = 2 * np.arctan2(np.sqrt(1 + ecc) * np.sin(Ec / 2), np.sqrt(1 - ecc) * np.cos(Ec / 2))
        out.append(nu - Mn + ecc * np.sin(nu))
    return np.stack(out, 1)


BASE, EMAX = 2470., .9


def residual(q, d, dyn):
    X = np.c_[d["A"], basis(d["t"], *q, dyn)] / d["e"][:, None]
    y = (d["t"] - P0 * d["n"]) / d["e"]
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def refine(d, dyn, P, seeds):
    df = .8 / BASE
    fits = [least_squares(residual, (P, T, ec), x_scale=[P * .001, P * .02, .1], xtol=1e-10, ftol=1e-10, args=(d, dyn),
                          bounds=([1 / (1 / P + df), T - .6 * P, 0], [1 / (1 / P - df), T + .6 * P, EMAX])) for T, ec in seeds]
    r = min(fits, key=lambda z: z.cost)
    return r.x, 2 * r.cost


AST, V, H = table("gaia_dr4_astrometry"), table("gaia_dr4_rv"), table("gaia_dr4_g")
ta, ps = AST["btjd_tdb"], np.radians(AST["scan_angle_deg"])
sn, cs, ea = np.sin(ps), np.cos(ps), np.hypot(AST["err_mas"], .05)
yr = (ta - 936.875) / 365.25
SINGLE = np.c_[sn, cs, sn * yr, cs * yr, AST["parallax_factor"]]
uv = V["used"] == 1
tv, vv, ev = V["btjd_tdb"][uv], V["rv_kms"][uv], np.hypot(V["err_kms"][uv], 6)


def gaia_shape(X, Y):  # only the orbit's size and orientation on the sky (4 constants) and the 5 single-star terms are free
    return lsq(np.c_[SINGLE, X * sn, Y * sn, X * cs, Y * cs], AST["along_scan_mas"], ea)[1]


def gaia_rv(P, Tp, ecc):  # free: systemic velocity and two amplitudes
    dB = (basis(tv + 1e-3, P, Tp, ecc, False) - basis(tv - 1e-3, P, Tp, ecc, False)) * 100
    return lsq(np.c_[np.ones(len(tv)), dB], vv, ev)[1]


one_star = lsq(SINGLE, AST["along_scan_mas"], ea)[1]
flat_rv = lsq(np.ones((len(tv), 1)), vv, ev)[1]
print("\n2. Outer period from the TESS times alone (no Gaia value, not even a start value; every alias refined with 0 <= e <= 0.9)")
print("   LT = light-travel (Kepler) orbit, LTD = the same plus the leading dynamical term. Each orbit is then confronted with Gaia data it never saw")
check("Gaia transits: chi2 of a single star", one_star, 3080, 3100, "%.0f")
check("Gaia velocities: chi2 of a constant velocity (29 epochs)", flat_rv, 96, 100, "%.1f")
freq = np.arange(1 / 900, 1 / 30, 1 / BASE / 10)
for dyn, lab in ((False, "LT"), (True, "LTD")):
    scan = np.array([min(float((residual((1 / f, 2500 + x / f, ec), D, dyn) ** 2).sum()) for ec in (0., .2, .4, .6, .8) for x in (np.arange(0, 1, 1 / 12) if ec else (0,))) for f in freq])
    lows = [i for i in range(len(freq)) if scan[i] == scan[max(0, i - 5):i + 6].min()]
    lows = sorted(lows, key=lambda i: scan[i])[:18]
    got = []
    for i in lows:
        P = 1 / freq[i]
        s = sorted((float((residual((P, 2500 + x * P, ec), D, dyn) ** 2).sum()), 2500 + x * P, ec) for ec in (.05, .2, .35, .5, .65, .8) for x in np.arange(0, 1, 1 / 16))[:14]
        got.append(refine(D, dyn, P, [q[1:] for q in s]))
    got.sort(key=lambda z: z[1])
    print(f"   {lab}: blind scan from 30 to 900 d and refinement, primary set")
    for w in MODEL["timing_only"]["CUT1.2|" + lab]["minima"][:11 if dyn else 7]:
        x, chi = min(got, key=lambda z: abs(1 / z[0][0] - 1 / w["P"]))
        ga = gaia_shape(*basis(ta, *x, False).T)
        same(f"{lab} P {x[0]:7.2f} d, e {x[2]:.2f}{' (at the limit)' if x[2] > EMAX - 1e-3 else ''}, worse than the best by {chi - got[0][1]:4.1f}; Gaia astrometry {ga:5.0f}, velocities {gaia_rv(*x):5.1f}; chi2 of the times", chi, w["chi2"], .3, "%.1f")
    near81 = min(got, key=lambda z: abs(z[0][0] - 80.95))
    others = [z for z in got if abs(1 / z[0][0] - 1 / near81[0][0]) > .5 / BASE and z[1] - got[0][1] < 25]
    check(f"{lab}: chi2 of the 72 Gaia transits for the 81 d orbit", gaia_shape(*basis(ta, *near81[0], False).T), 100, 200, "%.0f")
    check(f"{lab}: the same for the best of the other periods within 25 of the minimum", min(gaia_shape(*basis(ta, *z[0], False).T) for z in others), 1200, 2300, "%.0f")
    check(f"{lab}: the 81 d orbit is worse than the best alias by (times alone do NOT fix the period)", near81[1] - got[0][1], *((4, 7) if dyn else (0, 1)), "%.1f")
    if not dyn:
        check("LT: refined period near 81 d", near81[0][0], 80.9, 81.05, "%.2f")
print("   Other reductions, light-travel orbit, re-refined from the published values: the best orbit and the 81 d orbit")
for nm in ("CUT1.6", "CUT2.0", "QLP", "TARS", "SPOC"):
    w = MODEL["timing_only"][nm + "|LT"]["minima"]
    for tag, z in (("best", w[0]), ("near 81 d", min(w, key=lambda z: abs(z["P"] - 81)))):
        if abs(z["P"] - 81) > 1.5 and tag != "best":
            print(f"      {nm}: no minimum near 81 d within 25 of the best")
            continue
        x, chi = refine(S[nm], False, z["P"], [(z["Tp"], min(z["e"], .88))])
        same(f"{nm} {tag}: P {x[0]:.2f} d, chi2", chi, z["chi2"], .3, "%.1f")
        if nm == "TARS" and tag != "best":
            same("   TARS: that period (d)", x[0], z["P"], .02, "%.5f")
            check("   TARS: its rank among the minima", 1 + sum(v["chi2"] < z["chi2"] for v in w), 13, 13, "%d")


# ---------------------------------------------------------------- 3. direct three-body integration
def elements(mu, P, k1, h1, inc, Om, L):
    ecc, w = np.hypot(k1, h1), np.arctan2(h1, k1)
    Mn = (L - w + np.pi) % (2 * np.pi) - np.pi
    Ec = brentq(lambda x: x - ecc * np.sin(x) - Mn, -np.pi - 1, np.pi + 1, xtol=1e-15)
    nn = 2 * np.pi / P
    a = (mu / nn ** 2) ** (1 / 3)
    b = np.sqrt(1 - ecc ** 2)
    r = 1 - ecc * np.cos(Ec)
    X, Y, VX, VY = a * (np.cos(Ec) - ecc), a * b * np.sin(Ec), -a * nn * np.sin(Ec) / r, a * nn * b * np.cos(Ec) / r
    cw, sw, cO, sO, ci, si = np.cos(w), np.sin(w), np.cos(Om), np.sin(Om), np.cos(inc), np.sin(inc)
    p = np.array([cO * cw - sO * sw * ci, sO * cw + cO * sw * ci, sw * si])
    q = np.array([-cO * sw - sO * cw * ci, -sO * sw + cO * cw * ci, cw * si])
    return p * X + q * Y, p * VX + q * VY


def start(p):
    mA = p["mEB"] / (1 + p["q"])
    m = np.array([mA, p["mEB"] - mA, p["mC"]])
    r, vr = elements(G * p["mEB"], p["P1"], p["k1"], p["h1"], p["i1"], p["Om2"] + p["dOm"], p["L1"])
    R, VR = elements(G * m.sum(), p["P2"], p["k2"], p["h2"], p["i2"], p["Om2"], p["L2"])
    f, g = m[2] / m.sum(), m[1] / p["mEB"]
    return m, np.array([-f * R - g * r, -f * R + (1 - g) * r, (1 - f) * R]), np.array([-f * VR - g * vr, -f * VR + (1 - g) * vr, (1 - f) * VR])


def batch(ps, tend, tq=(), pstep=P0):
    """Integrate many parameter sets together from TREF to tend. Returns per set the mid-eclipses (time with light travel, kind,
    sky separation in AU, sky speed in AU/d), and position (AU) and velocity (km/s) of star C at the times tq."""
    st = [start(p) for p in ps]
    N, m = len(ps), np.array([q[0] for q in st]).T
    y0 = np.concatenate([np.array([q[1] for q in st]).reshape(N, 9).T, np.array([q[2] for q in st]).reshape(N, 9).T]).ravel()
    out = [[] for _ in ps]
    sg = np.sign(tend - TREF)
    tq = np.asarray(tq, float)
    tq = tq[np.argsort(sg * tq)]
    iq, QQ = 0, np.empty((N, len(tq), 6))

    def rhs(_, y):
        y = y.reshape(6, 3, N)
        a01, a02, a12 = (G * d / np.sum(d * d, 0) ** 1.5 for d in (y[1] - y[0], y[2] - y[0], y[2] - y[1]))
        return np.concatenate([y[3:], (m[1] * a01 + m[2] * a02)[None], (-m[0] * a01 + m[2] * a12)[None], (-m[0] * a02 - m[1] * a12)[None]]).ravel()

    def g(y):
        y = y.reshape(6, 3, N)
        return (y[1, 0] - y[0, 0]) * (y[4, 0] - y[3, 0]) + (y[1, 1] - y[0, 1]) * (y[4, 1] - y[3, 1])

    so = DOP853(rhs, TREF, y0, tend, rtol=1e-12, atol=1e-14, max_step=pstep / 8)
    g0 = sg * g(so.y)
    while so.status == "running":
        so.step()
        f = None
        while iq < len(tq) and sg * (tq[iq] - so.t) <= 0:
            f = f or so.dense_output()
            Y = f(tq[iq]).reshape(6, 3, N)
            QQ[:, iq, :3], QQ[:, iq, 3:] = Y[2].T, Y[5].T * KMS
            iq += 1
        g1 = sg * g(so.y)
        q = np.where((g0 < 0) & (g1 >= 0))[0]
        if len(q):
            f = f or so.dense_output()
            a, b, ga, gb = np.full(len(q), so.t_old), np.full(len(q), so.t), g0[q], g1[q]
            for it in range(9):  # false position with halving (Illinois)
                x = (a * gb - b * ga) / (gb - ga)
                Y = f(x).reshape(18, N, len(q))[:, q, np.arange(len(q))]
                gx = sg * ((Y[3] - Y[0]) * (Y[12] - Y[9]) + (Y[4] - Y[1]) * (Y[13] - Y[10]))
                up = gx >= 0
                b, gb, ga = np.where(up, x, b), np.where(up, gx, gb), np.where(up, ga / 2, ga)
                a, ga, gb = np.where(up, a, x), np.where(up, ga, gx), np.where(up, gb, gb / 2)
            lt = (m[0][q] * Y[2] + m[1][q] * Y[5]) / (m[0][q] + m[1][q]) / C_AU
            for j, kk, tt, sp, vs in zip(q, np.where(Y[5] < Y[2], 0, 1), x + lt, np.hypot(Y[3] - Y[0], Y[4] - Y[1]), np.hypot(Y[12] - Y[9], Y[13] - Y[10])):
                out[j].append((tt, kk, sp, vs))
        g0 = g1
    return out, QQ[:, np.argsort(tq)]


def nearest(a, x):
    i = np.clip(np.searchsorted(a, x), 1, len(a) - 1)
    return np.where(np.abs(a[i] - x) < np.abs(a[i - 1] - x), i, i - 1)


# ---- light and radii: main-sequence relations (Mann et al. 2015, 2019; Pecaut & Mamajek)
_mk = np.linspace(4.2, 11, 2000)
_m = 10 ** np.polyval([-2.13e-4, 1.42e-4, 7.87e-3, -8.43e-4, -.208, -.642], _mk - 7.5)
_gm = np.array([.64, .59, .57, .54, .50, .47, .44, .40, .37, .27, .23, .184, .162, .123, .102, .093])
_gM = np.array([7.57, 8.03, 8.16, 8.44, 8.82, 8.98, 9.29, 9.67, 10.05, 10.87, 11.21, 12.04, 12.45, 13.35, 14.26, 14.40])
_gr = np.array([.86, .90, .92, .97, 1., 1.02, 1.06, 1.10, 1.13, 1.19, 1.24, 1.28, 1.33, 1.38, 1.43, 1.48])
PLX = MODEL["parallax_mas"]
KTOT = MODEL["Ks_mag"] + 5 * np.log10(PLX / 100)


def mag(m, M):
    return np.interp(np.clip(m, .093, .64), _gm[::-1], M[::-1])


def lnshare(mm, M):  # ln of the pair's share of the light
    x = [10 ** (-.4 * mag(q, M)) for q in mm]
    return np.log((x[0] + x[1]) / sum(x))


def priors(p, kind="joint"):
    mA = p["mEB"] / (1 + p["q"])
    mm = (mA, p["mEB"] - mA, p["mC"])
    sG, sT = lnshare(mm, _gM), lnshare(mm, _gM - _gr)
    K = -2.5 * np.log10(sum(10 ** (-.4 * np.interp(np.clip(q, .075, .75), _m[::-1], _mk[::-1])) for q in mm))
    r = [(p["q"] - .9) / .15, p["h1"] / .02, p["k1"] / .02, (p["rho"] - .04) / .05]
    r.append((p["lJ"] - .4 * np.log(10) * (mag(mm[0], _gM - _gr) - mag(mm[1], _gM - _gr))) / .20)
    if kind == "joint":
        r += [(p["lG"] - sG) / .35, (p["lT"] - sT - (p["lG"] - sG)) / .10]
    else:
        r.append((p["lT"] - sT) / .35)
    if kind != "broad":
        r.append((K - KTOT) / .10)
    return float(np.sum(np.square(r)))


def blocked(d, Rs, Rp, u1=.22, u2=.32, n=60):
    """Share of the light of a limb-darkened disk Rs hidden by a dark disk Rp at distances d."""
    r = (np.arange(n) + .5) / n
    mu = np.sqrt(1 - r * r)
    I = (1 - u1 * (1 - mu) - u2 * (1 - mu) ** 2) * r
    R, d = r * Rs, np.atleast_1d(np.asarray(d, float))[..., None]
    c = np.arccos(np.clip((R * R + d * d - Rp * Rp) / (2 * R * np.maximum(d, 1e-12)), -1, 1)) / np.pi
    return (I * c).sum(-1) / I.sum()


SH = table("eclipse_shapes")  # stacked on the joint solution
SHT = table("eclipse_shapes_tess_only")  # stacked on a TESS-only solution, for the fits with no Gaia epoch data in the likelihood
SECS = [int(q) for q in np.unique(SH["sector"])]


def lights(p):
    mA = p["mEB"] / (1 + p["q"])
    RA, RB = ((.0282 + .935 * q) * (1 + p["rho"]) for q in (mA, p["mEB"] - mA))
    r, s = np.exp(p["lJ"]), np.exp(p["lT"])
    return RA, RB, s / (1 + r), s * r / (1 + r)


def profile(q, sep, spd, L, SH=SH):  # model flux at the folded points q, exposure averaged
    RA, RB, LA, LB = L
    ns = 5 if SH["exposure_d"][q][0] < .01 else 9
    tt = SH["dt_d"][q][:, None] + SH["exposure_d"][q][:, None] * ((np.arange(ns) + .5) / ns - .5)
    d = np.hypot(sep, spd * tt) / RSUN
    return 1 - ((LA * blocked(d, RA, RB)) if SH["kind"][q][0] == 0 else (LB * blocked(d, RB, RA))).mean(1)


def shape_chi2(p, ev_, SH=SH):
    L, tot = lights(p), 0.
    for s in SECS:
        w = D["t"][D["sec"] == s]
        g, y = [], []
        for k in (0, 1):
            q = (SH["sector"] == s) & (SH["kind"] == k)
            z = (ev_[:, 0] > w.min() - 1) & (ev_[:, 0] < w.max() + 1) & (ev_[:, 1] == k)
            g.append((profile(q, ev_[z, 2].mean(), ev_[z, 3].mean(), L, SH) - 1) / SH["err"][q])
            y.append((SH["flux"][q] - 1) / SH["err"][q])
        g, y = np.concatenate(g), np.concatenate(y)
        a = (g @ y + 1 / .05 ** 2) / (g @ g + 1 / .05 ** 2)  # depth scale of this sector, 1 +- 0.05
        tot += float(((y - a * g) ** 2).sum() + ((a - 1) / .05) ** 2)
    return tot


def times_chi2(ev_, d=None):
    d = d or D
    te = np.empty(len(d["t"]))
    for k in (0, 1):
        x = ev_[ev_[:, 1] == k, 0]
        te[d["k"] == k] = x[nearest(x, d["t"][d["k"] == k])]
    c, chi = lsq(np.c_[np.ones(len(te)), d["n"] / 300], d["t"] - te, d["e"])
    return chi, te, c


def sky_factor(p):
    sC = 1 - np.exp(p["lG"])
    return PLX * (sC - (1 - sC) * p["mC"] / p["mEB"])


print("\n3. Three-body model (own equations of motion, DOP853). All vectors are integrated together from BTJD -43 to 4080; a few minutes", flush=True)
LS, TO = MODEL["least_squares"], MODEL["tess_only"]
sets = [LS["co_rotating"]["parameters"], LS["counter_rotating"]["parameters"]] + [q["parameters"] for q in TO]
TG = np.unique(np.r_[ta, tv])
late, QL = batch(sets, 4080., TG[TG > TREF])
early, QE = batch(sets, TG.min() - 1, TG[TG <= TREF])
EV = [np.array(sorted(a + b)) for a, b in zip(early, late)]
QC = np.concatenate([QE, QL], 1)
ia, iv = np.searchsorted(TG, ta), np.searchsorted(TG, tv)
RUN = {}
for j, name in enumerate(("co_rotating", "counter_rotating")):
    w, p = LS[name], sets[j]
    L = w["chi2"]
    print(f"   {name.replace('_', '-')} solution: P {p['P2']:.2f} d, e {np.hypot(p['k2'], p['h2']):.3f}, omega_C {np.degrees(np.arctan2(p['h2'], p['k2'])) % 360:.0f} deg, tilt {w['derived']['tilt']:.2f} deg")
    cT, te, c_ = times_chi2(EV[j])
    check("raw model times against the observed cycles, largest drift (d; half a cycle is 1.16)", np.abs(c_[0] + c_[1] * D["n"] / 300).max(), 0, .02, "%.4f")
    same("chi2 of 75 eclipse times", cT, L["T"], .15, "%.2f")
    cS = shape_chi2(p, EV[j])
    same("chi2 of the eclipse shapes (314 points, 5 depth scales)", cS, L["S"], .4, "%.2f")
    vz = QC[j, iv, 5]
    gam = np.average(vv - vz, weights=ev ** -2.)
    cV = float((((vv - vz - gam) / ev) ** 2).sum())
    same("chi2 of 29 Gaia velocities (6 km/s added)", cV, L["V"], .1, "%.2f")
    same("   systemic velocity (km/s)", gam, w["gamma_kms"], .05, "%.2f")
    orb = sky_factor(p) * (QC[j, ia, 1] * sn + QC[j, ia, 0] * cs)
    cA = lsq(SINGLE, AST["along_scan_mas"] - orb, ea)[1]
    same("chi2 of 72 Gaia transits (0.05 mas added)", cA, L["A"], .1, "%.2f")
    pr = priors(p)
    same("prior penalty", pr, L["prior"], .02, "%.2f")
    same("penalised objective", cT + cS + cV + cA + pr, w["objective"], .6, "%.1f")
    RUN[name] = dict(ev=EV[j], c=c_, obj=cT + cS + cV + cA + pr)
check("counter-rotating minus co-rotating objective (a mild preference only)", RUN["counter_rotating"]["obj"] - RUN["co_rotating"]["obj"], 7.5, 8.7, "%.1f")

print("   Adopted three-body solutions held fixed, with and without Sector 99 (they were fitted with Sector 99 and Gaia, so this is consistency, not an independent test)")
for w in S99["rows"]:
    q = np.ones(len(D["t"]), bool) if w["times"] == "all sectors" else D["sec"] != 99
    for name in RUN:
        same(f"{w['times']}{', free offsets' if w['free_sector_offsets'] else ''}: chi2 of the {name.replace('_', '-')} model", lsq(nuisance(q, w["free_sector_offsets"]), (D["t"] - times_chi2(RUN[name]["ev"])[1])[q], D["e"][q])[1], w["chi2_" + name], .15, "%.1f")

# ---------------------------------------------------------------- 4. prediction of Gaia from TESS
print("\n4. Three-body fits to TESS data only, and what they predict for Gaia")
print("   'broad': eclipse times and shapes, main-sequence relations, mass ratio 0.9 +- 0.15. No Gaia epoch data in this final likelihood.")
print("   NOT independent of Gaia: the start values (polish_tess.py) and the stacking of the eclipse shapes (fold_tess.py) come from")
print("            tessonly_jointfold.json, whose TESS-only fits used shapes stacked on a joint TESS + Gaia solution.")
print("            The outer sky node was held at Gaia's 139.67 deg; the next two checks show that TESS cannot sense it.")
print("   'scale': the same plus the 2MASS Ks mass scale, which needs Gaia's parallax (8.952 mas).")
print("   Predicted velocities: only the systemic velocity is free. Predicted astrometry (a): position, motion, parallax and the sky node are free,")
print("   and Gaia's parallax sets the size in mas; (b) shape only: position, motion, parallax and four orientation/size constants are free.")
Pm = np.eye(len(ta)) - (SINGLE / ea[:, None]) @ np.linalg.pinv(SINGLE / ea[:, None])
rows, worst = [], 0.
for j, w in enumerate(TO, 2):
    p = sets[j]
    cT, _, c_ = times_chi2(EV[j])
    obj = cT + shape_chi2(p, EV[j], SHT) + priors(p, w["prior_set"])
    worst = max(worst, np.abs(c_[0] + c_[1] * D["n"] / 300).max())
    vz = QC[j, iv, 5]
    cV = float((((vv - vz - np.average(vv - vz, weights=ev ** -2.)) / ev) ** 2).sum())
    mA = p["mEB"] / (1 + p["q"])
    s_ = np.exp(lnshare((mA, p["mEB"] - mA, p["mC"]), _gM))
    fs = PLX * ((1 - s_) - s_ * p["mC"] / p["mEB"])
    q = QC[j, ia]
    cA = min(float(((Pm @ ((AST["along_scan_mas"] - fs * ((q[:, 0] * np.sin(x) + q[:, 1] * np.cos(x)) * sn + (q[:, 0] * np.cos(x) - q[:, 1] * np.sin(x)) * cs)) / ea)) ** 2).sum()) for x in np.radians(np.arange(360.)))
    c4 = gaia_shape(q[:, 0], q[:, 1])
    ecc, om = np.hypot(p["k2"], p["h2"]), np.degrees(np.arctan2(p["h2"], p["k2"])) % 360
    same(f"{w['prior_set']}: P {p['P2']:6.2f} d, e {ecc:.2f}, omega_C {om:3.0f} deg: Gaia velocities {cV:.1f}, astrometry (a) {cA:.0f}, (b) {c4:.0f}; objective", obj, w["objective"], .7, "%.1f")
    rows.append((w["prior_set"], p["P2"], om, obj, cV, cA, c4, ecc))
check("largest drift of any TESS-only solution against the observed cycles (d; half a cycle is 1.16)", worst, 0, .05, "%.4f")
check("node of the TESS-only solutions, largest distance from Gaia's 139.67 deg", max(abs(np.degrees(w["parameters"]["Om2"]) % 360 - MODEL["tess_only_provenance"]["node_deg"]) for w in TO), 0, .01, "%.4f")
jb = min((j for j, w in enumerate(TO, 2) if w["prior_set"] == "broad"), key=lambda j: TO[j - 2]["objective"])
asis, turned = (np.array(sorted(x)) for x in batch([sets[jb], dict(sets[jb], Om2=sets[jb]["Om2"] + np.pi / 2)], 4080.)[0])  # same run, so both share every time step
check("eclipse times when that node is turned by 90 deg, largest change (ms)", np.abs(turned[:, 0] - asis[:, 0]).max() * 86400e3 if len(turned) == len(asis) else np.inf, 0, 1, "%.4f")
for md in ("broad", "scale"):
    r = [q for q in rows if q[0] == md]
    b = min(q[3] for q in r)
    near = [q for q in r if 80 < q[1] < 82]
    far = [q for q in r if not 80 < q[1] < 82]
    print(f"   {md} priors:")
    check("best 81 d solution minus the best of all TESS-only solutions (TESS alone does NOT fix the period)", min(q[3] for q in near) - b, 0, 2, "%.1f")
    check("that 81 d solution: chi2 of 72 Gaia transits, (b) shape only", min(near, key=lambda q: q[3])[6], 60, 68, "%.1f")
    check("   the same for the best of the other periods", min(q[6] for q in far), 2200, 2400, "%.0f")
    g_ = min(near, key=lambda q: q[4])
    check("81 d branch with star C's periastron near 313 deg: TESS-only objective above the best", g_[3] - b, 0, 4, "%.1f")
    check("   its predicted Gaia velocities, only the systemic velocity free (constant velocity: 97.9)", g_[4], 38.5, 41, "%.1f")
    check("   its predicted Gaia astrometry, (a) node free (single star: 3090)", g_[5], 108, 120, "%.0f")
    check("   best velocity chi2 among the other periods", min(q[4] for q in far), 70, 95, "%.1f")
j0 = min((j for j, w in enumerate(TO) if w["prior_set"] == "broad" and 80 < w["parameters"]["P2"] < 82), key=lambda j: rows[j][3])
rng = np.random.default_rng(0)
nul = np.array([gaia_shape(*basis(ta, 10 ** rng.uniform(np.log10(30), np.log10(900)), 3000 * rng.random(), rows[j0][7], False).T) for _ in range(6000)])
nph = np.array([gaia_shape(*basis(ta, rows[j0][1], 81 * rng.random(), rows[j0][7], False).T) for _ in range(3000)])
check("share of 6,000 random periods and phases whose shape fits Gaia as well", np.mean(nul <= rows[j0][6]), 0, .0005, "%.4f")
check("share of 3,000 random phases at the right period that do as well (so the phase is only weakly tested)", np.mean(nph <= rows[j0][6]), .05, .09, "%.4f")

# ---------------------------------------------------------------- 5. the planet reading
print("\n5. The published planet reading (one dark body crossing one star every 1.161258 d)")
for nm, d in S.items():
    w = MODEL["alternation"][nm]
    te = times_chi2(RUN["co_rotating"]["ev"], d)[1]
    n2 = 2 * d["n"] + d["k"]
    X = np.c_[np.ones(len(n2)), n2, d["k"]]
    curve = te - X @ np.linalg.lstsq(X, te, rcond=None)[0]
    x1 = lsq(X[:, :2], d["t"] - curve, d["e"])[1]
    c2, x2 = lsq(X, d["t"] - curve, d["e"])
    er = np.sqrt(np.linalg.inv((X / d["e"][:, None]).T @ (X / d["e"][:, None]))[2, 2])
    same(f"{nm}: every second event off by (min; error {er * 1440:.2f})", c2[2] * 1440, w["half_phase_offset_min"], .1, "%.2f")
    same("   chi2 with equal spacing minus chi2 with alternate spacing", x1 - x2, w["chi2_equal_spacing"] - w["chi2_two_ephemerides"], 1.5, "%.0f")
    m = []
    for k in (0, 1):
        q = d["k"] == k
        wt = d["ed"][q] ** -2.
        mu = np.average(d["d"][q], weights=wt)
        m.append((mu, wt.sum() ** -.5 * max(1, np.sum((d["d"][q] - mu) ** 2 * wt) / (q.sum() - 1)) ** .5))
    same(f"   depth {100 * m[0][0]:.2f}% against {100 * m[1][0]:.2f}%: difference in sigma", (m[0][0] - m[1][0]) / np.hypot(m[0][1], m[1][1]), w["depth_diff_sigma"], .1, "%.1f")
q = D["sec"] != 99
te = times_chi2(RUN["co_rotating"]["ev"])[1]
n2 = 2 * D["n"] + D["k"]
X = np.c_[np.ones(len(n2)), n2, D["k"]]
y = (D["t"] - te + X @ np.linalg.lstsq(X, te, rcond=None)[0])[q]
c2, x2 = lsq(X[q], y, D["e"][q])
w = S99["alternation_without_s99"]
same("CUT1.2 without Sector 99: every second event off by (min)", c2[2] * 1440, w["half_phase_offset_min"], .1, "%.2f")
same("   chi2 with equal spacing minus chi2 with alternate spacing", lsq(X[q][:, :2], y, D["e"][q])[1] - x2, w["delta_chi2"], 1.5, "%.0f")
pl = MODEL["planet_model"]
ps = [dict(P1=w["P1"], L1=w["L1"], k1=w["k1"], h1=w["h1"], i1=w["i1"], dOm=0., P2=w["P2"], L2=w["L2"], k2=w["k2"], h2=w["h2"], i2=w["i2"], Om2=w["Om2"], mEB=w["mh"] + 1e-6, q=1e-6 / w["mh"], mC=w["mc"]) for w in (pl["equal_spacing"], pl["alternate_offset_free"])]
evp = batch(ps, 4080., pstep=P0 / 2)[0]
for name, x, ex in zip(("equal_spacing", "alternate_offset_free"), evp, (False, True)):
    x = np.array(x)
    x = np.sort(x[x[:, 1] == 0, 0])
    te = x[nearest(x, D["t"])]
    n2 = 2 * D["n"] + D["k"]
    X = np.c_[np.ones(len(n2)), n2 / 600, D["k"]] if ex else np.c_[np.ones(len(n2)), n2 / 600]
    w = pl[name]
    same(f"three-body fit with a massless planet of star C, {name.replace('_', ' ')}: chi2 of the 75 times", lsq(X, D["t"] - te, D["e"])[1], w["chi2_T"], .5, "%.1f")
    check("   mass its unseen companion would need (Msun)", w["mc"], .8, .9, "%.2f")

# ---------------------------------------------------------------- 6. eclipse geometry by sector
print("\n6. Is the pair's inclination changing? One free inclination per sector, radii and light shares of the co-rotating solution")
w, p = MODEL["inclination_by_sector"], sets[0]
a1 = (G * p["mEB"] * (p["P1"] / 2 / np.pi) ** 2) ** (1 / 3)
got = []
for s, wi, we in zip(SECS, w["i"], w["e_i"]):
    z = D["t"][D["sec"] == s]
    x = RUN["co_rotating"]["ev"]
    x = x[(x[:, 0] > z.min() - 1) & (x[:, 0] < z.max() + 1)]

    def res(v):
        r = [(v[1] - 1) / .05]
        for k in (0, 1):
            q = (SH["sector"] == s) & (SH["kind"] == k)
            r += list((SH["flux"][q] - 1 + v[1] * (1 - profile(q, a1 * v[0], x[x[:, 1] == k, 3].mean(), lights(p)))) / SH["err"][q])
        return np.array(r)

    r = least_squares(res, [.067, 1.], x_scale=[.003, .03], diff_step=1e-3)
    got.append(np.degrees(np.arccos(r.x[0])))
    same(f"Sector {s}: inclination (deg; error {we:.3f})", got[-1], wi, .02, "%.3f")
check("spread over 2019 to 2025 (deg)", max(got) - min(got), .1, .3, "%.2f")
yy = (np.array(w["btjd"]) - 3000) / 365.25
slope = lsq(np.c_[np.ones(5), yy], np.array(got), np.array(w["e_i"]))[0][1]
same(f"slope (deg per year; error {w['e_slope']:.3f})", slope, w["slope_deg_yr"], .002, "%.3f")

# ---------------------------------------------------------------- 7. which star is eclipsed?
C = table("centroids")
Am, y, Wt = [], [], np.zeros((2 * len(C["sector"]),) * 2)
for q in range(len(C["sector"])):
    Am += [[1, 0, C["theta_deg"][q] * C["out_E"][q]], [0, 1, C["theta_deg"][q] * C["out_N"][q]]]
    y += [C["dE"][q], C["dN"][q]]
    Wt[2 * q:2 * q + 2, 2 * q:2 * q + 2] = np.linalg.inv([[C["sE"][q] ** 2 + .3 ** 2, C["cEN"][q]], [C["cEN"][q], C["sN"][q] ** 2 + .3 ** 2]])
Am, y = np.array(Am), np.array(y)
Cv = np.linalg.inv(Am.T @ Wt @ Am)
s = Cv @ Am.T @ Wt @ y
chi = float((y - Am @ s) @ Wt @ (y - Am @ s))
Cv *= max(1, chi / (len(y) - 3))
Si = np.linalg.inv(Cv[:2, :2])
nb = np.array([C["neighbour_E"].mean(), C["neighbour_N"].mean()])
print("\n7. Position of the light lost in eclipse, 5 sectors, one colour term fitted (TESS shifts red light outward)")
print("   raw offsets (arcsec): " + ", ".join(f"S{int(a)} {np.hypot(b1, c1):.1f}" for a, b1, c1 in zip(C["sector"], C["dE"], C["dN"])))
check("largest raw offset (arcsec)", np.hypot(C["dE"], C["dN"]).max(), 3, 3.3, "%.1f")
check("offset from TIC 262605715 after the colour term (arcsec)", float(np.hypot(*s[:2])), .3, .5, "%.2f")
check("offset from TIC 262605715 (sigma)", float(np.sqrt(s[:2] @ Si @ s[:2])), 0, 2, "%.1f")
check("colour term (arcsec per degree off axis)", s[2], .2, .3, "%.2f")
check("offset from the G = 14.4 neighbour 29 arcsec away (sigma)", float(np.sqrt((s[:2] - nb) @ Si @ (s[:2] - nb))), 80, 130, "%.0f")
NBR = table("neighbours")
q = NBR["sep_arcsec"] > 1
check("Gaia DR4 stars within 63 arcsec (G < 20.5)", int(q.sum()), 7, 7, "%d")
check("   nearest one (arcsec)", NBR["sep_arcsec"][q].min(), 18, 19, "%.1f")
check("   stars within 21 arcsec bright enough to make a 1.1% dip", int((q & (NBR["sep_arcsec"] < 21) & (NBR["flux_ratio_pct"] > 1.1)).sum()), 0, 0, "%d")
for a, b in (("primary", 1.13), ("secondary", .97)):
    wt = C[f"err_prf_depth_{a}"] ** -2.
    check(f"depth from image fits of the star alone, no aperture, {a} (%)", 100 * np.average(C[f"prf_depth_{a}"], weights=wt), b - .07, b + .07, "%.2f")

p, x = sets[0], RUN["co_rotating"]["ev"]
cc = RUN["co_rotating"]["c"]
nx = np.round((x[:, 0] - T00 - .4981 * P0 * x[:, 1]) / P0)
Tc = x[:, 0] + cc[0] + cc[1] * nx / 300
o = np.argsort(Tc)
x, Tc = x[o], Tc[o]
j = nearest(Tc, H["btjd_tdb"])
dt = H["btjd_tdb"] - Tc[j]
RA, RB, _, _ = lights(p)
sG, JG = np.exp(p["lG"]), np.exp(1.25 * p["lJ"])
dd = np.hypot(x[j, 2], x[j, 3] * dt) / RSUN
mod = 1 - np.where(x[j, 1] == 0, sG / (1 + JG) * blocked(dd, RA, RB, .35, .35), sG * JG / (1 + JG) * blocked(dd, RB, RA, .35, .35))
far = np.abs(dt) > .04
rel = H["flux"] / np.median(H["flux"][far])
sg = 1.4826 * np.median(np.abs(rel[far] - 1))
ec = mod < .9995
print("   Gaia G photometry of this one source (Gaia separates it from every star above), 2014 to 2020. Not used in any fit:")
for q in np.where(ec)[0]:
    print(f"      BTJD {H['btjd_tdb'][q]:9.3f}  {dt[q] * 24:+.2f} h from a predicted {'secondary' if x[j[q], 1] else 'primary'} eclipse: {100 * (rel[q] - 1):+.2f}%, predicted {100 * (mod[q] - 1):+.2f}%")
check("Gaia measurements inside a predicted eclipse", int(ec.sum()), 4, 4, "%d")
check("   scatter of the measurements outside (%)", 100 * sg, .35, .43, "%.2f")
check("   observed dip / predicted dip", ((1 - mod[ec]) @ (1 - rel[ec])) / ((1 - mod[ec]) @ (1 - mod[ec])), 1.1, 1.3, "%.2f")
check("   its error", sg / np.sqrt(np.sum((1 - mod[ec]) ** 2)), .23, .30, "%.2f")
check("   chi2 without an eclipse", float(np.sum(((rel[ec] - 1) / sg) ** 2)), 21, 26, "%.1f")
check("   chi2 with the predicted eclipse", float(np.sum(((rel[ec] - mod[ec]) / sg) ** 2)), 3, 5, "%.1f")

# ---------------------------------------------------------------- 8. stability
print("\n8. Stability (Mardling & Aarseth 2001), without their bonus for tilted orbits")
for name in ("co_rotating", "counter_rotating"):
    p = LS[name]["parameters"]
    a1 = (G * p["mEB"] * (p["P1"] / 2 / np.pi) ** 2) ** (1 / 3)
    a2 = (G * (p["mEB"] + p["mC"]) * (p["P2"] / 2 / np.pi) ** 2) ** (1 / 3)
    e2 = np.hypot(p["k2"], p["h2"])
    crit = 2.8 * ((1 + p["mC"] / p["mEB"]) * (1 + e2) / np.sqrt(1 - e2)) ** .4
    print(f"   {name.replace('_', '-')} solution")
    check("outer / inner semi-major axis", a2 / a1, 13.3, 13.9, "%.1f")
    check("   limit on that ratio", crit / (1 - e2), 6.7, 7.2, "%.2f")
    check("outer closest approach / inner orbit size", a2 * (1 - e2) / a1, 8.6, 9.3, "%.1f")
    check("   limit on that ratio", crit, 4.4, 4.7, "%.2f")
    try:
        import rebound
    except ImportError:
        print("   SKIPPED 5,000-year integration (package rebound is not installed)")
        continue
    m, x_, v_ = start(p)
    sim = rebound.Simulation()
    sim.G, sim.integrator, sim.dt = G, "whfast", P0 / 25
    for mm, xx, uu in zip(m, x_, v_):
        sim.add(m=mm, x=xx[0], y=xx[1], z=xx[2], vx=uu[0], vy=uu[1], vz=uu[2])
    a, ee, ei = [], [], []
    for tt in np.linspace(0, 5000 * 365.25, 1500):
        sim.integrate(tt, exact_finish_time=0)
        o = sim.orbits()
        a.append(o[1].a)
        ee.append(o[1].e)
        ei.append(o[0].e)
    check("5,000 years: spread of the outer orbit size", np.ptp(a) / np.mean(a), 0, .01, "%.4f")
    check("5,000 years: spread of the outer eccentricity", np.ptp(ee), 0, .02, "%.4f")
    check("5,000 years: largest inner eccentricity", max(ei), 0, .02, "%.4f")

# ---------------------------------------------------------------- 9. posterior
print("\n9. Posterior ranges and convergence, from the saved chain summaries (medians and 68% ranges)")
print("   CAUTION: emul.py randomly permutes a finite pool of correlated surrogate-chain draws before the exact likelihood correction. R-hat near 1 and")
print("   an autocorrelation time of 1 step are therefore expected: they describe the shuffled correction chains, NOT 800 independent autocorrelation")
print("   times of fresh exploration. The diagnostics that count are those of the original chains (as recorded; those chains are not in this package):")
CV = MODEL["mcmc"]["convergence"]
for name, w in CV["surrogate_chains"].items():
    print(f"      surrogate chain, {name.replace('_', '-')}: {w['length_over_tau']} autocorrelation times of {w['tau']} steps, {100 * w['exact_acceptance']:.0f}% of its draws accepted by the exact model")
w = CV["ordinary_emcee_co_rotating"]
print(f"      ordinary emcee, co-rotating only: {w['length_over_tau']:.0f} autocorrelation times (target 50), split R-hat {w['split_rhat_max']:.3f} (target 1.01), medians agree to {w['max_shift_sigma']:.2f} sigma")
DR, MO, AC = table("posterior_draws"), table("chain_moments"), table("chain_autocorrelation")
TH = [q for q in DR if q not in ("solution", "walker", "P1", "L1")]


def tilt(d):
    return np.degrees(np.arccos(np.clip(np.cos(d["i1"]) * np.cos(d["i2"]) + np.sin(d["i1"]) * np.sin(d["i2"]) * np.cos(d["dOm"]), -1, 1)))


def derived(d):
    mA, e2 = d["mEB"] / (1 + d["q"]), np.hypot(d["k2"], d["h2"])
    om = np.degrees(np.arctan2(d["h2"], d["k2"])) % 360
    Mn = (d["L2"] - np.radians(om) + np.pi) % (2 * np.pi) - np.pi
    a1, a2 = (G * d["mEB"] * (P0 / 2 / np.pi) ** 2) ** (1 / 3), (G * (d["mEB"] + d["mC"]) * (d["P2"] / 2 / np.pi) ** 2) ** (1 / 3)
    lim = 2.8 * ((1 + d["mC"] / d["mEB"]) * (1 + e2) / np.sqrt(1 - e2)) ** .4
    return dict(P_out_d=d["P2"], e_out=e2, omega_C_deg=om, Tp_BTJD=TREF - Mn * d["P2"] / 2 / np.pi, i_out_deg=np.degrees(d["i2"]), i_in_deg=np.degrees(d["i1"]), node_C_deg=np.degrees(d["Om2"]) % 360,
                tilt_deg=tilt(d), M_C=d["mC"], M_pair=d["mEB"], M_A=mA, M_B=d["mEB"] - mA, R_A=(.0282 + .935 * mA) * (1 + d["rho"]), R_B=(.0282 + .935 * (d["mEB"] - mA)) * (1 + d["rho"]),
                pair_share_G=np.exp(d["lG"]), pair_share_TESS=np.exp(d["lT"]), light_ratio_BA_TESS=np.exp(d["lJ"]), a_out_AU=a2, a_ratio=a2 / a1, peri_ratio=a2 * (1 - e2) / a1, margin=a2 * (1 - e2) / a1 / lim)


for sol, name in ((1, "co_rotating"), (2, "counter_rotating")):
    print(f"   {name.replace('_', '-')} solution")
    d = {q: v[DR["solution"] == sol] for q, v in DR.items()}
    for q, v in derived(d).items():
        w = MODEL["mcmc"]["published"][name][q]
        lo, md, hi = np.percentile(v, [15.87, 50, 84.13])
        sg = (w["plus"] + w["minus"]) / 2
        check(f"{q}: median ({md:.6g} +{hi - md:.2g} -{md - lo:.2g}) minus published ({w['median']:.6g} +{w['plus']:.2g} -{w['minus']:.2g}), in sigma", (md - w["median"]) / sg, -.2, .2, "%.3f")
        check("   68% width / published width", (hi - lo) / (2 * sg), .85, 1.15, "%.3f")
    u = MO["solution"] == sol
    m, rh = MO["n_steps"][u][0], {}
    for q in [c[:-5] for c in MO if c.endswith("_mean")]:
        w = MO[q + "_var"][u].mean()
        rh[q] = np.sqrt((w * (m - 1) / m + MO[q + "_mean"][u].var(ddof=1)) / w)
    w = MODEL["mcmc"]["split_rhat_max"][name]
    check(f"shuffled chains: largest split R-hat, {max(rh, key=rh.get)} (published {w:.4f})", max(rh.values()), w - .004, w + .004, "%.4f")
    u, tau = AC["solution"] == sol, []
    for q in TH:
        cs_ = 2 * np.cumsum(AC[q][u]) - 1
        tau.append(cs_[np.argmax(np.arange(len(cs_)) >= 5 * cs_)])
    w = MODEL["mcmc"]["tau_max"][name]
    check(f"shuffled chains: longest autocorrelation time, {TH[int(np.argmax(tau))]} (published {w:.1f} steps)", max(tau), w * .99, w * 1.01, "%.1f")
    check("shuffled chains: run length in those autocorrelation times (not independent exploration)", MODEL["mcmc"]["steps_after_burn"][name] / max(tau), 50, 1100, "%.0f")

# ---------------------------------------------------------------- 10. forecasts
print("\n10. Forecast primary eclipses: 60 posterior draws per solution, integrated to the end of 2027 with DOP853")
FC = MODEL["forecasts"]
NF = np.array([f["epoch"] for f in FC])
for sol, name in ((1, "co_rotating"), (2, "counter_rotating")):
    u = np.where(DR["solution"] == sol)[0]
    u = u[np.linspace(0, len(u) - 1, 60).astype(int)]
    ps = [{q: DR[q][j] for q in TH + ["P1", "L1"]} for j in u]
    key = ("pro", "ret")[sol - 1]
    evs = batch(ps, FC[-1][key]["btjd"] + 3)[0]
    T, Vc, drift = [], [], []
    for p, a in zip(ps, evs):
        d = dict(D, e=np.hypot(D["e"], np.exp(p["ljt"]) / 86400))
        a = np.array(sorted(a))
        c = times_chi2(a, d)[2]
        drift.append(np.abs(c[0] + c[1] * D["n"] / 300).max())
        X = np.c_[np.ones(len(D["t"])), D["n"] / 300] / d["e"][:, None]
        CC = np.linalg.inv(X.T @ X)  # the pair's epoch and period are marginalised in the fit, so their covariance counts below
        x = a[a[:, 1] == 0, 0]
        nx = np.round((x - T00) / P0)
        z = np.array([np.where(nx == q)[0][0] for q in NF])
        B = np.c_[np.ones(len(NF)), NF / 300]
        T.append(x[z] + B @ c)
        Vc.append(np.einsum("ij,jk,ik->i", B, CC, B))
    T, Vc = np.array(T), np.mean(Vc, 0)
    print(f"   {name.replace('_', '-')} solution")
    check("largest drift of the raw model times against the observed cycles (d; half a cycle is 1.16)", max(drift), 0, .1, "%.4f")
    for j, f in enumerate(FC):
        w = f[key]
        check(f"BJD {w['btjd'] + 2457000:.4f} (epoch {f['epoch']}): recomputed minus published (sigma)", (np.median(T[:, j]) - w["btjd"]) * 1440 / w["err_min"], -.45, .45, "%.2f")
        check(f"   total 1-sigma error (min; published {w['err_min']:.2f})", np.sqrt(T[:, j].var(ddof=1) + Vc[j]) * 1440, .72 * w["err_min"], 1.35 * w["err_min"], "%.2f")
        same("   part from the pair's own epoch and period (min)", np.sqrt(Vc[j]) * 1440, w["err_ephemeris_min"], .05, "%.2f")

print("\nALL CHECKS PASSED" if not bad else f"\n{bad} CHECK(S) FAILED")
sys.exit(bool(bad))
