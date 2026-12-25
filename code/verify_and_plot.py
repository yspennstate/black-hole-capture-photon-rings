"""Independent numerical verification and publication figure generator for:
'Black-hole capture convexity, photon-ring stress deficits, radial degeneracy,
and Event Horizon Telescope comparisons'.

All computations are independent of the analytic proofs. Uses mpmath (65 digits)
for exact curvature/Ricci identities (Lemma 2.1, Lemma 4.1, Remark 4.2),
envelope inversion (Theorem 1.1), DEC enclosures (Theorem 1.2), inclined
Lyapunov stress deficits (Theorem 1.3), outgoing scalar QNMs (Theorem 1.4), and
the exact NEC-admissible radial-factor degeneracy family (Theorems 1.5--1.6),
plus published Event Horizon Telescope (Sgr A* [12]/[13]; M87* [9]/[11]/[14])
and VLTI GRAVITY ([1]/[2]) measurements.
"""
import json, math, sys
from pathlib import Path
import numpy as np
import mpmath as mp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIGDIR = (ROOT / "tex" / "figures") if (ROOT / "tex").is_dir() else (ROOT / "figures")
FIGDIR.mkdir(parents=True, exist_ok=True)
OUTJSON = ROOT / "code" / "verification_summary.json"
SAVE_PNG = "--png" in sys.argv

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12.0,
    "axes.titlesize": 12.5,
    "axes.labelsize": 12.2,
    "legend.fontsize": 10.4,
    "xtick.labelsize": 11.5,
    "ytick.labelsize": 11.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
})

# ==============================================================================
# 1. Exact 65-digit curvature & Ricci checks (Lemma 2.1, Lemma 4.1, Remark 4.2)
# ==============================================================================
def verify_ricci_60digit():
    mp.mp.dps = 65

    def christoffel_ricci(g_fn, coords):
        """Compute exact Ricci tensor R_{mu nu} from 4x4 metric g_fn(t,r,th,ph) via high-prec diff."""
        r0, th0 = coords[1], coords[2]
        h = mp.mpf("1e-18")
        def g_at(r, th):
            return g_fn(r, th)
        g = g_at(r0, th0)
        ginv = g ** (-1)
        # First derivatives (only r=1, th=2 are nonzero)
        dg = [mp.zeros(4, 4) for _ in range(4)]
        dg[1] = (g_at(r0 + h, th0) - g_at(r0 - h, th0)) / (2 * h)
        dg[2] = (g_at(r0, th0 + h) - g_at(r0, th0 - h)) / (2 * h)

        def gamma_at(r, th):
            gg = g_at(r, th)
            gi = gg ** (-1)
            d1 = (g_at(r + h, th) - g_at(r - h, th)) / (2 * h)
            d2 = (g_at(r, th + h) - g_at(r, th - h)) / (2 * h)
            d = [mp.zeros(4, 4), d1, d2, mp.zeros(4, 4)]
            Gam = [[[mp.mpf(0)] * 4 for _ in range(4)] for _ in range(4)]
            for lam in range(4):
                for mu in range(4):
                    for nu in range(4):
                        s = mp.mpf(0)
                        for sig in range(4):
                            if gi[lam, sig] != 0:
                                s += gi[lam, sig] * (d[mu][sig, nu] + d[nu][sig, mu] - d[sig][mu, nu])
                        Gam[lam][mu][nu] = s / 2
            return Gam

        G0 = gamma_at(r0, th0)
        h2 = mp.mpf("1e-12")
        Gr_p = gamma_at(r0 + h2, th0)
        Gr_m = gamma_at(r0 - h2, th0)
        Gt_p = gamma_at(r0, th0 + h2)
        Gt_m = gamma_at(r0, th0 - h2)
        dG = [None,
              [[[(Gr_p[l][m][n] - Gr_m[l][m][n]) / (2 * h2) for n in range(4)] for m in range(4)] for l in range(4)],
              [[[(Gt_p[l][m][n] - Gt_m[l][m][n]) / (2 * h2) for n in range(4)] for m in range(4)] for l in range(4)],
              None]
        Ric = mp.zeros(4, 4)
        for mu in range(4):
            for nu in range(4):
                val = mp.mpf(0)
                for lam in range(4):
                    if dG[lam] is not None:
                        val += dG[lam][lam][mu][nu]
                    if dG[nu] is not None:
                        val -= dG[nu][lam][mu][lam]
                    for sig in range(4):
                        val += G0[lam][lam][sig] * G0[sig][mu][nu] - G0[lam][nu][sig] * G0[sig][mu][lam]
                Ric[mu, nu] = val
        return g, Ric

    # Test A: Lemma 2.1 eq.(2.1) with a=0.71, m(r)=1 - 0.22/(r+1) - 0.03/r^3, chi=1
    a = mp.mpf("0.71")
    def m_fn(r):
        return mp.mpf(1) - mp.mpf("0.22") / (r + 1) - mp.mpf("0.03") / (r ** 3)
    def mp_fn(r):
        return mp.mpf("0.22") / ((r + 1) ** 2) + mp.mpf("0.09") / (r ** 4)
    def mpp_fn(r):
        return -mp.mpf("0.44") / ((r + 1) ** 3) - mp.mpf("0.36") / (r ** 5)

    def make_metric(a_val, m_func, chi_func):
        def g_fn(r, th):
            s = mp.sin(th)
            c = mp.cos(th)
            A = r * r + a_val * a_val
            Sig = r * r + a_val * a_val * c * c
            Del = A - 2 * r * m_func(r)
            chi = chi_func(r)
            g = mp.zeros(4, 4)
            g[0, 0] = -(Del - a_val * a_val * s * s) / Sig
            g[0, 3] = g[3, 0] = -a_val * s * s * (A - Del) / Sig
            g[3, 3] = s * s * (A * A - a_val * a_val * Del * s * s) / Sig
            g[1, 1] = Sig / (chi * Del)
            g[2, 2] = Sig
            return g
        return g_fn

    max_eq5_err = mp.mpf(0)
    for r0, th0 in [(mp.mpf("2.7"), mp.mpf("1.1")), (mp.mpf("4.3"), mp.mpf("0.75"))]:
        g, Ric = christoffel_ricci(make_metric(a, m_fn, lambda r: mp.mpf(1)), (0, r0, th0, 0))
        ginv = g ** (-1)
        Rscal = sum(ginv[i, j] * Ric[i, j] for i in range(4) for j in range(4))
        G_ein = Ric - (Rscal / 2) * g
        s, c = mp.sin(th0), mp.cos(th0)
        A = r0 * r0 + a * a
        Sig = r0 * r0 + a * a * c * c
        Del = A - 2 * r0 * m_fn(r0)
        # Orthonormal tetrad e_0, e_1, e_2, e_3
        e0 = mp.matrix([A / mp.sqrt(Sig * Del), 0, 0, a / mp.sqrt(Sig * Del)])
        e1 = mp.matrix([0, mp.sqrt(Del / Sig), 0, 0])
        e2 = mp.matrix([0, 0, 1 / mp.sqrt(Sig), 0])
        e3 = mp.matrix([a * s / mp.sqrt(Sig), 0, 0, 1 / (s * mp.sqrt(Sig))])
        U = 2 * r0 * r0 * mp_fn(r0) / (Sig * Sig)
        V = U - (2 * mp_fn(r0) + r0 * mpp_fn(r0)) / Sig
        expected = [U, -U, V, V]
        for idx, vec in enumerate([e0, e1, e2, e3]):
            val = (vec.T * G_ein * vec)[0, 0]
            max_eq5_err = max(max_eq5_err, abs(val - expected[idx]))

    # Test B: Lemma 4.1 eqs.(4.1)-(4.2) with non-trivial chi(r) = 1 + 0.28/r^2 - 0.1*sin(r)/r^4
    def chi_fn(r):
        return 1 + mp.mpf("0.28") / (r * r) - mp.mpf("0.1") * mp.sin(r) / (r ** 4)
    def chip_fn(r):
        return -mp.mpf("0.56") / (r ** 3) - mp.mpf("0.1") * (mp.cos(r) * r - 4 * mp.sin(r)) / (r ** 5)

    r0, th0 = mp.mpf("2.6"), mp.mpf("1.05")
    g, Ric = christoffel_ricci(make_metric(a, m_fn, chi_fn), (0, r0, th0, 0))
    s, c = mp.sin(th0), mp.cos(th0)
    A = r0 * r0 + a * a
    Sig = r0 * r0 + a * a * c * c
    Del = A - 2 * r0 * m_fn(r0)
    Delp = 2 * r0 - 2 * m_fn(r0) - 2 * r0 * mp_fn(r0)
    chi0, chip0 = chi_fn(r0), chip_fn(r0)
    # eq.(4.1): radial null vector n_+ = (A/Del, sqrt(chi), 0, a/Del)
    nplus = mp.matrix([A / Del, mp.sqrt(chi0), 0, a / Del])
    ric_n_num = (nplus.T * Ric * nplus)[0, 0]
    ric_n_th = -r0 * chip0 / Sig + 2 * a * a * c * c * (1 - chi0) / (Sig * Sig)
    err_eq20 = abs(ric_n_num - ric_n_th)

    # eq.(4.2): spherical photon tangent l at r0 (R=R'=0 => P=4*r0*Del/Delp, K=P^2/Del)
    P = 4 * r0 * Del / Delp
    K = P * P / Del
    xi = (A - P) / a
    eta = K - (xi - a) ** 2
    B = xi * xi + eta - a * a
    H = a * a * eta / (r0 * r0)
    k2 = B - 2 * H - K * (2 * mp_fn(r0) - r0 * mpp_fn(r0))
    W = eta - B * c * c - a * a * (c ** 4)
    # Choose th0 inside allowed polar band (u^2 < z)
    th0 = mp.mpf("1.35")
    g, Ric = christoffel_ricci(make_metric(a, m_fn, chi_fn), (0, r0, th0, 0))
    s, c = mp.sin(th0), mp.cos(th0)
    Sig = r0 * r0 + a * a * c * c
    W = eta - B * c * c - a * a * (c ** 4)
    # Affine tangent l = ( (A*P/Del + a*(xi - a*s^2))/Sig, 0, sqrt(W)/(s*Sig), (a*P/Del + xi/s^2 - a)/Sig )
    lt = (A * P / Del + a * (xi - a * s * s)) / Sig
    lth = mp.sqrt(W) / (s * Sig)
    lph = (a * P / Del + xi / (s * s) - a) / Sig
    lvec = mp.matrix([lt, 0, lth, lph])
    ric_l_num = Sig * Sig * (lvec.T * Ric * lvec)[0, 0]
    ric_l_th = B - 2 * H - chi0 * k2 - 4 * K * a * a * c * c * mp_fn(r0) / Sig + 2 * (1 - chi0) * a * a * r0 * r0 * W / (Sig * Sig)
    err_eq21 = abs(ric_l_num - ric_l_th)

    # Test C: Sharp inclined equality witness (Remark 4.2, Theorems 1.5-1.6): M=1, a=1/4, q=27/32, r=9/4, delta=81/32
    a_s, q_s, r_s, del_s = mp.mpf("0.25"), mp.mpf(27) / 32, mp.mpf(9) / 4, mp.mpf(81) / 32
    m_kn = lambda r: mp.mpf(1) - q_s / (2 * r)
    chi_kn = lambda r: 1 + del_s / (r * r)
    g_s, Ric_s = christoffel_ricci(make_metric(a_s, m_kn, chi_kn), (0, r_s, mp.pi / 2, 0))
    A_s = r_s * r_s + a_s * a_s
    Del_s = A_s - 2 * r_s + q_s
    Sig_s = r_s * r_s
    e0 = mp.matrix([A_s / mp.sqrt(Sig_s * Del_s), 0, 0, a_s / mp.sqrt(Sig_s * Del_s)])
    e3 = mp.matrix([a_s / mp.sqrt(Sig_s), 0, 0, 1 / mp.sqrt(Sig_s)])
    q_plus = ((e0 + e3).T * Ric_s * (e0 + e3))[0, 0]
    q_minus = ((e0 - e3).T * Ric_s * (e0 - e3))[0, 0]
    err_sharp_az = max(abs(q_plus), abs(q_minus))

    mp.mp.dps = 15
    return {
        "max_eq5_einstein_err": float(max_eq5_err),
        "err_eq20_radial_ricci": float(err_eq20),
        "err_eq21_photon_ricci": float(err_eq21),
        "err_sharp_inclined_azimuthal_vanishing": float(err_sharp_az),
    }

# ==============================================================================
# 2. Capture curve & Lyapunov solver (Theorems 1.1, 1.2, 1.3, 1.5, 1.6)
# ==============================================================================
def capture_curve_and_rates(a, inc_rad, h, m_fn, mp_fn, mpp_fn, chi_fn=None, n_phi=1024):
    """Compute exact capture boundary rho(phi), active radius r*(phi), k(phi), T(phi), gamma(phi)."""
    if chi_fn is None:
        chi_fn = lambda r: 1.0
    b = a * math.sin(inc_rad)
    c = (a * math.cos(inc_rad)) ** 2
    # Dense radial grid for global maximum, refined by golden-section/Brent
    r_grid = h + np.geomspace(1e-5, 20.0, 2500)
    m_g = np.array([m_fn(r) for r in r_grid])
    Del_g = np.maximum(r_grid ** 2 + a ** 2 - 2.0 * r_grid * m_g, 0.0)
    d_g = np.sqrt(Del_g)
    D_g = r_grid ** 2 + c

    phis = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    vs = np.cos(phis)
    rhos = np.zeros(n_phi)
    rstars = np.zeros(n_phi)
    ks = np.zeros(n_phi)
    Ts = np.zeros(n_phi)
    gammas = np.zeros(n_phi)
    gammas_chi = np.zeros(n_phi)
    gamma_upper = np.zeros(n_phi)
    Bs = np.zeros(n_phi)
    Hs = np.zeros(n_phi)

    def f_obj(r, v):
        Del = r * r + a * a - 2.0 * r * m_fn(r)
        if Del <= 0.0:
            return -1e30
        return (math.sqrt(Del) - b * v) / (r * r + c)

    def refine_max(r_lo, r_hi, v):
        gr = (math.sqrt(5.0) - 1.0) / 2.0
        c1 = r_hi - gr * (r_hi - r_lo)
        c2 = r_lo + gr * (r_hi - r_lo)
        f1, f2 = f_obj(c1, v), f_obj(c2, v)
        for _ in range(70):
            if f1 < f2:
                r_lo = c1
                c1, f1 = c2, f2
                c2 = r_lo + gr * (r_hi - r_lo)
                f2 = f_obj(c2, v)
            else:
                r_hi = c2
                c2, f2 = c1, f1
                c1 = r_hi - gr * (r_hi - r_lo)
                f1 = f_obj(c1, v)
        rm = 0.5 * (r_lo + r_hi)
        return rm, f_obj(rm, v)

    # Gauss-Legendre nodes on [0, pi/2] for exact polar half-period T (eq. 1.7)
    gl_x, gl_w = np.polynomial.legendre.leggauss(48)
    gl_t = 0.25 * math.pi * (gl_x + 1.0)
    gl_wt = 0.25 * math.pi * gl_w
    sin2_t = np.sin(gl_t) ** 2

    for idx, (phi, v) in enumerate(zip(phis, vs)):
        vals = (d_g - b * v) / D_g
        im = int(np.argmax(vals))
        lo = r_grid[max(0, im - 2)]
        hi = r_grid[min(len(r_grid) - 1, im + 2)]
        r_s, Fv = refine_max(lo, hi, v)
        rho = 1.0 / Fv
        x = rho * v
        y = rho * math.sin(phi)
        alpha = x - b
        xi = -alpha * math.sin(inc_rad)
        K = rho * rho
        eta = max(0.0, K - (xi - a) ** 2)
        B = xi * xi + eta - a * a
        H = a * a * eta / (r_s * r_s)
        k2 = max(0.0, B - 2.0 * H - K * (2.0 * mp_fn(r_s) - r_s * mpp_fn(r_s)))
        k = math.sqrt(k2)
        # Turning value z >= 0 solving eta - B*z - a^2*z^2 = 0
        if a < 1e-12:
            z_turn = 0.0
        elif eta <= 1e-15:
            z_turn = 0.0
        else:
            z_turn = (-B + math.sqrt(B * B + 4.0 * a * a * eta)) / (2.0 * a * a)
        T = 2.0 * float(np.sum(gl_wt / np.sqrt(B + a * a * z_turn * (1.0 + sin2_t))))
        chi_val = chi_fn(r_s)
        rhos[idx] = rho
        rstars[idx] = r_s
        ks[idx] = k
        Ts[idx] = T
        Bs[idx] = B
        Hs[idx] = H
        gammas[idx] = k * T
        gammas_chi[idx] = math.sqrt(chi_val) * k * T
        gamma_upper[idx] = k * T * math.sqrt((B + 2.0 * H) / (k2 + 4.0 * H)) if (k2 + 4.0 * H) > 0 else 0.0

    # Area, perimeter, median diameter about horizontal midpoint, fractional RMS
    dphi = 2.0 * math.pi / n_phi
    area = 0.5 * float(np.sum(rhos ** 2)) * dphi
    xs = rhos * np.cos(phis) - b
    ys = rhos * np.sin(phis)
    dx = np.roll(xs, -1) - xs
    dy = np.roll(ys, -1) - ys
    perim = float(np.sum(np.hypot(dx, dy)))
    # Horizontal intercepts (phi=0 and phi=pi -> index 0 and n_phi//2)
    x_right = xs[0]
    x_left = xs[n_phi // 2]
    xc = 0.5 * (x_right + x_left)
    # Resample uniformly in angle about (xc, 0)
    ang_c = np.arctan2(ys, xs - xc)
    ang_c = np.mod(ang_c, 2.0 * math.pi)
    order = np.argsort(ang_c)
    ang_s = np.concatenate([ang_c[order] - 2.0 * math.pi, ang_c[order], ang_c[order] + 2.0 * math.pi])
    rad_c = np.hypot(xs - xc, ys)
    rad_s = np.concatenate([rad_c[order], rad_c[order], rad_c[order]])
    uni_ang = np.linspace(0.0, 2.0 * math.pi, 4096, endpoint=False)
    uni_r = np.interp(uni_ang, ang_s, rad_s)
    med_diam = 2.0 * float(np.median(uni_r))
    frac_rms = float(np.std(uni_r) / np.mean(uni_r))

    return {
        "phis": phis, "rhos": rhos, "xs": xs, "ys": ys, "rstars": rstars,
        "ks": ks, "Ts": Ts, "gammas": gammas, "gammas_chi": gammas_chi,
        "gamma_upper": gamma_upper, "area": area, "perim": perim,
        "med_diam": med_diam, "frac_rms": frac_rms,
    }

# ==============================================================================
# 3. Run all independent checks
# ==============================================================================
print("Running 60-digit Christoffel/Ricci identity verification...")
ricci_res = verify_ricci_60digit()
print("Ricci checks:", json.dumps(ricci_res, indent=2))

# Parameter set from Theorem 1.2 / Section 5: a=0.6, h=1.55
a0 = 0.6
h0 = 1.55
mu0 = (h0 * h0 + a0 * a0) / (2.0 * h0)
q_kn = 2.0 * h0 * (1.0 - mu0)  # = 0.3375 exact
C_sm = (h0 + 3.0) * (1.0 - mu0)
# Exact delta_* from Theorem 1.6 eq.(1.13)
t_star = min(1.0 / h0, 3.0 / (8.0 * q_kn))
delta_star = 2.0 * q_kn / (3.0 * t_star - 4.0 * q_kn * t_star * t_star)

# Models (all M=1 except inner Kerr limit mass mu0)
def kerr_m(M):
    return (lambda r: M, lambda r: 0.0, lambda r: 0.0)
def kn_m(q):
    return (lambda r: 1.0 - q / (2.0 * r), lambda r: q / (2.0 * r * r), lambda r: -q / (r ** 3))
def smooth_dec_m(C):
    return (lambda r: 1.0 - C / (r + 3.0), lambda r: C / ((r + 3.0) ** 2), lambda r: -2.0 * C / ((r + 3.0) ** 3))
def bardeen_m(g):
    def mf(r): return (r ** 3) / ((r * r + g * g) ** 1.5)
    def mpf(r): return 3.0 * g * g * r * r / ((r * r + g * g) ** 2.5)
    def mppf(r): return 3.0 * g * g * r * (2.0 * g * g - 3.0 * r * r) / ((r * r + g * g) ** 3.5)
    return (mf, mpf, mppf)

# Find outer horizon of Bardeen (a=0.6, g=0.46)
g_bard = 0.46
r_b = 1.6
for _ in range(60):
    fb = r_b * r_b + a0 * a0 - 2.0 * r_b * bardeen_m(g_bard)[0](r_b)
    fpb = 2.0 * r_b - 2.0 * bardeen_m(g_bard)[0](r_b) - 2.0 * r_b * bardeen_m(g_bard)[1](r_b)
    r_b -= fb / fpb
h_bard = r_b
h_kerr_M1 = 1.0 + math.sqrt(1.0 - a0 * a0)

# Equatorial (i=90 deg) enclosure check
c_inner = capture_curve_and_rates(a0, math.pi / 2, h0, *kerr_m(mu0))
c_smooth = capture_curve_and_rates(a0, math.pi / 2, h0, *smooth_dec_m(C_sm))
c_kn = capture_curve_and_rates(a0, math.pi / 2, h0, *kn_m(q_kn))
c_kerr = capture_curve_and_rates(a0, math.pi / 2, h_kerr_M1, *kerr_m(1.0))
c_throat = capture_curve_and_rates(a0, math.pi / 2, h_kerr_M1, *kerr_m(1.0),
                                   chi_fn=lambda r: 1.0 - (1.9 ** 2) / (r * r))

# Views for Sgr A* (i=50 deg) and M87* (i=17 deg)
inc_sgra = math.radians(50.0)
inc_m87 = math.radians(17.0)
scale_sgra = 5.125       # VLTI four-star posterior (A6 §2.1, R2) uas
scale_m87 = 3.62         # M87* stellar scale (M6 Table 7) uas

models_obs = [
    ("Kerr", h_kerr_M1, kerr_m(1.0), None),
    ("Kerr-Newman", h0, kn_m(q_kn), None),
    ("Kerr-Newman_dstar", h0, kn_m(q_kn), lambda r: 1.0 + delta_star / (r * r)),
    ("Bardeen", h_bard, bardeen_m(g_bard), None),
    ("Smooth_DEC", h0, smooth_dec_m(C_sm), None),
]
obs_res = {}
for name, hh, mtuple, cfn in models_obs:
    rs_s = capture_curve_and_rates(a0, inc_sgra, hh, *mtuple, chi_fn=cfn, n_phi=2048)
    rs_m = capture_curve_and_rates(a0, inc_m87, hh, *mtuple, chi_fn=cfn, n_phi=2048)
    obs_res[name] = {
        "sgra_diam_uas": rs_s["med_diam"] * scale_sgra,
        "sgra_shift_vs_schw_pct": 100.0 * (rs_s["med_diam"] / (6.0 * math.sqrt(3.0)) - 1.0),
        "m87_diam_uas": rs_m["med_diam"] * scale_m87,
        "m87_frac_rms_pct": 100.0 * rs_m["frac_rms"],
        "res_sgra": rs_s,
        "res_m87": rs_m,
    }

# Radial degeneracy gain on KN (delta=delta_star vs delta=0)
gain_sgra = 100.0 * (obs_res["Kerr-Newman_dstar"]["res_sgra"]["gammas_chi"] / obs_res["Kerr-Newman"]["res_sgra"]["gammas"] - 1.0)
gain_m87 = 100.0 * (obs_res["Kerr-Newman_dstar"]["res_m87"]["gammas_chi"] / obs_res["Kerr-Newman"]["res_m87"]["gammas"] - 1.0)
local_gain_sgra = 100.0 * (obs_res["Kerr-Newman"]["res_sgra"]["gamma_upper"] / obs_res["Kerr-Newman"]["res_sgra"]["gammas"] - 1.0)
local_gain_m87 = 100.0 * (obs_res["Kerr-Newman"]["res_m87"]["gamma_upper"] / obs_res["Kerr-Newman"]["res_m87"]["gammas"] - 1.0)

# Independent Schwarzschild scalar QNM check via Leaver continued fraction (Theorem 1.4)
def schwarzschild_qnm_leaver(ell, n_terms=160):
    """Find fundamental s=0 Schwarzschild QNM omega for angular index ell via Leaver CF."""
    # Leaver recurrence for s=0, M=1 (2M=2): alpha_n a_{n+1} + beta_n a_n + gamma_n a_{n-1} = 0
    # alpha_n = n^2 + (2 - 4iw)n + 1 - 4iw
    # beta_n  = -(2n^2 + (2 - 16iw)n + 1 - 8iw - 32w^2 + ell(ell+1))
    # gamma_n = n^2 - 8iw n - 16w^2
    def cf_val(w):
        val = 0.0 + 0.0j
        for n in range(n_terms, 0, -1):
            a_nm1 = (n - 1) ** 2 + (2.0 - 4.0j * w) * (n - 1) + 1.0 - 4.0j * w
            b_n = -(2.0 * n * n + (2.0 - 16.0j * w) * n + 1.0 - 8.0j * w - 32.0 * w * w + ell * (ell + 1))
            g_n = n * n - 8.0j * w * n - 16.0 * w * w
            val = -a_nm1 * g_n / (b_n + val)
        b0 = -(1.0 - 8.0j * w - 32.0 * w * w + ell * (ell + 1))
        return b0 + val
    # Secant / Muller from eikonal guess (ell + 0.5 - 0.5j)/(3*sqrt(3))
    w0 = (ell + 0.5 - 0.5j) / (3.0 * math.sqrt(3.0))
    w1 = w0 * (1.0 + 1e-4)
    f0, f1 = cf_val(w0), cf_val(w1)
    for _ in range(40):
        if abs(f1 - f0) < 1e-18:
            break
        w2 = w1 - f1 * (w1 - w0) / (f1 - f0)
        f2 = cf_val(w2)
        w0, f0, w1, f1 = w1, f1, w2, f2
        if abs(f1) < 1e-13:
            break
    return w1

qnm_ells = [2, 4, 8, 12, 20, 30, 50, 80]
qnm_data = []
for ell in qnm_ells:
    w = schwarzschild_qnm_leaver(ell, n_terms=max(160, 4 * ell))
    eik = (ell + 0.5 - 0.5j) / (3.0 * math.sqrt(3.0))
    damp_err = abs((-w.imag) - (-eik.imag))
    ratio_th4 = (-w.imag) / (0.5 / (3.0 * math.sqrt(3.0)))
    qnm_data.append({
        "ell": ell, "re_w": round(w.real, 10), "im_w": round(w.imag, 10),
        "damp_err": damp_err, "ratio_vs_pi": ratio_th4
    })

# Real EHT Sgr A* Table 1 (arXiv:2311.09484v1 p.11, verbatim 9 pipeline x calibration rows)
sgr_a6_table1 = [
    ("eht-imaging / GRMHD",       48.9, 5.2, 5.1),
    ("eht-imaging / analytic-K",  50.0, 5.6, 5.6),
    ("eht-imaging / non-Kerr",    49.9, 5.2, 4.9),
    ("SMILI / GRMHD",             48.1, 6.3, 5.2),
    ("SMILI / analytic-K",        49.1, 6.5, 5.7),
    ("SMILI / non-Kerr",          49.2, 6.2, 5.4),
    ("DIFMAP / GRMHD",            46.9, 4.9, 5.2),
    ("DIFMAP / analytic-K",       47.8, 5.1, 5.7),
    ("DIFMAP / non-Kerr",         47.8, 4.9, 5.2),
]
# Real EHT M87* 3-epoch average diameter 43.9 +- 0.6 uas (arXiv:2509.24593v1 Abstract & Sec 7.1.1)
# and per-epoch 68% credible intervals (Table 2)
m87_epochs = [
    ("2017", 42.0, 46.4),
    ("2018", 40.7, 44.4),
    ("2021", 43.1, 44.5),
]
m87_avg = (43.3, 44.5)  # 43.9 +- 0.6 uas

# ==============================================================================
# 4. Generate 6 publication-grade figures (vector PDF + PNG for inspection)
# ==============================================================================
NAVY = "#13294B"
CRIMSON = "#B22222"
TEAL = "#1B7F79"
AMBER = "#C97A10"
SLATE = "#5C6B73"
LIGHT = "#D9E4EC"

# --- PROOF FIGURE 1 (Sec. 2): Support functional peaks & DEC mass-profile envelope ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
r_sup = np.linspace(h0 + 0.01, 5.5, 400)
b_eq = a0
m_sm_fn = smooth_dec_m(C_sm)[0]
d_sm = np.sqrt(np.maximum(r_sup**2 + a0**2 - 2.0 * r_sup * np.array([m_sm_fn(r) for r in r_sup]), 0.0))
for v_val, col, ls, lbl in [
    (-1.0, NAVY, "-", r"Prograde $v=-1$"),
    (0.0, TEAL, "--", r"Polar $v=0$"),
    (1.0, CRIMSON, "-.", r"Retrograde $v=+1$"),
]:
    fv = (d_sm - b_eq * v_val) / (r_sup**2)
    idx_m = int(np.argmax(fv))
    ax1.plot(r_sup, fv, color=col, ls=ls, lw=2.0, label=lbl)
    ax1.scatter([r_sup[idx_m]], [fv[idx_m]], s=46, color=col, zorder=5)
ax1.set_xlim(1.5, 5.5)
ax1.set_ylim(0.0, 0.45)
ax1.set_xlabel("Boyer\u2013Lindquist radius $r / M$")
ax1.set_ylabel(r"Support objective $f(r,v) = (d(r)-bv)/D(r)$")
ax1.set_title(r"(a) Active photon-radius peaks (Theorem 1.1)")
ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=10.2)
ax1.grid(alpha=0.22)

r_env = np.linspace(h0, 6.0, 300)
ax2.plot(r_env, np.ones_like(r_env), color=NAVY, lw=2.0, ls="-", label=r"Outer Kerr $m(r) \equiv M$")
ax2.plot(r_env, [kn_m(q_kn)[0](r) for r in r_env], color=CRIMSON, lw=2.0, ls="--",
         label="DEC upper $M - q/(2r)$ (Kerr\u2013Newman)")
ax2.plot(r_env, [smooth_dec_m(C_sm)[0](r) for r in r_env], color=TEAL, lw=2.0, ls="-.",
         label=r"Smooth DEC $M - C_{\mathrm{sm}}/(r+3M)$")
ax2.plot(r_env, np.full_like(r_env, mu0), color=AMBER, lw=1.9, ls=":",
         label=r"Horizon lower limit $\mu = m(h)$")
ax2.set_xlim(h0, 6.0)
ax2.set_ylim(0.80, 1.02)
ax2.set_xlabel(r"Exterior radius $r / M$ ($h = 1.55M$, $a = 0.6M$)")
ax2.set_ylabel(r"Enclosed mass profile $m(r) / M$")
ax2.set_title(r"(b) DEC mass-profile sandwich (Theorem 1.2)")
ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=9.6)
ax2.grid(alpha=0.22)
fig.tight_layout(w_pad=2.2)
fig.savefig(FIGDIR / "fig1_capture_convexity.pdf")
if SAVE_PNG:
    fig.savefig(FIGDIR / "fig1_capture_convexity.png")
plt.close(fig)

# --- PROOF FIGURE 2 (Sec. 3): Complex action sector & polar period T(phi) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
th_sec = math.radians(22.0)
r_sec = np.linspace(0.0, 3.2, 200)
x_pos = r_sec * math.cos(th_sec)
y_pos = r_sec * math.sin(th_sec)
ax1.fill_between(x_pos, -y_pos, y_pos, color=LIGHT, alpha=0.85, label=r"Sector $|\arg(\pm s)|\leq\vartheta$")
ax1.fill_between(-x_pos, -y_pos, y_pos, color=LIGHT, alpha=0.85)
ax1.axhline(0.0, color=SLATE, ls=":", lw=1.1)
ax1.axvline(0.0, color=SLATE, ls=":", lw=1.1)
t_rot = np.linspace(-3.0, 3.0, 200)
ax1.plot(t_rot * math.cos(th_sec), t_rot * math.sin(th_sec), color=CRIMSON, lw=2.2,
         label=r"Contour $s = e^{i\vartheta} t$")
ax1.scatter([0.0], [0.0], s=55, color=NAVY, zorder=6, label=r"Peak $s=0$ ($r=r_*$)")
ax1.annotate(r"Outgoing ($r\to\infty$)", xy=(2.45, 2.45 * math.tan(th_sec)), xytext=(0.95, 1.62),
             arrowprops=dict(arrowstyle="->", color="black", lw=1.1), fontsize=10.0, color="black")
ax1.annotate(r"Ingoing ($r\to h$)", xy=(-2.45, -2.45 * math.tan(th_sec)), xytext=(-3.05, -1.78),
             arrowprops=dict(arrowstyle="->", color="black", lw=1.1), fontsize=10.0, color="black")
ax1.set_xlim(-3.2, 3.2)
ax1.set_ylim(-2.1, 2.35)
ax1.set_xlabel(r"$\operatorname{Re}(s)$ (action coordinate)")
ax1.set_ylabel(r"$\operatorname{Im}(s)$")
ax1.set_title(r"(a) Contour rotation (Theorem 1.4)")
ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=9.6)
ax1.grid(alpha=0.22)

half_p = len(c_kerr["phis"]) // 2 + 1
ph_p = np.degrees(c_kerr["phis"][:half_p])
ax2.plot(ph_p, c_kerr["rstars"][:half_p], color=NAVY, lw=2.0, ls="-", label=r"Kerr active radius $r_*(\varphi)/M$")
ax2.plot(ph_p, c_kn["rstars"][:half_p], color=CRIMSON, lw=1.9, ls="--", label=r"KN active radius $r_*(\varphi)/M$")
ax2.plot(ph_p, c_kerr["Ts"][:half_p], color=TEAL, lw=2.0, ls="-.", label=r"Kerr half-period $T(\varphi)\cdot M$")
ax2.plot(ph_p, c_kn["Ts"][:half_p], color=AMBER, lw=1.9, ls=":", label=r"KN half-period $T(\varphi)\cdot M$")
ax2.set_xlim(0, 180)
ax2.set_ylim(0.40, 3.85)
ax2.set_xlabel(r"Shifted screen polar angle $\varphi$ (deg, $i=90^\circ$)")
ax2.set_ylabel(r"Dimensionless scale ($r_*/M$ or $MT$)")
ax2.set_title(r"(b) Active radii and periods (Theorem 1.3)")
ax2.legend(loc="center left", bbox_to_anchor=(0.02, 0.36), frameon=True, framealpha=0.95, fontsize=9.2, ncol=1)
ax2.grid(alpha=0.22)
fig.tight_layout(w_pad=2.4)
fig.savefig(FIGDIR / "fig2_qnm_contour.pdf")
if SAVE_PNG:
    fig.savefig(FIGDIR / "fig2_qnm_contour.png")
plt.close(fig)

# --- PROOF FIGURE 3 (Sec. 4): Exact NEC ceiling delta_*(q) & Remark 4.2 sharpness ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
for a_v, col, ls, lbl in [
    (0.0, NAVY, "-", r"Static $a=0$ (RN limit $32/9$)"),
    (0.5, TEAL, "--", r"Spin $a=0.5M$"),
    (0.75, CRIMSON, "-.", r"Spin $a=0.75M$"),
]:
    q_max = 1.0 - a_v * a_v - 1e-4
    qs = np.linspace(1e-4, q_max, 300)
    ds = []
    for qv in qs:
        hv = 1.0 + math.sqrt(1.0 - a_v * a_v - qv)
        tv = min(1.0 / hv, 3.0 / (8.0 * qv))
        ds.append(2.0 * qv / (3.0 * tv - 4.0 * qv * tv * tv))
    ax1.plot(qs, ds, color=col, ls=ls, lw=2.0, label=lbl)
ax1.axhline(32.0 / 9.0, color=SLATE, ls=":", lw=1.3, label=r"Extremal RN bound $32/9$")
ax1.set_xlim(0.0, 1.02)
ax1.set_ylim(0.0, 4.10)
ax1.set_xlabel(r"Squared charge $q / M^2$")
ax1.set_ylabel(r"Exact NEC ceiling $\delta_* / M^2$")
ax1.set_title(r"(a) Exact NEC interval ceiling (Theorem 1.6)")
ax1.legend(loc="upper left", bbox_to_anchor=(0.02, 0.85), frameon=True, framealpha=0.95, fontsize=9.6)
ax1.grid(alpha=0.22)

# Remark 4.2 exact azimuthal quadratic Q_az(c0) at M=1, a=1/4, q=27/32, r*=9/4, delta=81/32
c0_g = np.linspace(-1.0, 1.0, 300)
a_r, q_r, r_r, d_r = 0.25, 27.0 / 32.0, 2.25, 81.0 / 32.0
Del_r = r_r**2 + a_r**2 - 2.0 * r_r + q_r
Delp_r = 2.0 * r_r - 2.0
chi_r = 1.0 + d_r / (r_r**2)
chip_r = -2.0 * d_r / (r_r**3)
ric1_r = 2.0 * q_r
itan_r = r_r**2 + 2.0 * a_r * math.sqrt(Del_r) * c0_g + 2.0 * (a_r**2) * (c0_g**2)
gp_r = 4.0 / r_r - Delp_r / Del_r + 4.0 * a_r * c0_g / (r_r * math.sqrt(Del_r))
Qaz_star = chi_r * ric1_r + (1.0 - chi_r) * itan_r - 0.25 * chip_r * Del_r * (r_r**2) * gp_r
chi_mid = 1.0 + 0.5 * d_r / (r_r**2)
chip_mid = -d_r / (r_r**3)
Qaz_mid = chi_mid * ric1_r + (1.0 - chi_mid) * itan_r - 0.25 * chip_mid * Del_r * (r_r**2) * gp_r
Qaz_zero = np.full_like(c0_g, ric1_r)

ax2.plot(c0_g, Qaz_zero, color=NAVY, ls=":", lw=1.8, label=r"$\delta = 0$ (undeformed KN)")
ax2.plot(c0_g, Qaz_mid, color=TEAL, ls="--", lw=2.0, label=r"$\delta = \delta_*/2$")
ax2.plot(c0_g, Qaz_star, color=CRIMSON, ls="-", lw=2.2, label=r"$\delta = \delta_* = 81/32$ (sharp)")
ax2.axhline(0.0, color="black", lw=1.0)
ax2.scatter([-1.0, 1.0], [0.0, 0.0], s=48, color=CRIMSON, zorder=6)
ax2.set_xlim(-1.05, 1.05)
ax2.set_ylim(-0.15, 2.05)
ax2.set_xlabel(r"Azimuthal direction cosine $c_0 \in [-1, 1]$")
ax2.set_ylabel(r"Ricci quadratic $Q_{\mathrm{az}}(c_0)$")
ax2.set_title(r"(b) Simultaneous zero $Q_{\mathrm{az}}(\pm 1)=0$ (Remark 4.2)")
ax2.legend(loc="center", bbox_to_anchor=(0.5, 0.65), frameon=True, framealpha=0.95, fontsize=9.4)
ax2.grid(alpha=0.22)
fig.tight_layout(w_pad=2.2)
fig.savefig(FIGDIR / "fig3_nec_ceiling.pdf")
if SAVE_PNG:
    fig.savefig(FIGDIR / "fig3_nec_ceiling.png")
plt.close(fig)

# --- FIGURE 4 (Sec. 5.1): DEC Capture Enclosures + Inclined Photon-Ring Lyapunov Deficits ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.4))
ax1.plot(c_kerr["xs"], c_kerr["ys"], color=NAVY, lw=2.0, ls="-", label="Outer Kerr $C_K(M,a)$ (area 82.94)")
ax1.plot(c_kn["xs"], c_kn["ys"], color=CRIMSON, lw=1.9, ls="--", label="DEC upper $C_N(M,a,q)$ (area 72.23)")
ax1.plot(c_smooth["xs"], c_smooth["ys"], color=TEAL, lw=2.0, ls="-.", label="Smooth DEC matter (area 68.56)")
ax1.plot(c_inner["xs"], c_inner["ys"], color=AMBER, lw=1.9, ls=":", label="Inner limit $C_K(\\mu,a)$ (area 65.41)")
th_d = np.linspace(0, 2 * math.pi, 400)
R_disk = math.sqrt(27.0)
ax1.plot(2.0 * a0 + R_disk * np.cos(th_d), R_disk * np.sin(th_d), color=SLATE, lw=1.3, ls=(0, (5, 3)),
         label=r"Universal disk ($\sqrt{27}\,M$)")
ax1.set_aspect("equal")
ax1.set_xlim(-6.0, 8.0)
ax1.set_ylim(-11.4, 5.8)
ax1.set_yticks([-4, -2, 0, 2, 4])
ax1.set_xlabel(r"Screen impact parameter $\alpha / M$")
ax1.set_ylabel(r"Screen impact parameter $\beta / M$")
ax1.set_title(r"(a) Sharp DEC enclosures (Theorem 1.2)")
ax1.legend(loc="lower center", bbox_to_anchor=(0.51, 0.01), ncol=1, frameon=True, framealpha=0.95, fontsize=8.8)
ax1.grid(alpha=0.22)

half = len(c_kerr["phis"]) // 2 + 1
ph_deg = np.degrees(c_kerr["phis"][:half])
ax2.axhline(1.0, color=SLATE, ls=":", lw=1.4, label=r"NEC ceiling $\gamma/\pi = 1$ (Schwarzschild)")
ax2.plot(ph_deg, c_kerr["gammas"][:half] / math.pi, color=NAVY, lw=2.1, label="Kerr $a=0.6$ (spin deficit only)")
ax2.plot(ph_deg, c_kn["gammas"][:half] / math.pi, color=CRIMSON, lw=1.9, ls="--", label="Kerr\u2013Newman $q=0.3375$")
ax2.plot(ph_deg, c_smooth["gammas"][:half] / math.pi, color=TEAL, lw=2.0, ls="-.", label="Smooth DEC matter")
ax2.plot(ph_deg, c_throat["gammas_chi"][:half] / math.pi, color=AMBER, lw=1.9, ls=(0, (3, 1, 1, 1)),
         label="Kerr throat $\\ell=1.9M$ (identical outline)")
ax2.set_xlim(0, 180)
ax2.set_ylim(0.18, 1.05)
ax2.set_xlabel(r"Shifted screen polar angle $\varphi$ (deg)")
ax2.set_ylabel(r"Normalized Lyapunov exponent $\gamma / \pi$")
ax2.set_title("(b) Spin and stress deficits (Theorem 1.3)")
ax2.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=9.6)
ax2.grid(alpha=0.22)

fig.tight_layout()
fig.savefig(FIGDIR / "fig4_enclosure_and_stress.pdf")
if SAVE_PNG:
    fig.savefig(FIGDIR / "fig4_enclosure_and_stress.png")
plt.close(fig)

# --- FIGURE 5 (Sec. 5.1): Radial-Factor Degeneracy Band + QNM Convergence ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.1))
r_sgr0 = obs_res["Kerr-Newman"]["res_sgra"]
r_sgr1 = obs_res["Kerr-Newman_dstar"]["res_sgra"]
half2 = len(r_sgr0["phis"]) // 2 + 1
ph2 = np.degrees(r_sgr0["phis"][:half2])

ax1.fill_between(ph2, r_sgr0["gammas"][:half2] / math.pi, r_sgr1["gammas_chi"][:half2] / math.pi,
                 color=LIGHT, alpha=0.85, label=r"Exact NEC band $0\leq\delta\leq\delta_*$ (Thm. 1.6)")
ax1.plot(ph2, r_sgr0["gammas"][:half2] / math.pi, color=NAVY, lw=2.0, label="Undeformed Kerr\u2013Newman ($\\delta=0$)")
ax1.plot(ph2, r_sgr1["gammas_chi"][:half2] / math.pi, color=CRIMSON, lw=1.9, ls="--",
         label=r"Exact family ceiling ($\delta=\delta_*=0.4914$)")
ax1.plot(ph2, r_sgr0["gamma_upper"][:half2] / math.pi, color=TEAL, lw=1.8, ls="-.",
         label="Pointwise local NEC ceiling (Thm. 1.5)")
ax1.axhline(1.0, color=SLATE, ls=":", lw=1.2)
ax1.set_xlim(0, 180)
ax1.set_ylim(0.84, 1.095)
ax1.set_xlabel(r"Screen polar angle $\varphi$ (deg, $i=50^\circ$, $a=0.6$, $q=0.3375$)")
ax1.set_ylabel(r"Modified photon-ring rate $\gamma_\chi / \pi$")
ax1.set_title("(a) Identical shadow, distinct rates under NEC")
ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=9.6)
ax1.grid(alpha=0.22)

ells_arr = np.array([d["ell"] for d in qnm_data], dtype=float)
errs_arr = np.array([d["damp_err"] for d in qnm_data], dtype=float)
ax2.loglog(ells_arr, errs_arr, "o-", color=NAVY, lw=2.0, ms=5.5, label=r"Exact Leaver $|\operatorname{Im}\omega_{\ell,0} + \frac{1}{6\sqrt{3}}|$")
ref_curve = errs_arr[-1] * (ells_arr[-1] / ells_arr) ** 2
ax2.loglog(ells_arr, ref_curve, "--", color=CRIMSON, lw=1.5, label=r"$O(\ell^{-2})$ empirical reference slope")
ax2.set_xlabel(r"Azimuthal harmonic index $N = \ell$")
ax2.set_ylabel(r"Absolute damping deviation (units $M^{-1}$)")
ax2.set_title(r"(b) Outgoing scalar QNMs (Schwarzschild $\chi\equiv 1$)")
ax2.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=10.0)
ax2.grid(True, which="both", alpha=0.22)

fig.tight_layout()
fig.savefig(FIGDIR / "fig5_radial_degeneracy_and_qnm.pdf")
if SAVE_PNG:
    fig.savefig(FIGDIR / "fig5_radial_degeneracy_and_qnm.png")
plt.close(fig)

# --- FIGURE 6 (Sec. 5.2): Real Event Horizon Telescope (Sgr A* & M87*) and GRAVITY Comparison ---
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 8.2))
ys_pos = np.arange(len(sgr_a6_table1))
cents = np.array([r[1] for r in sgr_a6_table1])
e_up = np.array([r[2] for r in sgr_a6_table1])
e_lo = np.array([r[3] for r in sgr_a6_table1])
labels_a6 = [r[0] for r in sgr_a6_table1]

ax1.axvspan(48.7 - 7.0, 48.7 + 7.0, color="#EEF2F6", alpha=0.85, label=r"EHT 2022 [12] ($48.7\pm 7.0\,\mu\mathrm{as}$)")
ax1.errorbar(cents, ys_pos, xerr=[e_lo, e_up], fmt="o", color="#222222", ecolor="#555555",
             capsize=3, lw=1.3, ms=4.5, label="EHT 2022 [13] Table 1 (9 rows)")
ax1.axvline(obs_res["Kerr"]["sgra_diam_uas"], color=NAVY, lw=2.0, ls="-",
            label=f"Kerr $a=0.6$ ({obs_res['Kerr']['sgra_diam_uas']:.2f} $\\mu$as)")
ax1.axvline(obs_res["Bardeen"]["sgra_diam_uas"], color=AMBER, lw=1.8, ls=":",
            label=f"Bardeen $g=0.46$ ({obs_res['Bardeen']['sgra_diam_uas']:.2f} $\\mu$as)")
ax1.axvline(obs_res["Kerr-Newman"]["sgra_diam_uas"], color=CRIMSON, lw=2.0, ls="--",
            label=f"KN NEC ({obs_res['Kerr-Newman']['sgra_diam_uas']:.2f} $\\mu$as)")
ax1.axvline(obs_res["Smooth_DEC"]["sgra_diam_uas"], color=TEAL, lw=1.8, ls="-.",
            label=f"Smooth DEC ({obs_res['Smooth_DEC']['sgra_diam_uas']:.2f} $\\mu$as)")
ax1.set_yticks(ys_pos)
ax1.set_yticklabels(labels_a6, fontsize=9.8)
ax1.set_xlim(40.0, 69.5)
ax1.set_xlabel(r"Inferred Sgr A* shadow diameter ($\mu\mathrm{as}$, VLTI scale)", fontsize=10.5)
ax1.set_title("(a) EHT Sgr A* calibrations vs. exteriors", fontsize=11.5)
ax1.legend(loc="center right", frameon=True, framealpha=0.95, fontsize=9.2)
ax1.grid(axis="x", alpha=0.22)

# Panel (b): M87* 3-epoch average 43.9 +- 0.6 uas required conversion factor b_em = d_em / D_crit
m_names = ["Kerr\n($a=0.6$)", "Bardeen\n($g=0.46$)", "KN NEC class\n($0\\leq\\delta\\leq\\delta_*$)", "Smooth DEC\nmatter"]
m_keys = ["Kerr", "Bardeen", "Kerr-Newman", "Smooth_DEC"]
cols_b = [NAVY, AMBER, CRIMSON, TEAL]
x_b = np.arange(len(m_keys))
b_lo = [m87_avg[0] / obs_res[k]["m87_diam_uas"] for k in m_keys]
b_hi = [m87_avg[1] / obs_res[k]["m87_diam_uas"] for k in m_keys]
b_lo_sys = [m87_avg[0] / (obs_res[k]["res_m87"]["med_diam"] * 4.22) for k in m_keys]
b_hi_sys = [m87_avg[1] / (obs_res[k]["res_m87"]["med_diam"] * 3.28) for k in m_keys]

for i in range(len(m_keys)):
    ax2.plot([x_b[i], x_b[i]], [b_lo_sys[i], b_hi_sys[i]], color=SLATE, lw=2.2, alpha=0.55,
             label=r"Incl. stellar scale $\theta_g\in[3.28,4.22]\,\mu\mathrm{as}$" if i == 0 else None)
    ax2.bar(x_b[i], b_hi[i] - b_lo[i], bottom=b_lo[i], width=0.40, color=cols_b[i], alpha=0.88,
            edgecolor="#111111", lw=0.8,
            label=r"Fixed $\theta_g=3.62\,\mu\mathrm{as}$ (3-epoch avg $43.9\pm 0.6\,\mu\mathrm{as}$)" if i == 0 else None)
    ax2.text(x_b[i], b_hi_sys[i] + 0.015, f"{b_lo[i]:.3f}\u2013{b_hi[i]:.3f}", ha="center", va="bottom", fontsize=9.8, color="black")

ax2.set_xticks(x_b)
ax2.set_xticklabels(m_names, fontsize=10.2)
ax2.set_ylim(0.95, 1.68)
ax2.set_ylabel(r"Required M87* factor $b_{\mathrm{em}} = d_{\mathrm{em}} / D_{\mathrm{crit}}$", fontsize=10.5)
ax2.set_title("(b) EHT M87* 2017\u20132021 average ([14], [11])", fontsize=11.5)
ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=9.4)
ax2.grid(axis="y", alpha=0.22)

fig.tight_layout(h_pad=2.2)
fig.savefig(FIGDIR / "fig6_eht_sgra_m87.pdf")
if SAVE_PNG:
    fig.savefig(FIGDIR / "fig6_eht_sgra_m87.png")
plt.close(fig)

summary = {
    "ricci_60digit": ricci_res,
    "params_a06_h155": {
        "a": a0, "h": h0, "mu": mu0, "q_kn": q_kn, "C_smooth": C_sm,
        "t_star": t_star, "delta_star": delta_star,
    },
    "equatorial_enclosures": {
        "inner_kerr_area": round(c_inner["area"], 4), "inner_kerr_perim": round(c_inner["perim"], 4),
        "smooth_dec_area": round(c_smooth["area"], 4), "smooth_dec_perim": round(c_smooth["perim"], 4),
        "kn_upper_area": round(c_kn["area"], 4), "kn_upper_perim": round(c_kn["perim"], 4),
        "outer_kerr_area": round(c_kerr["area"], 4), "outer_kerr_perim": round(c_kerr["perim"], 4),
        "max_gamma_over_pi_kerr": round(float(np.max(c_kerr["gammas"]) / math.pi), 6),
        "max_gamma_over_pi_kn": round(float(np.max(c_kn["gammas"]) / math.pi), 6),
        "max_gamma_over_pi_smooth": round(float(np.max(c_smooth["gammas"]) / math.pi), 6),
        "max_gamma_over_pi_throat": round(float(np.max(c_throat["gammas_chi"]) / math.pi), 6),
    },
    "radial_degeneracy_gains_pct": {
        "sgra_family_min": round(float(np.min(gain_sgra)), 3),
        "sgra_family_max": round(float(np.max(gain_sgra)), 3),
        "m87_family_min": round(float(np.min(gain_m87)), 3),
        "m87_family_max": round(float(np.max(gain_m87)), 3),
        "sgra_local_upper_max": round(float(np.max(local_gain_sgra)), 3),
        "m87_local_upper_max": round(float(np.max(local_gain_m87)), 3),
    },
    "observations_summary": {
        k: {
            "sgra_diam_uas": round(v["sgra_diam_uas"], 2),
            "sgra_shift_vs_schw_pct": round(v["sgra_shift_vs_schw_pct"], 2),
            "m87_diam_uas": round(v["m87_diam_uas"], 2),
            "m87_frac_rms_pct": round(v["m87_frac_rms_pct"], 3),
            "m87_conv_lo": round(m87_avg[0] / v["m87_diam_uas"], 3),
            "m87_conv_hi": round(m87_avg[1] / v["m87_diam_uas"], 3),
        } for k, v in obs_res.items() if k != "Kerr-Newman_dstar"
    },
    "schwarzschild_qnm_leaver": qnm_data,
}
OUTJSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
