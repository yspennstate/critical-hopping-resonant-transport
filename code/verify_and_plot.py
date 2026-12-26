#!/usr/bin/env python3
"""
Independent certified verification and publication figure generator for:
  'Quantum Transport Through Resonant Pairs in Critical Random Hopping Strips'
  (slug: critical-hopping-resonant-transport)

Verifies from scratch:
  1. 50-digit python-flint ARB certificates:
     - 2-channel coupled strip calibration E[log ||diag(4,1) O e_1||] = log(5/2) = -log(0.4)
     - Reflected Brownian motion cubic lower-tail constants C_open(a), C_inf(a) (Thm. 7)
       cross-checked directly against high-order numerical quadrature of p_1*g and h_inf*g
     - Total-variation open-extension bound (Thm. 7) at s=12
  2. Exact rational (fractions.Fraction) audits:
     - All 256 binary length-8 bond words x 5 energies: exact transfer characteristic-polynomial
       identity and deterministic quadratic-form inequality (Thm. 3)
     - All 4,096 binary length-12 (13-site) words at eta in {1/9, 5/3}: exact inward parity bounds (Prop. 2)
  3. Exact spectral time integration & coupled strip transport (Thms. 1-2):
     - Cross-check spectral cut-overlap formula against 96-node matrix-exponential quadrature (<1e-14)
     - Filtered shell weight h^2 L_V(1_{J_h}; T) for scalar and coupled 2-channel strip
     - Unfiltered physical moments M_1(T), M_2(T) (critical N=32,64,96 vs detuned mu=-0.20)
     - 2-channel ballistic counterexample m_1(t) proportional to t (Prop. 1)
  4. Binary band-filtered squared tails (Thm. 3), quenched single-sample damped attenuation sqrt(R)
     scaling (Thm. 4), paired open (2R) vs extended (14R) hit-fraction jump, and direct reflected-Brownian
     Monte Carlo evaluation of the Theorem 7 limit gap at a=2, sigma=log 2, Z<=1
  5. Kondakci et al. (PRA 94, 021804(R), 2016; arXiv:1609.07543) 101-/100-waveguide protocols:
     - 101-guide dimerization shell-power scan, 100-guide length-averaged first moment (dimerization &
       binary disorder), paired nested open-boundary arrays (4R+1 vs 8R+1), and exact 256-word 9-guide
       two-damping-rate parity switch (eta=0.8 vs 1.6)
  6. Generates 6 large-font pure-black-text vector PDF figures (7.4 x 3.35 in).
"""

import json
import math
import os
import time
from fractions import Fraction

import flint
from flint import arb
import numpy as np
from scipy.linalg import eigh, eigh_tridiagonal, expm, svd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "figures")
DATA_DIR = os.path.join(ROOT, "data")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

PREVIEW_DIR = os.environ.get("PREVIEW_PNG_DIR", "")
if PREVIEW_DIR:
    os.makedirs(PREVIEW_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Computer Modern Roman", "Times New Roman"],
    "mathtext.fontset": "cm",
    "font.size": 9.0,
    "axes.titlesize": 9.6,
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.6,
    "text.color": "black",
    "axes.labelcolor": "black",
    "axes.edgecolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_PURP = "#CC79A7"
C_AMBER = "#E69F00"
C_SKY = "#56B4E9"
C_BLACK = "#000000"


def save_fig(fig, stem):
    pdf_path = os.path.join(FIG_DIR, stem + ".pdf")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    if PREVIEW_DIR:
        png_path = os.path.join(PREVIEW_DIR, stem + ".png")
        fig.savefig(png_path, dpi=180, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


# ==============================================================================
# PART 1: 50-DIGIT ARB CERTIFICATES (COUPLED STRIP & REFLECTED CUBIC COEFFS)
# ==============================================================================
def arb_cubic_coeffs(a_val, sigma_val, n_modes=80):
    """50-digit ARB exact C_open and C_inf from Theorem 8 Eqs. (60) & (67)."""
    flint.ctx.dps = 55
    a = arb(a_val)
    sig = arb(sigma_val)
    lam = (arb.pi() ** 2) * (sig ** 2) / (2 * a * a)
    sum_v2 = arb(0)
    sum_odd_v = arb(0)
    sum_even_v = arb(0)
    sum_odd_v_minus_v2 = arb(0)
    for n in range(1, n_modes + 1):
        vn = (-lam * (n * n)).exp()
        sum_v2 += vn * vn
        if n % 2 == 1:
            sum_odd_v += vn
            sum_odd_v_minus_v2 += vn - vn * vn
        else:
            sum_even_v += vn
    f_open = (1 + 2 * sum_v2) / a
    f_inf = 1 / a
    int_open = (4 / (a * a)) * sum_odd_v * (1 + 2 * sum_even_v)
    int_inf = (4 / (a * a)) * sum_odd_v_minus_v2
    c_open = (arb(4) / 3) * f_open * int_open
    c_inf = (arb(4) / 3) * f_inf * int_inf
    # Direct Eq. (67) positive gap: int (p1(0,x) - 1/a) g(x) dx = 8/a^2 sum_{1<=m<n, m+n odd} exp(-lam(m^2+n^2))
    gap_67 = arb(0)
    for m in range(1, n_modes):
        for n in range(m + 1, n_modes + 1):
            if (m + n) % 2 == 1:
                gap_67 += (-lam * (m * m + n * n)).exp()
    gap_67 *= 8 / (a * a)
    int_const_g = (4 / (a * a)) * sum_odd_v
    assert abs((int_open - int_const_g) - gap_67) < arb("1e-45")
    return c_open, c_inf, f_open, int_open, int_inf, lam


def check_part1_arb():
    flint.ctx.dps = 55
    # 1. Exact 2-channel calibration: (1/2pi) int_0^{2pi} 0.5 log(16 cos^2 th + sin^2 th) dth = log(5/2)
    N_q = 512
    acc = arb(0)
    for k in range(N_q):
        th = 2 * arb.pi() * k / N_q
        c, s = th.cos(), th.sin()
        acc += (16 * c * c + s * s).log() / 2
    mean_log = acc / N_q
    target_log = (arb(5) / 2).log()
    cal_err = float(abs(mean_log - target_log))
    assert cal_err < 1e-40, f"Calibration err {cal_err}"

    # 2. Cubic coefficients at a=2, sigma=log(2)
    sig2 = arb(2).log()
    c_op, c_in, f_op, int_op, int_in, lam2 = arb_cubic_coeffs(2, sig2, n_modes=80)
    assert abs(float(c_op) - 0.718666) < 1e-6
    assert abs(float(c_in) - 0.168006) < 1e-6

    # Independent 64-node Gauss-Legendre quadrature cross-check of int_0^a p_1(0,x) g(x) dx and int_0^a h_inf(x) g(x) dx
    a_f = 2.0
    lam_f = float(lam2)
    gl_x, gl_w = np.polynomial.legendre.leggauss(64)
    xs = 0.5 * a_f * (gl_x + 1.0)
    ws = 0.5 * a_f * gl_w
    p1_x = np.full_like(xs, 1.0 / a_f)
    g_x = np.zeros_like(xs)
    q1_int_x = np.zeros_like(xs)
    for n in range(1, 50):
        vn = math.exp(-lam_f * n * n)
        p1_x += (2.0 / a_f) * vn * np.cos(n * math.pi * xs / a_f)
        g_x += (2.0 * n * math.pi / (a_f * a_f)) * vn * np.sin(n * math.pi * xs / a_f)
        if n % 2 == 1:
            q1_int_x += (4.0 / (n * math.pi)) * vn * np.sin(n * math.pi * xs / a_f)
    h_inf_x = (1.0 - q1_int_x) / a_f
    quad_open = float(np.sum(ws * p1_x * g_x))
    quad_inf = float(np.sum(ws * h_inf_x * g_x))
    quad_err = max(abs(quad_open - float(int_op)), abs(quad_inf - float(int_in)))
    assert quad_err < 1e-13, f"Quad err {quad_err}"

    # 3. Eq. (61) total-variation bound at s=12, a=2, sigma=log(2)
    tv_12 = float(2 * sum((-lam2 * (n * n) * 12).exp() for n in range(1, 40)))
    assert tv_12 < 0.00163

    # Curve across a/sigma in [0.8, 5.0]
    a_rat_grid = np.linspace(0.8, 5.0, 50)
    c_op_curve, c_in_curve = [], []
    for ar in a_rat_grid:
        co, ci, _, _, _, _ = arb_cubic_coeffs(float(ar), 1.0, n_modes=60)
        c_op_curve.append(float(co))
        c_in_curve.append(float(ci))
        assert float(co) > float(ci) > 0.0

    # Eq. (61) TV curve vs s in [0.2, 14] at a=2, sigma=log(2)
    s_grid = np.linspace(0.2, 14.0, 60)
    tv_curve = [min(1.0, 2.0 * sum(math.exp(-lam_f * n * n * sv) for n in range(1, 40))) for sv in s_grid]

    return {
        "two_channel_cal_err": cal_err,
        "C_open_a2_log2": round(float(c_op), 8),
        "C_inf_a2_log2": round(float(c_in), 8),
        "ratio_open_inf": round(float(c_op / c_in), 6),
        "quad_crosscheck_err": quad_err,
        "tv_bound_s12": round(tv_12, 8),
        "a_rat_grid": a_rat_grid.tolist(),
        "c_op_curve": c_op_curve,
        "c_in_curve": c_in_curve,
        "s_grid": s_grid.tolist(),
        "tv_curve": tv_curve,
    }


# ==============================================================================
# PART 2: EXACT RATIONAL (FRACTION) TRANSFER & PARITY AUDITS
# ==============================================================================
def check_part2_rational():
    # A. Exact transfer determinant identity & Theorem 3 Eq. (28) quadratic form on all 256 length-8 words
    def mat_mul(A, B):
        return (
            (A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]),
            (A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]),
        )

    def frob2(A):
        return A[0][0] ** 2 + A[0][1] ** 2 + A[1][0] ** 2 + A[1][1] ** 2

    def char_poly_tridiag(bonds, E):
        # det(E - H_{[a,b]}): p_{k} = E p_{k-1} - b^2 p_{k-2}
        # For len(bonds) = m bonds -> m+1 sites
        n = len(bonds) + 1
        p_prev2 = Fraction(1)
        p_prev1 = E
        if n == 0:
            return Fraction(1)
        if n == 1:
            return E
        for b in bonds:
            p_cur = E * p_prev1 - (b * b) * p_prev2
            p_prev2, p_prev1 = p_prev1, p_cur
        return p_prev1

    vals = (Fraction(1, 2), Fraction(2, 1))
    energies = (Fraction(0), Fraction(1, 2), Fraction(-2), Fraction(1, 256), Fraction(-1, 4096))
    splits_checked = 0
    for mask in range(256):
        word = [vals[(mask >> i) & 1] for i in range(8)]
        for E in energies:
            # Build prefix products B(b_0)...B(b_{k-1}) and suffix products
            Bs = [((Fraction(0), Fraction(1) / b), (-b, E / b)) for b in word]
            # Check determinant representation on full word: prod(b_i) * B(b_0)...B(b_7)
            prod_B = ((Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)))
            prod_b = Fraction(1)
            for b, Bm in zip(word, Bs):
                prod_B = mat_mul(prod_B, Bm)
                prod_b *= b
            # Compare with exact char_poly matrix: [[-b_7^2 p_{1:6}, p_{1:7}], [-b_7^2 p_{0:6}, p_{0:7}]]
            # Note: bonds[a:b] has sites a..b; here sites 0..8 correspond to 8 bonds word[0..7]
            # Let's check p_{0:7} (sites 0..7 -> bonds word[0..6])!
            b_last = word[-1]
            p_0_7 = char_poly_tridiag(word[:-1], E)
            p_1_7 = char_poly_tridiag(word[1:-1], E)
            p_0_6 = char_poly_tridiag(word[:-2], E)
            p_1_6 = char_poly_tridiag(word[1:-2], E)
            assert prod_b * prod_B[0][0] == -(b_last * b_last) * p_1_6
            assert prod_b * prod_B[0][1] == p_1_7
            assert prod_b * prod_B[1][0] == -(b_last * b_last) * p_0_6
            assert prod_b * prod_B[1][1] == p_0_7
            # Check Eq. (28) quadratic form inequality |Y|_F^2 ||Pv||^2 <= 4(|Q|_F^2 ||v||^2 + |P|_F^2 ||Yv||^2)
            # for splits k = 1..7 (Y = Q P, where P = right suffix, Q = left prefix)
            P = ((Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)))
            pref = [((Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)))]
            for Bm in Bs:
                pref.append(mat_mul(pref[-1], Bm))
            suff = [None] * 9
            suff[8] = ((Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)))
            for idx in range(7, -1, -1):
                suff[idx] = mat_mul(Bs[idx], suff[idx + 1])
            fY = frob2(prod_B)
            Y00, Y01, Y10, Y11 = prod_B[0][0], prod_B[0][1], prod_B[1][0], prod_B[1][1]
            YT_Y_00 = Y00 * Y00 + Y10 * Y10
            YT_Y_01 = Y00 * Y01 + Y10 * Y11
            YT_Y_11 = Y01 * Y01 + Y11 * Y11
            for k in range(1, 8):
                Q = pref[k]
                P = suff[k]
                fQ, fP = frob2(Q), frob2(P)
                P00, P01, P10, P11 = P[0][0], P[0][1], P[1][0], P[1][1]
                PT_P_00 = P00 * P00 + P10 * P10
                PT_P_01 = P00 * P01 + P10 * P11
                PT_P_11 = P01 * P01 + P11 * P11
                # M = 4 (fQ I + fP Y^T Y) - fY P^T P must be positive semidefinite
                m00 = 4 * (fQ + fP * YT_Y_00) - fY * PT_P_00
                m01 = 4 * (fP * YT_Y_01) - fY * PT_P_01
                m11 = 4 * (fQ + fP * YT_Y_11) - fY * PT_P_11
                assert m00 >= 0 and m11 >= 0 and (m00 * m11 - m01 * m01) >= 0
                splits_checked += 1

    # B. Exact rational parity check (Eqs. (81)-(82)) on all 4,096 length-12 words at eta=1/9, 5/3
    parity_checks = 0
    for eta in (Fraction(1, 9), Fraction(5, 3)):
        for mask in range(4096):
            # 12 bonds: 6 left (idx 0..5 outward), 6 right (idx 0..5 outward)
            cL = [vals[(mask >> i) & 1] for i in range(6)]
            cR = [vals[(mask >> (i + 6)) & 1] for i in range(6)]
            def solve_arm_frac(cs):
                # h_6 = eta; h_k = eta + c_k^2 / h_{k+1}
                hs = [None] * 7
                hs[6] = eta
                for k in range(5, -1, -1):
                    hs[k] = eta + (cs[k] * cs[k]) / hs[k + 1]
                return hs
            hL = solve_arm_frac(cL)
            hR = solve_arm_frac(cR)
            t0 = eta / (eta + (cL[0] * cL[0]) / hL[1] + (cR[0] * cR[0]) / hR[1])
            # Exact inward recursion and Proposition 2 bounds:
            # t_1 = eta * c_0 / (h_1 * (eta + cL0^2/hL1) + c_0^2) <= eta * c_0 / (eta^2 + c_0^2)
            # and Parseval balance sum_{all sites} t_j^2 == t0.
            tR = [t0]
            for k in range(6):
                tR.append(tR[-1] * cR[k] / hR[k + 1])
            assert tR[1] <= (eta * cR[0]) / (eta * eta + cR[0] * cR[0])
            tL = [t0]
            for k in range(6):
                tL.append(tL[-1] * cL[k] / hL[k + 1])
            norm2 = t0 * t0 + sum(x * x for x in tR[1:]) + sum(x * x for x in tL[1:])
            assert norm2 == t0, f"Exact Parseval identity failed: {norm2} != {t0}"
            parity_checks += 1

    return {
        "transfer_splits_passed": splits_checked,
        "parity_parseval_words_passed": parity_checks,
    }


# ==============================================================================
# PART 3: THEOREMS 1 & 2 (EXACT TIME INTEGRATION, STRIP SHELL, BALLISTIC)
# ==============================================================================
def exact_moments_1d(bonds, Ts):
    """Exact time-averaged physical M_1(T) and M_2(T) via cut-overlap spectral formula."""
    n = len(bonds) + 1
    ev, V = eigh_tridiagonal(np.zeros(n), bonds)
    # Build C_{ab}(k) = sum_{i<=k} V[i,a] V[i,b] for k=0..n-2
    # Trick: sum_{k=0}^{n-2} C_{ab}(k)^2 and (sum_{k=0}^{n-2} C_{ab}(k))^2
    # Using vectorized prefix sums!
    # For n<=192, V is (n, n): compute pairwise products in chunks or directly via einsum
    # Even faster: note sum_{k=0}^{n-2} C_{ab}(k) = sum_{i=0}^{n-1} (n - 1 - i) V[i,a] V[i,b] = (V^T diag(n-1-i) V)_{ab}!
    idx_w = np.arange(n - 1, -1, -1, dtype=np.float64)
    S2_mat = (V.T * idx_w[None, :]) @ V  # exact sum_k C_{ab}(k)!
    S2_sq = S2_mat * S2_mat

    # For S1_mat[a,b] = sum_{k=0}^{n-2} C_{ab}(k)^2:
    # Let P_k = V[:k+1].T @ V[:k+1] updated by rank-1 outer products!
    S1_sq = np.zeros((n, n), dtype=np.float64)
    Ck = np.zeros((n, n), dtype=np.float64)
    for k in range(n - 1):
        vk = V[k, :]
        Ck += np.outer(vk, vk)
        S1_sq += Ck * Ck

    dE = ev[:, None] - ev[None, :]
    M1s, M2s = [], []
    for T in Ts:
        # np.sinc(x) = sin(pi x) / (pi x) -> sinc(T dE) = np.sinc(T dE / pi)
        g = 1.0 - np.sinc((T / math.pi) * dE)
        M1s.append(float((2.0 / n) * np.sum(g * S1_sq)))
        M2s.append(float((2.0 / n) * np.sum(g * S2_sq)))
    return M1s, M2s


def check_part3_transport():
    rng = np.random.default_rng(20261225)

    # 1. Cross-check exact spectral moment formula vs 96-node Gauss-Legendre quadrature of exp(-itH) on 24 sites
    b24 = np.exp(rng.uniform(-1.2, 1.2, size=23))
    T_test = 7.3
    m1_spec, m2_spec = exact_moments_1d(b24, [T_test])
    H24 = np.diag(b24, 1) + np.diag(b24, -1)
    gl_x, gl_w = np.polynomial.legendre.leggauss(96)
    ts_gl = 0.5 * T_test * (gl_x + 1.0)
    ws_gl = 0.5 * gl_w
    dist_m = np.abs(np.arange(24)[:, None] - np.arange(24)[None, :])
    m1_q, m2_q = 0.0, 0.0
    for tv, wv in zip(ts_gl, ws_gl):
        U = expm(-1j * tv * H24)
        P = np.abs(U) ** 2
        m1_q += wv * float(np.sum(dist_m * P)) / 24.0
        m2_q += wv * float(np.sum((dist_m ** 2) * P)) / 24.0
    quad_mom_err = max(abs(m1_spec[0] - m1_q), abs(m2_spec[0] - m2_q))
    assert quad_mom_err < 1e-13, f"Spectral moment err {quad_mom_err}"

    # 2. Theorem 2 unfiltered physical moments M_1(T), M_2(T) across h = log T in [1, 60]
    hs_mom = np.array([1.0, 1.8, 3.0, 5.0, 8.5, 14.0, 22.0, 35.0, 60.0])
    Ts_mom = np.exp(hs_mom)
    mom_curves = {}
    for label, N_cells, n_samp, mu_val in [
        ("N32_crit", 32, 64, 0.0),
        ("N64_crit", 64, 48, 0.0),
        ("N96_crit", 96, 36, 0.0),
        ("N96_det", 96, 36, -0.20),
    ]:
        arr1 = np.zeros((n_samp, len(hs_mom)))
        arr2 = np.zeros((n_samp, len(hs_mom)))
        for s_i in range(n_samp):
            n_sites = 2 * N_cells
            base = np.exp(rng.uniform(-1.2, 1.2, size=n_sites - 1))
            if mu_val != 0.0:
                base[1::2] *= math.exp(mu_val)
            m1, m2 = exact_moments_1d(base, Ts_mom)
            arr1[s_i] = m1
            arr2[s_i] = m2
        mom_curves[label] = {
            "m1_mean": np.mean(arr1, axis=0).tolist(),
            "m1_se": (np.std(arr1, axis=0, ddof=1) / math.sqrt(n_samp)).tolist(),
            "m2_mean": np.mean(arr2, axis=0).tolist(),
            "m2_se": (np.std(arr2, axis=0, ddof=1) / math.sqrt(n_samp)).tolist(),
        }

    # 3. Theorem 1 filtered shell weight h^2 L_V(1_{J_h}; T) (scalar N=128 & coupled 2-channel strip N=64)
    hs_sh = np.array([4.0, 6.0, 8.0, 10.0, 12.0])
    lam_sh = 0.5
    shell_res = {}
    for kind, d_ch, N_cells, n_samp in [("scalar_N128", 1, 128, 64), ("strip2_N64", 2, 64, 48)]:
        vals = np.zeros((n_samp, len(hs_sh)))
        for s_i in range(n_samp):
            # Build Q of size (d_ch * N_cells)
            M = d_ch * N_cells
            Q = np.zeros((M, M), dtype=np.float64)
            if d_ch == 1:
                b_d = np.exp(rng.uniform(-1.2, 1.2, size=N_cells))
                b_o = np.exp(rng.uniform(-1.2, 1.2, size=N_cells - 1))
                np.fill_diagonal(Q, b_d)
                for j in range(1, N_cells):
                    Q[j, j - 1] = -b_o[j - 1]
            else:
                # Coupled 2-channel strip: D = I, A = 0.4 * diag(4, 1) * O(theta)
                for j in range(N_cells):
                    Q[2 * j : 2 * j + 2, 2 * j : 2 * j + 2] = np.eye(2)
                    if j >= 1:
                        th = rng.uniform(0.0, 2.0 * math.pi)
                        ct, st = math.cos(th), math.sin(th)
                        O = np.array([[ct, -st], [st, ct]])
                        A = np.array([[1.6, 0.0], [0.0, 0.4]]) @ O
                        Q[2 * j : 2 * j + 2, 2 * (j - 1) : 2 * j] = -A
            Y_svd, sig, Xt_svd = svd(Q)
            X_svd = Xt_svd.T
            # Precompute cell-block distance mask for each h
            cell_idx = np.repeat(np.arange(N_cells), d_ch)
            dist_c = np.abs(cell_idx[:, None] - cell_idx[None, :])
            for hi, hv in enumerate(hs_sh):
                Tv = math.exp(hv)
                t_samp = rng.uniform(0.0, Tv)
                w_f = math.sqrt(Tv)
                f_sig = np.sinc((w_f / math.pi) * sig)
                c_mul = np.cos(t_samp * sig) * f_sig
                s_mul = np.sin(t_samp * sig) * f_sig
                # Diagonal sublattice blocks: X diag(c_mul) X^T and Y diag(c_mul) Y^T
                # Off-diagonal blocks: -i Y diag(s_mul) X^T and its transpose
                B_xx = (X_svd * c_mul[None, :]) @ X_svd.T
                B_yy = (Y_svd * c_mul[None, :]) @ Y_svd.T
                B_yx = (Y_svd * s_mul[None, :]) @ X_svd.T
                W_mat = B_xx * B_xx + B_yy * B_yy + 2.0 * (B_yx * B_yx)
                lo_r, hi_r = 0.1 * lam_sh * hv * hv, lam_sh * hv * hv
                mask = (dist_c >= lo_r) & (dist_c <= hi_r)
                L_val = float(np.sum(W_mat[mask])) / (2.0 * d_ch * N_cells)
                vals[s_i, hi] = (hv * hv) * L_val
        shell_res[kind] = {
            "mean": np.mean(vals, axis=0).tolist(),
            "se": (np.std(vals, axis=0, ddof=1) / math.sqrt(n_samp)).tolist(),
        }

    # 4. 2-channel ballistic counterexample vs critical coupled strip (instantaneous m_1(t))
    ts_bal = np.linspace(0.0, 14.0, 29)
    N_b = 48
    cell_b = np.repeat(np.arange(N_b), 2)
    dist_b = np.abs(cell_b[:, None] - cell_b[None, :])
    bal_m1 = np.zeros((16, len(ts_bal)))
    crit_m1 = np.zeros((16, len(ts_bal)))
    for s_i in range(16):
        # Ballistic channel: D=I, A=diag(exp(X), 0.5)
        Q_b = np.eye(2 * N_b)
        Q_c = np.eye(2 * N_b)
        for j in range(1, N_b):
            xv = rng.uniform(-1.2, 1.2)
            Q_b[2 * j, 2 * (j - 1)] = -math.exp(xv)
            Q_b[2 * j + 1, 2 * (j - 1) + 1] = -0.5
            th = rng.uniform(0.0, 2.0 * math.pi)
            ct, st = math.cos(th), math.sin(th)
            Q_c[2 * j : 2 * j + 2, 2 * (j - 1) : 2 * j] = -np.array([[1.6, 0.0], [0.0, 0.4]]) @ np.array([[ct, -st], [st, ct]])
        for Q_m, out_arr in [(Q_b, bal_m1), (Q_c, crit_m1)]:
            Ym, sm, Xtm = svd(Q_m)
            Xm = Xtm.T
            for ti, tv in enumerate(ts_bal):
                cm = np.cos(tv * sm); smn = np.sin(tv * sm)
                W = ((Xm * cm[None, :]) @ Xm.T) ** 2 + ((Ym * cm[None, :]) @ Ym.T) ** 2 + 2.0 * (((Ym * smn[None, :]) @ Xm.T) ** 2)
                out_arr[s_i, ti] = float(np.sum(dist_b * W)) / (4.0 * N_b)

    return {
        "quad_mom_err": quad_mom_err,
        "hs_mom": hs_mom.tolist(),
        "mom_curves": mom_curves,
        "hs_sh": hs_sh.tolist(),
        "shell_res": shell_res,
        "ts_bal": ts_bal.tolist(),
        "bal_m1_mean": np.mean(bal_m1, axis=0).tolist(),
        "crit_m1_mean": np.mean(crit_m1, axis=0).tolist(),
    }


# ==============================================================================
# PART 4: BINARY TAILS (THM 3), QUENCHED SCALING (THM 4), OPEN VS EXTENDED (THM 8)
# ==============================================================================
def damped_shell_Z_batch(cL, cR, R, eta):
    """Vectorized O(L) inward elimination for batch (B, L) returning Z array of shape (B,)."""
    B, L = cL.shape
    def solve_arm_batch(cs):
        # Compute h_k backward, storing ONLY h[1 : 2*R+1]!
        h_cur = np.full(B, eta, dtype=np.float64)
        hs_keep = np.empty((B, 2 * R), dtype=np.float64)
        for k in range(L - 1, -1, -1):
            ck = cs[:, k]
            h_cur = eta + (ck * ck) / h_cur
            if 1 <= k <= 2 * R:
                hs_keep[:, k - 1] = h_cur
        # Note: h_cur at loop end is h[0]; we need h[1..2R], and if L == 2*R then h[2*R] = eta!
        if L == 2 * R:
            hs_keep[:, 2 * R - 1] = eta
        return hs_keep

    hL = solve_arm_batch(cL)
    hR = solve_arm_batch(cR)
    log_t0 = np.log(eta) - np.log(eta + (cL[:, 0] ** 2) / hL[:, 0] + (cR[:, 0] ** 2) / hR[:, 0])
    lrL = np.log(cL[:, : 2 * R] / hL)
    lrR = np.log(cR[:, : 2 * R] / hR)
    mxL = np.max(log_t0[:, None] + np.cumsum(lrL, axis=1)[:, R - 1 : 2 * R], axis=1)
    mxR = np.max(log_t0[:, None] + np.cumsum(lrR, axis=1)[:, R - 1 : 2 * R], axis=1)
    return -np.maximum(mxL, mxR)


def damped_shell_Z(cL, cR, R, eta):
    return float(damped_shell_Z_batch(cL[None, :], cR[None, :], R, eta)[0])


def check_part4_quenched_and_binary():
    rng = np.random.default_rng(20261226)

    # 1. Cross-check inward elimination vs direct complex linear solve (eta + i H) xi = eta e_0
    max_elim_err = 0.0
    for R_t in (2, 4, 8):
        for _ in range(8):
            cL = rng.choice([0.5, 2.0], size=4 * R_t)
            cR = rng.choice([0.5, 2.0], size=4 * R_t)
            eta_t = math.exp(-math.sqrt(R_t))
            z_elim = damped_shell_Z(cL, cR, R_t, eta_t)
            # Full chain bonds: reversed cL, then cR
            bonds_full = np.concatenate([cL[::-1], cR])
            n_f = len(bonds_full) + 1
            H_f = np.diag(bonds_full, 1) + np.diag(bonds_full, -1)
            rhs = np.zeros(n_f, dtype=np.complex128)
            c0_idx = 4 * R_t
            rhs[c0_idx] = eta_t
            xi = np.linalg.solve(eta_t * np.eye(n_f) + 1j * H_f, rhs)
            dists = np.abs(np.arange(n_f) - c0_idx)
            z_dir = -math.log(float(np.max(np.abs(xi[(dists >= R_t) & (dists <= 2 * R_t)]))))
            max_elim_err = max(max_elim_err, abs(z_elim - z_dir))
    assert max_elim_err < 1e-14, f"Inward elimination err {max_elim_err}"

    # 2. Binary {0.5, 2} band-filtered squared tail u^2 D_R(e^{-itE} 1_{I_u}) at R = u^2 (Thm. 3)
    us_bin = [3, 4, 5, 6, 7, 8, 9]
    bin_tails = {}
    max_logdet_err = 0.0
    for N_c, n_s in [(64, 96), (128, 80), (256, 64)]:
        n_sites = 2 * N_c
        arr = np.zeros((n_s, len(us_bin)))
        # Precompute physical distance matrices per sublattice
        even_p = 2 * np.arange(N_c)
        odd_p = 2 * np.arange(N_c) + 1
        d_ee = np.abs(even_p[:, None] - even_p[None, :])
        d_oo = np.abs(odd_p[:, None] - odd_p[None, :])
        d_eo = np.abs(even_p[:, None] - odd_p[None, :])
        for s_i in range(n_s):
            bonds = rng.choice([0.5, 2.0], size=n_sites - 1)
            # Upper bidiagonal transpose Q^T (N_c x N_c) via QR SVD ('gesvd') for full relative precision!
            QT = np.diag(bonds[0::2]) + np.diag(bonds[1::2], 1)
            u_b, sm, vt_b = svd(QT, lapack_driver="gesvd")
            Ym = vt_b.T
            Xm = u_b
            # Exact log-determinant check (accurate to <1e-12 even for tiny singular values!)
            ld_err = abs(float(np.sum(np.log(sm)) - np.sum(np.log(bonds[0::2]))))
            max_logdet_err = max(max_logdet_err, ld_err)
            for ui, uv in enumerate(us_bin):
                R_u = uv * uv
                if R_u >= n_sites:
                    arr[s_i, ui] = np.nan
                    continue
                sel = (sm > math.exp(-2.0 * uv)) & (sm <= math.exp(-uv))
                if not np.any(sel):
                    arr[s_i, ui] = 0.0
                    continue
                t_u = math.exp(2.0 * uv)
                ss = sm[sel]
                Xs = Xm[:, sel]; Ys = Ym[:, sel]
                cm = np.cos(t_u * ss); sn = np.sin(t_u * ss)
                Bee = (Xs * cm[None, :]) @ Xs.T
                Boo = (Ys * cm[None, :]) @ Ys.T
                Beo = (Xs * sn[None, :]) @ Ys.T
                tot = (
                    float(np.sum((Bee * Bee)[d_ee >= R_u]))
                    + float(np.sum((Boo * Boo)[d_oo >= R_u]))
                    + 2.0 * float(np.sum((Beo * Beo)[d_eo >= R_u]))
                )
                arr[s_i, ui] = (uv * uv) * tot / n_sites
        bin_tails[str(N_c)] = {
            "mean": [None if np.isnan(v) else float(v) for v in np.nanmean(arr, axis=0)],
            "se": [None if np.isnan(v) else float(v) for v in (np.nanstd(arr, axis=0, ddof=1) / math.sqrt(n_s))],
        }
    assert max_logdet_err < 1e-11, f"Log det err {max_logdet_err}"

    # 3. Quenched single-sample damped attenuation sqrt(R) scaling (Thm. 4) & Open-vs-Extended jump (Thm. 8)
    Rs_q = [64, 256, 1024, 2048]
    sig2 = math.log(2.0)
    unif_half = math.sqrt(3.0) * sig2
    quenched = {"binary": {}, "uniform": {}}
    open_vs_ext = {"Rs": Rs_q, "binary_gap": [], "binary_se": [], "unif_gap": [], "unif_se": [],
                   "binary_open": [], "binary_ext": []}
    for R_v in Rs_q:
        eta_q = math.exp(-math.sqrt(R_v))
        eta_a2 = math.exp(-2.0 * math.sqrt(R_v))
        for law in ("binary", "uniform"):
            n_q = 256
            if law == "binary":
                cL = rng.choice([0.5, 2.0], size=(n_q, 4 * R_v))
                cR = rng.choice([0.5, 2.0], size=(n_q, 4 * R_v))
            else:
                cL = np.exp(rng.uniform(-unif_half, unif_half, size=(n_q, 4 * R_v)))
                cR = np.exp(rng.uniform(-unif_half, unif_half, size=(n_q, 4 * R_v)))
            zs = damped_shell_Z_batch(cL, cR, R_v, eta_q)
            quenched[law][str(R_v)] = {
                "med": float(np.median(zs)),
                "p10": float(np.percentile(zs, 10)),
                "p90": float(np.percentile(zs, 90)),
                "mean_scaled": float(np.mean(zs) / math.sqrt(R_v)),
                "se_scaled": float(np.std(zs, ddof=1) / (math.sqrt(n_q) * math.sqrt(R_v))),
            }
        # Paired open (2R) vs extended (14R) hit fractions at a=2, Z_R / sqrt(R) <= 1 (512 pairs per R)
        n_p = 512
        for law in ("binary", "uniform"):
            if law == "binary":
                cL = rng.choice([0.5, 2.0], size=(n_p, 14 * R_v))
                cR = rng.choice([0.5, 2.0], size=(n_p, 14 * R_v))
            else:
                cL = np.exp(rng.uniform(-unif_half, unif_half, size=(n_p, 14 * R_v)))
                cR = np.exp(rng.uniform(-unif_half, unif_half, size=(n_p, 14 * R_v)))
            z_op = damped_shell_Z_batch(cL[:, : 2 * R_v], cR[:, : 2 * R_v], R_v, eta_a2) / math.sqrt(R_v)
            z_ex = damped_shell_Z_batch(cL, cR, R_v, eta_a2) / math.sqrt(R_v)
            hits_op = (z_op <= 1.0).astype(np.float64)
            hits_ex = (z_ex <= 1.0).astype(np.float64)
            diff = hits_op - hits_ex
            gap_m = float(np.mean(diff))
            gap_se = float(np.std(diff, ddof=1) / math.sqrt(n_p))
            if law == "binary":
                open_vs_ext["binary_gap"].append(gap_m)
                open_vs_ext["binary_se"].append(gap_se)
                open_vs_ext["binary_open"].append(float(np.mean(hits_op)))
                open_vs_ext["binary_ext"].append(float(np.mean(hits_ex)))
            else:
                open_vs_ext["unif_gap"].append(gap_m)
                open_vs_ext["unif_se"].append(gap_se)

    # 4. Direct reflected-Brownian Monte Carlo evaluation of Theorem 7 limit gap (a=2, sigma=log 2, Z<=1)
    a_rbm = 2.0
    n_rbm_paths = 30000
    n_rbm_steps = 1500
    rbm_batch = 5000
    sd_rbm = sig2 * math.sqrt(1.0 / n_rbm_steps)
    rbm_diff = np.empty(n_rbm_paths, dtype=np.float64)
    rbm_op_hits = np.empty(n_rbm_paths, dtype=np.float64)
    rbm_in_hits = np.empty(n_rbm_paths, dtype=np.float64)
    for b_idx in range(n_rbm_paths // rbm_batch):
        y_op = np.zeros((rbm_batch, 2), dtype=np.float64)
        y_in = rng.uniform(0.0, a_rbm, size=(rbm_batch, 2))
        K_op = np.zeros((rbm_batch, 2), dtype=np.float64)
        K_in = np.zeros((rbm_batch, 2), dtype=np.float64)
        d_in = np.minimum(y_in, a_rbm - y_in)
        for step in range(2 * n_rbm_steps):
            dW = rng.normal(0.0, sd_rbm, size=(rbm_batch, 2))
            y_op += dW
            lo_op = np.maximum(-y_op, 0.0)
            y_op += lo_op
            hi_op = np.maximum(y_op - a_rbm, 0.0)
            y_op -= hi_op
            y_in += dW
            lo_in = np.maximum(-y_in, 0.0)
            y_in += lo_in
            hi_in = np.maximum(y_in - a_rbm, 0.0)
            y_in -= hi_in
            if step < n_rbm_steps:
                d_in = np.minimum(d_in, np.minimum(y_in, a_rbm - y_in))
            else:
                K_op += lo_op + hi_op
                K_in += lo_in + hi_in
        Z_op = 2.0 * np.max(y_op, axis=1) - np.max(y_op - K_op, axis=1)
        Z_in = 2.0 * np.max(y_in, axis=1) - np.max(y_in - K_in - d_in, axis=1)
        h_op = (Z_op <= 1.0).astype(np.float64)
        h_in = (Z_in <= 1.0).astype(np.float64)
        sl = slice(b_idx * rbm_batch, (b_idx + 1) * rbm_batch)
        rbm_op_hits[sl] = h_op
        rbm_in_hits[sl] = h_in
        rbm_diff[sl] = h_op - h_in
    rbm_limit = {
        "n_paths": n_rbm_paths,
        "steps_per_unit": n_rbm_steps,
        "p_open": float(np.mean(rbm_op_hits)),
        "p_inf": float(np.mean(rbm_in_hits)),
        "gap": float(np.mean(rbm_diff)),
        "se": float(np.std(rbm_diff, ddof=1) / math.sqrt(n_rbm_paths)),
    }

    return {
        "max_elim_err": max_elim_err,
        "max_logdet_err": max_logdet_err,
        "us_bin": us_bin,
        "bin_tails": bin_tails,
        "Rs_q": Rs_q,
        "quenched": quenched,
        "open_vs_ext": open_vs_ext,
        "rbm_limit": rbm_limit,
    }


# ==============================================================================
# PART 5: KONDAKCI ET AL. (2016) PHOTONIC WAVEGUIDE PROTOCOLS
# ==============================================================================
def check_part5_waveguides():
    rng = np.random.default_rng(20261227)
    CZ = 1.1 * 4.9  # 5.39 (Kondakci et al. PRA 94, 021804(R), 2016)

    # Protocol A: 101 guides, central launch guide 50, shell 6 <= |j-50| <= 12 vs dimerization delta
    deltas_A = [0.0, 0.10, 0.20, 0.25, 0.35, 0.45]
    n_A = 512
    idx101 = np.arange(101)
    shell_m = (np.abs(idx101 - 50) >= 6) & (np.abs(idx101 - 50) <= 12)
    par_100 = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(100)])
    protA_mean, protA_se64 = [], []
    for dv in deltas_A:
        ps = np.empty(n_A)
        norm_f = 1.0 / math.sqrt(1.0 + dv * dv)
        for s_i in range(n_A):
            u = rng.uniform(0.5, 1.5, size=100)
            c = u * (1.0 + dv * par_100) * norm_f
            ev, V = eigh_tridiagonal(np.zeros(101), c)
            amp = V @ (np.exp(-1j * CZ * ev) * V[50, :])
            ps[s_i] = 100.0 * float(np.sum(np.abs(amp[shell_m]) ** 2))
        protA_mean.append(float(np.mean(ps)))
        protA_se64.append(float(np.std(ps, ddof=1) / math.sqrt(64.0)))

    # Protocol B: 100 guides (complete cells), exact length-averaged first moment M_1(CZ)
    # (i) Dimerization scan delta in [0, 0.45]; (ii) Binary disorder C(1 +/- a) for a in [0, 0.2, 0.4, 0.6]
    deltas_B = [0.0, 0.15, 0.25, 0.35, 0.45]
    n_B = 192
    par_99 = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(99)])
    protB_dim_mean, protB_dim_se64 = [], []
    for dv in deltas_B:
        vals = np.empty(n_B)
        norm_f = 1.0 / math.sqrt(1.0 + dv * dv)
        for s_i in range(n_B):
            u = rng.uniform(0.5, 1.5, size=99)
            c = u * (1.0 + dv * par_99) * norm_f
            vals[s_i] = exact_moments_1d(c, [CZ])[0][0]
        protB_dim_mean.append(float(np.mean(vals)))
        protB_dim_se64.append(float(np.std(vals, ddof=1) / math.sqrt(64.0)))

    as_bin = [0.0, 0.2, 0.4, 0.6]
    protB_bin_mean, protB_bin_se64 = [], []
    for av in as_bin:
        if av == 0.0:
            v0 = exact_moments_1d(np.ones(99), [CZ])[0][0]
            protB_bin_mean.append(float(v0))
            protB_bin_se64.append(0.0)
        else:
            vals = np.empty(n_B)
            for s_i in range(n_B):
                c = rng.choice([1.0 - av, 1.0 + av], size=99)
                vals[s_i] = exact_moments_1d(c, [CZ])[0][0]
            protB_bin_mean.append(float(np.mean(vals)))
            protB_bin_se64.append(float(np.std(vals, ddof=1) / math.sqrt(64.0)))

    # Protocol C: Paired nested open-boundary arrays (4R+1 vs 8R+1, R=2,3,4), couplings 0.4, 1.6 (0.44, 1.76 cm^-1)
    Rs_C = [2, 3, 4]
    n_C = 1024
    protC = {}
    for Rv in Rs_C:
        diffs = np.empty(n_C)
        p_sh = np.empty(n_C)
        p_lg = np.empty(n_C)
        for s_i in range(n_C):
            cL = rng.choice([0.4, 1.6], size=4 * Rv)
            cR = rng.choice([0.4, 1.6], size=4 * Rv)
            # Short array: 4R+1 guides, center 2R
            b_s = np.concatenate([cL[: 2 * Rv][::-1], cR[: 2 * Rv]])
            ev_s, V_s = eigh_tridiagonal(np.zeros(4 * Rv + 1), b_s)
            amp_s = V_s @ (np.exp(-1j * CZ * ev_s) * V_s[2 * Rv, :])
            ds_s = np.abs(np.arange(4 * Rv + 1) - 2 * Rv)
            ps_val = 100.0 * float(np.sum(np.abs(amp_s[(ds_s >= Rv) & (ds_s <= 2 * Rv)]) ** 2))
            # Long array: 8R+1 guides, center 4R
            b_l = np.concatenate([cL[::-1], cR])
            ev_l, V_l = eigh_tridiagonal(np.zeros(8 * Rv + 1), b_l)
            amp_l = V_l @ (np.exp(-1j * CZ * ev_l) * V_l[4 * Rv, :])
            ds_l = np.abs(np.arange(8 * Rv + 1) - 4 * Rv)
            pl_val = 100.0 * float(np.sum(np.abs(amp_l[(ds_l >= Rv) & (ds_l <= 2 * Rv)]) ** 2))
            p_sh[s_i] = ps_val; p_lg[s_i] = pl_val; diffs[s_i] = ps_val - pl_val
        protC[str(Rv)] = {
            "short_pct": round(float(np.mean(p_sh)), 3),
            "long_pct": round(float(np.mean(p_lg)), 3),
            "diff_pct": round(float(np.mean(diffs)), 3),
            "se64_pct": round(float(np.std(diffs, ddof=1) / math.sqrt(64.0)), 3),
        }

    # Protocol D: Exact 9-guide two-damping-rate parity switch (all 256 nominal words, T=5.39)
    etas_D = np.linspace(0.2, 2.2, 51)
    max_mod_D = np.zeros_like(etas_D)
    hit_425_D = np.zeros_like(etas_D)
    hit_415_D = np.zeros_like(etas_D)
    hit_435_D = np.zeros_like(etas_D)
    # Pre-diagonalize all 256 9-guide chains (instant!)
    eigs_9, wL_9, wR_9 = [], [], []
    for mask in range(256):
        b9 = np.array([0.4 if ((mask >> i) & 1) == 0 else 1.6 for i in range(8)])
        ev, V = eigh_tridiagonal(np.zeros(9), b9)
        eigs_9.append(ev)
        wL_9.append(V[3, :] * V[4, :])
        wR_9.append(V[5, :] * V[4, :])
    eigs_9 = np.array(eigs_9)  # (256, 9)
    wL_9 = np.array(wL_9)
    wR_9 = np.array(wR_9)
    for ei, et in enumerate(etas_D):
        # Finite-scan multiplier: eta * (1 - exp(-(eta + i E) T)) / (eta + i E)
        z_den = et + 1j * eigs_9
        mul = et * (1.0 - np.exp(-z_den * CZ)) / z_den
        mL = np.abs(np.sum(wL_9 * mul, axis=1))
        mR = np.abs(np.sum(wR_9 * mul, axis=1))
        mx = np.maximum(mL, mR)
        max_mod_D[ei] = float(np.max(mx))
        hit_425_D[ei] = float(np.mean(mx >= 0.425))
        hit_415_D[ei] = float(np.mean(mx >= 0.415))
        hit_435_D[ei] = float(np.mean(mx >= 0.435))
    idx_08 = int(np.argmin(np.abs(etas_D - 0.8)))
    idx_16 = int(np.argmin(np.abs(etas_D - 1.6)))
    assert abs(max_mod_D[idx_08] - 0.39061) < 1e-4
    assert abs(max_mod_D[idx_16] - 0.48427) < 1e-4
    assert hit_425_D[idx_08] == 0.0 and abs(hit_425_D[idx_16] - 0.25) < 1e-12

    return {
        "protA": {"deltas": deltas_A, "mean": protA_mean, "se64": protA_se64},
        "protB": {
            "deltas": deltas_B, "dim_mean": protB_dim_mean, "dim_se64": protB_dim_se64,
            "as_bin": as_bin, "bin_mean": protB_bin_mean, "bin_se64": protB_bin_se64,
        },
        "protC": protC,
        "protD": {
            "etas": etas_D.tolist(), "max_mod": max_mod_D.tolist(),
            "hit_425": hit_425_D.tolist(), "hit_415": hit_415_D.tolist(), "hit_435": hit_435_D.tolist(),
            "max_08": round(float(max_mod_D[idx_08]), 5), "max_16": round(float(max_mod_D[idx_16]), 5),
            "hit_08": float(hit_425_D[idx_08]), "hit_16": float(hit_425_D[idx_16]),
        },
    }


# ==============================================================================
# PART 6: GENERATE ALL 6 LARGE-FONT PURE-BLACK-TEXT VECTOR PDF FIGURES
# ==============================================================================
def make_figures(p1, p3, p4, p5):
    # --- FIG 1: Coupled-Strip Shell Weight (Thm 1) & Unfiltered Moments (Thm 2) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35), gridspec_kw={"wspace": 0.30})
    hs_s = p3["hs_sh"]
    sc = p3["shell_res"]["scalar_N128"]
    st = p3["shell_res"]["strip2_N64"]
    ax1.errorbar(hs_s, sc["mean"], yerr=sc["se"], color=C_BLUE, lw=1.8, marker="o", ms=4.5, capsize=2.8, label=r"Scalar chain ($d=1, N=128$)")
    ax1.errorbar(hs_s, st["mean"], yerr=st["se"], color=C_VERM, lw=1.8, ls="--", marker="s", ms=4.4, capsize=2.8, label=r"Coupled strip ($d=2, N=64$)")
    ax1.set_xlim(3.5, 12.6)
    ax1.set_ylim(0.0, 1.55)
    ax1.set_xlabel(r"Log time horizon $h = \log T$")
    ax1.set_ylabel(r"Scaled shell weight $h^2 L_V(\mathbf{1}_{J_h}; T)$")
    ax1.set_title(r"(a) Coherent shell order (Thm. 1)")
    ax1.grid(True, ls=":", alpha=0.45, color="#888888")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="black", fontsize=7.3)

    hs_m = p3["hs_mom"]
    for key, col, ls, mk, lbl in [
        ("N32_crit", C_SKY, ":", "^", r"$N=32$ ($\mu=0$)"),
        ("N64_crit", C_GREEN, "--", "s", r"$N=64$ ($\mu=0$)"),
        ("N96_crit", C_BLUE, "-", "o", r"$N=96$ ($\mu=0$)"),
        ("N96_det", C_VERM, "-.", "d", r"$N=96$ ($\mu=-0.20$)"),
    ]:
        mc = p3["mom_curves"][key]
        ax2.errorbar(hs_m, mc["m1_mean"], yerr=mc["m1_se"], color=col, lw=1.6, ls=ls, marker=mk, ms=4.0, capsize=2.3, label=lbl)
    ax2.set_xscale("log")
    ax2.set_xlim(0.85, 72.0)
    ax2.set_ylim(0.8, 4.45)
    ax2.set_xlabel(r"Log time horizon $h = \log T$")
    ax2.set_ylabel(r"First physical moment $M_1(T)$")
    ax2.set_title(r"(b) Marginal $\log\log T$ growth (Thm. 2)")
    ax2.grid(True, which="both", ls=":", alpha=0.40, color="#888888")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="black", fontsize=7.2)
    save_fig(fig, "fig1_strip_transport_and_moments")

    # --- FIG 2: Binary Band Tails (Thm 3) & 2-Channel Ballistic Counterexample ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35), gridspec_kw={"wspace": 0.30})
    us = p4["us_bin"]
    for N_k, col, mk in [("64", C_VERM, "^"), ("128", C_GREEN, "s"), ("256", C_BLUE, "o")]:
        bt = p4["bin_tails"][N_k]
        xs_u = [u for u, v in zip(us, bt["mean"]) if v is not None]
        ys_u = [v for v in bt["mean"] if v is not None]
        es_u = [e for v, e in zip(bt["mean"], bt["se"]) if v is not None]
        ax1.errorbar(xs_u, ys_u, yerr=es_u, color=col, lw=1.7, marker=mk, ms=4.3, capsize=2.5, label=rf"$N={N_k}$ cells")
    ax1.set_xlim(2.6, 9.4)
    ax1.set_ylim(0.0, 0.24)
    ax1.set_xlabel(r"Log-energy band scale $u$ ($R = u^2$)")
    ax1.set_ylabel(r"Scaled tail $u^2 D_R(e^{-itE}\mathbf{1}_{I_u})$")
    ax1.set_title(r"(a) Binary $\{0.5, 2\}$ band tail (Thm. 3)")
    ax1.grid(True, ls=":", alpha=0.45, color="#888888")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="black", fontsize=7.4)

    ts_b = p3["ts_bal"]
    ax2.plot(ts_b, p3["bal_m1_mean"], color=C_VERM, lw=1.9, marker="o", ms=3.5, label=r"Diagonal $A=\mathrm{diag}(e^X, 0.5)$")
    ax2.plot(ts_b, p3["crit_m1_mean"], color=C_BLUE, lw=1.9, ls="--", marker="s", ms=3.5, label=r"Coupled $A=0.4\,\mathrm{diag}(4,1)O$")
    ax2.set_xlim(0.0, 14.5)
    ax2.set_ylim(0.0, 4.4)
    ax2.set_xlabel(r"Evolution time $t$")
    ax2.set_ylabel(r"Instantaneous cell moment $m_1(t)$")
    ax2.set_title(r"(b) Ballistic channel obstruction (Sec. 3)")
    ax2.grid(True, ls=":", alpha=0.45, color="#888888")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="black", fontsize=7.2)
    save_fig(fig, "fig2_binary_tails_and_ballistic")

    # --- FIG 3: Quenched Single-Sample sqrt(R) Attenuation (Thm 4) & Open-vs-Ext Jump (Thm 8) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35), gridspec_kw={"wspace": 0.32})
    Rs_q = np.array(p4["Rs_q"], dtype=np.float64)
    for law, col, mk, lbl, shift in [("binary", C_BLUE, "o", r"Binary $\{0.5, 2\}$", 0.96), ("uniform", C_VERM, "s", r"Uniform log (matched $\sigma$)", 1.04)]:
        med = [p4["quenched"][law][str(int(r))]["med"] for r in Rs_q]
        p10 = [p4["quenched"][law][str(int(r))]["p10"] for r in Rs_q]
        p90 = [p4["quenched"][law][str(int(r))]["p90"] for r in Rs_q]
        ax1.errorbar(Rs_q * shift, med, yerr=[np.array(med) - np.array(p10), np.array(p90) - np.array(med)],
                     color=col, lw=1.7, marker=mk, ms=4.5, capsize=3.0, label=lbl)
    r_ref = np.geomspace(50.0, 2600.0, 50)
    ax1.plot(r_ref, 1.05 * np.sqrt(r_ref), color=C_BLACK, lw=1.2, ls=":", label=r"Reference $1.05\sqrt{R}$")
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlim(45.0, 2800.0); ax1.set_ylim(3.5, 160.0)
    ax1.set_xlabel(r"Shell inner radius $R$")
    ax1.set_ylabel("Unscaled $\\tilde{Z}_R = \\sqrt{R}\\,Z_R$ (10\u201390%)")
    ax1.set_title(r"(a) Single-sample $\sqrt{R}$ law (Thm. 4)")
    ax1.grid(True, which="both", ls=":", alpha=0.40, color="#888888")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="black", fontsize=7.2)

    ove = p4["open_vs_ext"]
    rbm_gap = p4["rbm_limit"]["gap"]
    Rs_o = np.array(ove["Rs"], dtype=np.float64)
    ax2.errorbar(Rs_o * 0.96, ove["binary_gap"], yerr=ove["binary_se"], color=C_BLUE, lw=1.8, marker="o", ms=4.5, capsize=3.0, label=r"Binary open$-$ext gap")
    ax2.errorbar(Rs_o * 1.04, ove["unif_gap"], yerr=ove["unif_se"], color=C_VERM, lw=1.8, ls="--", marker="s", ms=4.4, capsize=3.0, label=r"Uniform open$-$ext gap")
    ax2.axhline(rbm_gap, color=C_BLACK, lw=1.2, ls=":", label=rf"Thm. 7 RBM MC ({rbm_gap:.3f})")
    ax2.set_xscale("log")
    ax2.set_xlim(45.0, 2800.0); ax2.set_ylim(0.08, 0.36)
    ax2.set_xlabel(r"Shell inner radius $R$ ($a=2, Z_R \leq 1$)")
    ax2.set_ylabel(r"Paired hit-fraction gap $\Delta \mathrm{Pr}$")
    ax2.set_title(r"(b) Open-end reflection jump (Thm. 7)")
    ax2.grid(True, which="both", ls=":", alpha=0.40, color="#888888")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="black", fontsize=7.2)
    save_fig(fig, "fig3_quenched_attenuation_scaling")

    # --- FIG 4: Exact ARB Cubic Lower-Tail Coefficients & TV Convergence (Thm 8) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35), gridspec_kw={"wspace": 0.32})
    ax1.semilogy(p1["a_rat_grid"], p1["c_op_curve"], color=C_BLUE, lw=2.0, label=r"Open at $2R$: $\sigma^3 C_{\mathrm{open}}$")
    ax1.semilogy(p1["a_rat_grid"], p1["c_in_curve"], color=C_VERM, lw=2.0, ls="--", label=r"Infinite chain: $\sigma^3 C_{\infty}$")
    sig_ln2 = math.log(2.0)
    a_mk = 2.0 / sig_ln2
    ax1.scatter([a_mk, a_mk], [p1["C_open_a2_log2"] * (sig_ln2 ** 3), p1["C_inf_a2_log2"] * (sig_ln2 ** 3)], color=C_BLACK, s=30, zorder=5, label=r"$a=2, \sigma=\log 2$")
    ax1.set_xlim(0.8, 5.0); ax1.set_ylim(8e-3, 1.5)
    ax1.set_xlabel(r"Scaled damping ratio $a / \sigma$")
    ax1.set_ylabel(r"Rescaled cubic tail $\sigma^3 C$")
    ax1.set_title(r"(a) Exact cubic tail $C_{\mathrm{open}} > C_{\infty}$ (Thm. 7)")
    ax1.grid(True, which="both", ls=":", alpha=0.40, color="#888888")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="black", fontsize=7.2)

    ax2.semilogy(p1["s_grid"], p1["tv_curve"], color=C_GREEN, lw=2.0, label=r"TV bound $2\sum e^{-\lambda n^2 s}$ (Thm. 7)")
    ax2.axvline(12.0, color=C_BLACK, lw=1.0, ls=":")
    ax2.scatter([12.0], [p1["tv_bound_s12"]], color=C_VERM, s=36, zorder=5, label=rf"$s=12$: {p1['tv_bound_s12']:.5f}")
    ax2.set_xlim(0.0, 14.2); ax2.set_ylim(1e-4, 2.5)
    ax2.set_xlabel(r"Extra arm extension $s$ (length $2R + sR$)")
    ax2.set_ylabel(r"Total-variation distance bound")
    ax2.set_title(r"(b) Exponential crossover to $C_{\infty}$ ($a=2$)")
    ax2.grid(True, which="both", ls=":", alpha=0.40, color="#888888")
    ax2.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="black", fontsize=7.3)
    save_fig(fig, "fig4_reflected_law_and_cubic_tail")

    # --- FIG 5: Kondakci-Geometry 101-/100-Waveguide Protocols ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35), gridspec_kw={"wspace": 0.30})
    pa = p5["protA"]
    ax1.errorbar(pa["deltas"], pa["mean"], yerr=pa["se64"], color=C_BLUE, lw=1.9, marker="o", ms=5.0, capsize=3.2, label=r"Shell $6 \leq |j-50| \leq 12$ ($64$ arrays)")
    ax1.set_xlim(-0.03, 0.48); ax1.set_ylim(0.0, 44.0)
    ax1.set_xlabel(r"Dimerization contrast $\delta$")
    ax1.set_ylabel(r"Output shell power $100 P$ (%)")
    ax1.set_title(r"(a) 101-guide crossover ($CZ = 5.39$)")
    ax1.grid(True, ls=":", alpha=0.45, color="#888888")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="black", fontsize=7.3)

    pb = p5["protB"]
    ax2.errorbar(pb["deltas"], pb["dim_mean"], yerr=pb["dim_se64"], color=C_VERM, lw=1.9, marker="s", ms=4.8, capsize=3.0, label=r"Uniform + dimerization ($\delta$)")
    ax2.errorbar(pb["as_bin"], pb["bin_mean"], yerr=pb["bin_se64"], color=C_GREEN, lw=1.9, ls="--", marker="^", ms=5.0, capsize=3.0, label=r"Binary $C(1\pm a)$ (unbiased)")
    ax2.set_xlim(-0.04, 0.65); ax2.set_ylim(1.1, 3.65)
    ax2.set_xlabel(r"Dimerization $\delta$ or binary contrast $a$")
    ax2.set_ylabel(r"Length-averaged moment $M_1(4.9\;\mathrm{cm})$")
    ax2.set_title(r"(b) 100-guide direct $M_1$ ($64$ arrays)")
    ax2.grid(True, ls=":", alpha=0.45, color="#888888")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="black", fontsize=7.2)
    save_fig(fig, "fig5_waveguide_dimerization_moments")

    # --- FIG 6: Paired Nested Open Boundary & 9-Guide Two-Damping Parity Probe ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35), gridspec_kw={"wspace": 0.30})
    rs_c = [2, 3, 4]
    diffs_c = [p5["protC"][str(r)]["diff_pct"] for r in rs_c]
    ses_c = [p5["protC"][str(r)]["se64_pct"] for r in rs_c]
    ax1.bar(rs_c, diffs_c, width=0.52, color=C_BLUE, alpha=0.82, edgecolor="black", yerr=ses_c, capsize=4.0, label=r"Short ($4R+1$) $-$ Long ($8R+1$)")
    ax1.axhline(0.0, color=C_BLACK, lw=0.9)
    ax1.set_xticks(rs_c); ax1.set_xticklabels([r"$R=2$", r"$R=3$", r"$R=4$"])
    ax1.set_ylim(-0.5, 11.8)
    ax1.set_xlabel(r"Paired nested array geometry")
    ax1.set_ylabel(r"Paired shell-power jump $\Delta(100 P)$ (%)")
    ax1.set_title(r"(a) Paired open-end reflection ($64$ pairs)")
    ax1.grid(True, axis="y", ls=":", alpha=0.45, color="#888888")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="black", fontsize=7.3)

    pd = p5["protD"]
    etas_d = pd["etas"]
    ax2.fill_between(etas_d, pd["hit_435"], pd["hit_415"], color=C_SKY, alpha=0.35, label="Threshold band 0.415\u20130.435")
    ax2.plot(etas_d, pd["hit_425"], color=C_VERM, lw=2.0, label=r"Hit fraction ($\geq 0.425$, all $256$ words)")
    ax2.scatter([0.8, 1.6], [pd["hit_08"], pd["hit_16"]], color=C_BLACK, s=34, zorder=5)
    ax2.annotate(r"$\eta=0.8$: $0\%$", xy=(0.8, 0.0), xytext=(0.45, 0.09), arrowprops=dict(arrowstyle="->", color="black", lw=0.9), fontsize=7.4, color="black")
    ax2.annotate(r"$\eta=1.6$: $25\%$", xy=(1.6, 0.25), xytext=(1.62, 0.14), arrowprops=dict(arrowstyle="->", color="black", lw=0.9), fontsize=7.4, color="black")
    ax2.set_xlim(0.2, 2.2); ax2.set_ylim(-0.02, 0.36)
    ax2.set_xlabel(r"Coherent damping rate $\eta$ (units of $C$)")
    ax2.set_ylabel(r"Neighbor hit fraction")
    ax2.set_title(r"(b) 9-guide parity switch ($T = 5.39$)")
    ax2.grid(True, ls=":", alpha=0.45, color="#888888")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="black", fontsize=7.1)
    save_fig(fig, "fig6_paired_boundary_and_parity_probe")


def main():
    t0 = time.time()
    print("=== [1] 50-Digit ARB Certificates (Strip Calibration & Cubic Tail Coeffs) ===")
    p1 = check_part1_arb()
    print(f"  2-channel cal err={p1['two_channel_cal_err']:.2e}; C_open(2,log2)={p1['C_open_a2_log2']}, C_inf={p1['C_inf_a2_log2']} (ratio={p1['ratio_open_inf']}); quad err={p1['quad_crosscheck_err']:.2e}; TV(s=12)={p1['tv_bound_s12']}")

    print("=== [2] Exact Rational (Fraction) Transfer & Parity Audits ===")
    p2 = check_part2_rational()
    print(f"  Transfer splits PASSED: {p2['transfer_splits_passed']}; Parity+Parseval words PASSED: {p2['parity_parseval_words_passed']}")

    print("=== [3] Exact Spectral Moments, Coupled Strip & Ballistic Counterexample ===")
    p3 = check_part3_transport()
    print(f"  Spectral vs 96-node quadrature err={p3['quad_mom_err']:.2e}; N96 h=60 M1_crit={p3['mom_curves']['N96_crit']['m1_mean'][-1]:.3f}, M1_det={p3['mom_curves']['N96_det']['m1_mean'][-1]:.3f}; bal(t=14)={p3['bal_m1_mean'][-1]:.3f} vs crit={p3['crit_m1_mean'][-1]:.3f}")

    print("=== [4] Binary Band Tails, Quenched sqrt(R) Scaling & Open-vs-Extended Jump ===")
    p4 = check_part4_quenched_and_binary()
    print(f"  Elim err={p4['max_elim_err']:.2e}, logdet err={p4['max_logdet_err']:.2e}; R=2048 binary open-ext gap={p4['open_vs_ext']['binary_gap'][-1]:.4f}+/-{p4['open_vs_ext']['binary_se'][-1]:.4f}, unif={p4['open_vs_ext']['unif_gap'][-1]:.4f}+/-{p4['open_vs_ext']['unif_se'][-1]:.4f}")

    print("=== [5] Kondakci et al. (2016) Photonic Waveguide Protocols ===")
    p5 = check_part5_waveguides()
    print(f"  101-guide delta=0/0.25/0.45: {p5['protA']['mean'][0]:.2f}% / {p5['protA']['mean'][3]:.2f}% / {p5['protA']['mean'][5]:.2f}%")
    print(f"  100-guide M1 delta=0/0.25/0.45: {p5['protB']['dim_mean'][0]:.3f} / {p5['protB']['dim_mean'][2]:.3f} / {p5['protB']['dim_mean'][4]:.3f}; bin a=0/0.2/0.4/0.6: {[round(x,3) for x in p5['protB']['bin_mean']]}")
    print(f"  Paired boundary R=2/3/4 jumps: {[p5['protC'][str(r)]['diff_pct'] for r in (2,3,4)]}%; 9-guide max(0.8)={p5['protD']['max_08']}, max(1.6)={p5['protD']['max_16']}")

    print("=== [6] Generating 6 Publication Vector PDF Figures ===")
    make_figures(p1, p3, p4, p5)

    elapsed = round(time.time() - t0, 2)
    summary = {
        "arb_certificates": {k: v for k, v in p1.items() if not isinstance(v, list)},
        "rational_audits": p2,
        "transport": {
            "quad_mom_err": p3["quad_mom_err"],
            "N96_h60_M1_crit": round(p3["mom_curves"]["N96_crit"]["m1_mean"][-1], 4),
            "N96_h60_M1_det": round(p3["mom_curves"]["N96_det"]["m1_mean"][-1], 4),
            "N96_h60_M2_crit": round(p3["mom_curves"]["N96_crit"]["m2_mean"][-1], 3),
            "N96_h60_M2_det": round(p3["mom_curves"]["N96_det"]["m2_mean"][-1], 3),
            "scalar_shell_h4_h12": [round(p3["shell_res"]["scalar_N128"]["mean"][0], 4), round(p3["shell_res"]["scalar_N128"]["mean"][-1], 4)],
            "strip2_shell_h4_h12": [round(p3["shell_res"]["strip2_N64"]["mean"][0], 4), round(p3["shell_res"]["strip2_N64"]["mean"][-1], 4)],
            "bal_t14_vs_crit": [round(p3["bal_m1_mean"][-1], 4), round(p3["crit_m1_mean"][-1], 4)],
        },
        "quenched_and_binary": {
            "max_elim_err": p4["max_elim_err"],
            "max_logdet_err": p4["max_logdet_err"],
            "R2048_binary_med_Z": round(p4["quenched"]["binary"]["2048"]["med"], 3),
            "R2048_unif_med_Z": round(p4["quenched"]["uniform"]["2048"]["med"], 3),
            "R2048_binary_gap": round(p4["open_vs_ext"]["binary_gap"][-1], 4),
            "R2048_unif_gap": round(p4["open_vs_ext"]["unif_gap"][-1], 4),
            "rbm_limit": p4["rbm_limit"],
        },
        "waveguide_protocols": {
            "protA_delta_0_025_045": [round(p5["protA"]["mean"][0], 2), round(p5["protA"]["mean"][3], 2), round(p5["protA"]["mean"][5], 2)],
            "protB_dim_0_025_045": [round(p5["protB"]["dim_mean"][0], 3), round(p5["protB"]["dim_mean"][2], 3), round(p5["protB"]["dim_mean"][4], 3)],
            "protB_bin_0_02_04_06": [round(x, 3) for x in p5["protB"]["bin_mean"]],
            "protC": p5["protC"],
            "protD_summary": {k: p5["protD"][k] for k in ("max_08", "max_16", "hit_08", "hit_16")},
        },
        "elapsed_seconds": elapsed,
    }
    out_j = os.path.join(DATA_DIR, "verification_summary.json")
    with open(out_j, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nALL L05 VERIFICATION CHECKS & 6 VECTOR FIGURES PASSED in {elapsed:.2f}s!")


if __name__ == "__main__":
    main()
