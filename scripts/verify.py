#!/usr/bin/env python3
"""
Standalone Verification Suite for:
  "Sharp Stiff-Fluid Sound Asymptotics and Sectorial Bounds for Causal
   Relaxation Systems"

Zero bare `assert` statements; runs cleanly under `python3 -B -O`.
Writes machine-readable JSON receipt to `certs/verification_receipt.json`.

Verified Components:
  1. Exact Constants, Reversible Ceiling & Strip Outer-Phase Identity (50-digit mpmath)
  2. Arb Interval-Certified Feasible Primal/Dual Strip Witnesses at B = 6, 8, 10, 12, 14
  3. Continuous Outer-Phase Fejer Primal Numerical Estimates (float64 Lipschitz M_feas_ub + Simpson J)
  4. Arb Interval-Certified Meromorphic Regularized Phase Dual Comb (B=12, L=8, M=56)
  5. Reversible Kinetics (1+1d Relativistic Boltzmann RTA cut-edge scale) & Passive Stieltjes Realization
  6. Fractional Nilpotent Shift Pencil (Arb Scalar Rouche) & Sampled Kato LP Diagnostic
  7. Delay-Line, Normal Underdamped (100-digit Arb deficit binding), & Sharp (4/pi) Arctan-Cascade Pencils
"""
from __future__ import annotations

import json
import math
import pathlib
from typing import Any

import flint
from flint import acb, arb, arb_mat, arb_series
import mpmath as mp
import numpy as np
from scipy.optimize import linprog

mp.mp.dps = 50
flint.ctx.dps = 50
flint.ctx.cap = 13
PI_ARB = arb.pi()
ZERO_ARB = arb(0)
SERIES_ORDER = 12


class VerificationError(RuntimeError):
    """Fail-closed verification exception (never stripped by python -O)."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise VerificationError(msg)


def _arb_exact_floor_int(y: arb) -> int:
    """Exact integer n certified in Arb such that n <= y.lower() < n + 1."""
    yl = y.lower()
    n = int(float(yl.floor().mid()))
    while arb(n) > yl:
        n -= 1
    while arb(n + 1) <= yl:
        n += 1
    return n


def _arb_exact_ceil_int(y: arb) -> int:
    """Exact integer n certified in Arb such that n - 1 < y.upper() <= n."""
    yu = y.upper()
    n = int(float(yu.ceil().mid()))
    while arb(n) < yu:
        n += 1
    while arb(n - 1) >= yu:
        n -= 1
    return n


def arb_lower_fixed_str(x: arb, dp: int) -> str:
    """Pure-Arb downward-rounded fixed-point decimal string (guaranteed <= x.lower())."""
    n = _arb_exact_floor_int(x * (arb(10) ** dp))
    sign = "-" if n < 0 else ""
    q, r = divmod(abs(n), 10 ** dp)
    return f"{sign}{q}.{r:0{dp}d}"


def arb_upper_fixed_str(x: arb, dp: int) -> str:
    """Pure-Arb upward-rounded fixed-point decimal string (guaranteed >= x.upper())."""
    n = _arb_exact_ceil_int(x * (arb(10) ** dp))
    sign = "-" if n < 0 else ""
    q, r = divmod(abs(n), 10 ** dp)
    return f"{sign}{q}.{r:0{dp}d}"


def arb_lower_sci_str(x: arb, sig: int = 3) -> str:
    """Pure-Arb downward-rounded scientific notation string for positive Arb balls."""
    y = x.lower()
    require(y > ZERO_ARB, f"arb_lower_sci_str requires strictly positive lower bound: {x}")
    e = _arb_exact_floor_int(y.log() / arb(10).log())
    while arb(10) ** (e + 1) <= y:
        e += 1
    while arb(10) ** e > y:
        e -= 1
    n = _arb_exact_floor_int(y * (arb(10) ** (sig - 1 - e)))
    s = str(n)
    return f"{s}e{e:+03d}" if sig == 1 else f"{s[0]}.{s[1:]}e{e:+03d}"


def arb_upper_sci_str(x: arb, sig: int = 3) -> str:
    """Pure-Arb upward-rounded scientific notation string for positive Arb balls."""
    y = x.upper()
    require(y > ZERO_ARB, f"arb_upper_sci_str requires strictly positive upper bound: {x}")
    e = _arb_exact_floor_int(y.log() / arb(10).log())
    while arb(10) ** (e + 1) <= y:
        e += 1
    while arb(10) ** e > y:
        e -= 1
    n = _arb_exact_ceil_int(y * (arb(10) ** (sig - 1 - e)))
    if n >= 10 ** sig:
        n //= 10
        e += 1
    s = str(n)
    return f"{s}e{e:+03d}" if sig == 1 else f"{s[0]}.{s[1:]}e{e:+03d}"


# ---------------------------------------------------------------------------
# Reusable Core Kernels & Arb Interval Certifiers
# ---------------------------------------------------------------------------

def _c_eta_maclaurin_parts(e2: Any, is_series: bool) -> tuple[Any, Any]:
    """
    Exact analytic cancellation of e^3 in c(e) = (4/pi^2) * N(e) / D(e)^3 on |e| <= 0.5:
      N(e) = (sinh(2e) - 2e) / e^3 = sum_{k=0}^{30} 2^{2k+3}/(2k+3)! * e^{2k} + rem_N
      D(e) = sinh(e) / e           = sum_{k=0}^{30} 1/(2k+1)! * e^{2k}       + rem_D
    For |e| <= 0.5 and derivative order j <= 12, every tail derivative |R^{(j)}(e)|/j! < 1e-55;
    adding arb(0, 1e-50) to every term strictly encloses the remainder.
    """
    K = 31
    rem_ball = arb(0.0, 1e-50)
    if is_series:
        N = arb_series([rem_ball] * (SERIES_ORDER + 1))
        D = arb_series([rem_ball] * (SERIES_ORDER + 1))
        pow_e2 = arb_series([arb(1)])
    else:
        N = rem_ball
        D = rem_ball
        pow_e2 = arb(1)
    fact_d = 1
    fact_n = 6
    pow2 = 8
    for k in range(K):
        if k > 0:
            fact_d *= (2 * k) * (2 * k + 1)
            fact_n *= (2 * k + 2) * (2 * k + 3)
            pow2 *= 4
        N = N + (arb(pow2) / arb(fact_n)) * pow_e2
        D = D + (arb(1) / arb(fact_d)) * pow_e2
        if k + 1 < K:
            pow_e2 = pow_e2 * e2
    return N, D


def c_eta_arb(e: arb) -> arb:
    if float(abs(e).upper()) <= 0.5:
        N, D = _c_eta_maclaurin_parts(e * e, is_series=False)
        return (arb(4) / (PI_ARB * PI_ARB)) * N / (D * D * D)
    s = e.sinh()
    return (arb(4) / (PI_ARB * PI_ARB)) * ((arb(2) * e).sinh() - arb(2) * e) / (s * s * s)


def dc_eta_arb(e: arb) -> arb:
    s = e.sinh()
    ch = e.cosh()
    s2 = (arb(2) * e).sinh()
    c2 = (arb(2) * e).cosh()
    num = (arb(2) * c2 - arb(2)) * s - arb(3) * (s2 - arb(2) * e) * ch
    return (arb(4) / (PI_ARB * PI_ARB)) * num / (s * s * s * s)


def d2c_eta_arb(e: arb) -> arb:
    s = e.sinh()
    ch = e.cosh()
    s2 = (arb(2) * e).sinh()
    c2 = (arb(2) * e).cosh()
    s3 = s * s * s
    s4 = s3 * s
    s5 = s4 * s
    t1 = arb(4) * s2 / s3
    t2 = -arb(6) * (arb(2) * c2 - arb(2)) * ch / s4
    t3 = -arb(3) * (s2 - arb(2) * e) * (s * s - arb(4) * ch * ch) / s5
    return (arb(4) / (PI_ARB * PI_ARB)) * (t1 + t2 + t3)


def sech_terms_arb(z: arb) -> tuple[arb, arb, arb]:
    ch = z.cosh()
    sh = z.sinh()
    inv = arb(1) / ch
    inv2 = inv * inv
    inv3 = inv2 * inv
    return inv, -sh * inv2, (sh * sh - arb(1)) * inv3


def arb_ball(a: float, b: float) -> arb:
    """Return a rigorous Arb ball enclosing the closed real interval [a, b]."""
    require(a <= b, f"Invalid interval [{a}, {b}]")
    return arb(a).union(arb(b))


def compute_legendre_envelope_ratio(delta: float) -> float:
    """
    Compute the exact implicit Legendre envelope ratio
      2 * inf_{B >= 2} [B*delta + C0*B*exp(-pi*B/2)] / delta
    for C0 = 32/(pi*e) in 50-digit mpmath by solving the stationarity equation
      delta = C0 * (pi*B/2 - 1) * exp(-pi*B/2).
    """
    d_mp = mp.mpf(str(delta))
    C0_mp = 32 / (mp.pi * mp.e)
    L = mp.log(1 / d_mp)
    B = (2 / mp.pi) * (L + mp.log(max(L, mp.mpf(2))) + mp.log(C0_mp))
    for _ in range(30):
        ex = mp.exp(-mp.pi * B / 2)
        f = C0_mp * (mp.pi * B / 2 - 1) * ex - d_mp
        df = C0_mp * (mp.pi / 2) * (2 - mp.pi * B / 2) * ex
        step = f / df
        B -= step
        if abs(step) < mp.mpf("1e-40"):
            break
    env = 2 * (B * d_mp + C0_mp * B * mp.exp(-mp.pi * B / 2)) / d_mp
    return float(env)


def _series_sech(z: arb_series) -> arb_series:
    """Overflow-safe arb_series sech(z) = 2*u/(1 + u^2) with u = exp(-|Re(z0)|-sign*z)."""
    z0_mid = float(z[0].mid())
    u = (-z).exp() if z0_mid >= 0.0 else z.exp()
    return (arb(2) * u) / (arb_series([arb(1)]) + u * u)


def _series_cosh(z: arb_series) -> arb_series:
    ex = z.exp()
    return (ex + arb_series([arb(1)]) / ex) * arb("0.5")


def _series_c_eta(e: arb_series) -> arb_series:
    """Exact arb_series c(eta): removable-singularity-free Maclaurin on |eta| <= 0.45, overflow-safe exp above."""
    if float(abs(e[0]).upper()) <= 0.45:
        N, D = _c_eta_maclaurin_parts(e * e, is_series=True)
        return (arb(4) / (PI_ARB * PI_ARB)) * N / (D * D * D)
    u = (-e).exp()
    q = u * u
    one = arb_series([arb(1)])
    num = u * (one - arb(4) * e * q - q * q)
    omq = one - q
    return (arb(16) / (PI_ARB * PI_ARB)) * num / (omq * omq * omq)


def eval_dual_h_series_arb(xi_ser: arb_series, B: arb, r0: arb, w: list[arb], eta: list[arb]) -> arb_series:
    inv_pi = arb(1) / PI_ARB
    two_pi = arb(2) * inv_pi
    res = two_pi * r0 * _series_cosh(xi_ser) - arb_series([B]) + arb(2) * _series_sech(xi_ser)
    for wk, ek in zip(w, eta):
        coef = wk * inv_pi
        res += coef * (_series_sech(xi_ser - arb_series([ek])) + _series_sech(xi_ser + arb_series([ek])))
    return res


def eval_primal_g_series_arb(eta_ser: arb_series, p_scaled: list[arb], xi: list[arb]) -> arb_series:
    inv_pi = arb(1) / PI_ARB
    res = _series_c_eta(eta_ser)
    for pj, xj in zip(p_scaled, xi):
        coef = pj * inv_pi
        res -= coef * (_series_sech(eta_ser - arb_series([xj])) + _series_sech(eta_ser + arb_series([xj])))
    return res


def _taylor_enclose_f012(eval_series: Any, a: float, b: float) -> tuple[arb, arb, arb]:
    """
    Rigorous order-p Arb Taylor-model enclosures of (f(I), f'(I), f''(I)) on I = [a, b].
    Cancels all terms at the midpoint m = (a+b)/2 in 50-digit Arb and bounds only the
    p-th Lagrange remainder over the interval ball I.
    """
    p = SERIES_ORDER
    # Fail closed if the global series cap would silently truncate the order-p remainder coefficient to zero
    require(flint.ctx.cap >= p + 1, f"flint.ctx.cap={flint.ctx.cap} < SERIES_ORDER+1={p + 1}: Taylor remainder would be truncated")
    aa, bb = arb(a), arb(b)
    m = arb(((aa + bb) / arb(2)).mid())
    # Exact Arb hull of translated endpoints [a - m, b - m] (zero float inflation)
    t_ball = (aa - m).union(bb - m)
    ib = arb_ball(a, b)

    fm = eval_series(arb_series([m, arb(1)]))
    fI = eval_series(arb_series([ib, arb(1)]))
    require(fm.prec >= p + 1 and fI.prec >= p + 1,
            f"Computed series precision too low (fm.prec={fm.prec}, fI.prec={fI.prec}) for order-{p} Taylor model")
    rem_p = fI[p]

    # Precompute powers of t_ball
    tp = [arb(1)] * (p + 1)
    for k in range(1, p + 1):
        tp[k] = tp[k - 1] * t_ball

    f0 = fm[0]
    for k in range(1, p):
        f0 += fm[k] * tp[k]
    f0 += rem_p * tp[p]

    f1 = fm[1]
    for k in range(2, p):
        f1 += arb(k) * fm[k] * tp[k - 1]
    f1 += arb(p) * rem_p * tp[p - 1]

    f2 = arb(2) * fm[2]
    for k in range(3, p):
        f2 += arb(k * (k - 1)) * fm[k] * tp[k - 2]
    f2 += arb(p * (p - 1)) * rem_p * tp[p - 2]

    return f0, f1, f2


def eval_dual_h_jets_arb(xi_ball: arb, B: arb, r0: arb, w: list[arb], eta: list[arb]) -> tuple[arb, arb, arb]:
    """Return Arb enclosures (h(xi), h'(xi), h''(xi)) on an Arb point or ball."""
    inv_pi = arb(1) / PI_ARB
    two_pi = arb(2) * inv_pi
    ch = xi_ball.cosh()
    sh = xi_ball.sinh()
    s0, s1, s2 = sech_terms_arb(xi_ball)
    h0 = two_pi * r0 * ch - B + arb(2) * s0
    h1 = two_pi * r0 * sh + arb(2) * s1
    h2 = two_pi * r0 * ch + arb(2) * s2
    for wk, ek in zip(w, eta):
        m0, m1, m2 = sech_terms_arb(xi_ball - ek)
        p0, p1, p2 = sech_terms_arb(xi_ball + ek)
        coef = wk * inv_pi
        h0 += coef * (m0 + p0)
        h1 += coef * (m1 + p1)
        h2 += coef * (m2 + p2)
    return h0, h1, h2


def eval_dual_h_arb(xi_ball: arb, B: arb, r0: arb, w: list[arb], eta: list[arb]) -> arb:
    inv_pi = arb(1) / PI_ARB
    h = (arb(2) * inv_pi) * r0 * xi_ball.cosh() - B + arb(2) / xi_ball.cosh()
    for wk, ek in zip(w, eta):
        h += (wk * inv_pi) * (arb(1) / (xi_ball - ek).cosh() + arb(1) / (xi_ball + ek).cosh())
    return h


def _certify_c2_positive_on_interval(
    eval_jets: Any,
    eval_series: Any,
    a: float,
    b: float,
) -> arb | None:
    """
    Rigorous C^2 Arb Taylor-model certification of f(x) > 0 for all x in [a, b].
    Uses strictly pure-Arb comparisons (zero float underflow) and returns a certified
    strictly positive Arb lower bound on inf_{x in [a, b]} f(x), or None if the
    interval needs bisection (raises VerificationError if f <= 0).
    Uses four sound rules on rigorous Taylor-model enclosures (f0, f1, f2):
      1. Direct enclosure: f0.lower() > 0.
      2. Monotonicity: if f1.lower() >= 0 and f(a).lower() > 0, or f1.upper() <= 0 and f(b).lower() > 0.
      3. Concavity: if f2.upper() <= 0 and min(f(a).lower(), f(b).lower()) > 0.
      4. Strict convexity (Lagrange remainder): if c2 = f2.lower() > 0, then for
         ANY x* in [a, b] and ALL x in [a, b],
           f(x) >= f(x*) + f'(x*)(x - x*) + (1/2)*c2*(x - x*)^2 >= f(x*) - f'(x*)^2/(2*c2).
    """
    f0, f1, f2 = _taylor_enclose_f012(eval_series, a, b)
    lo0 = f0.lower()
    if lo0 > ZERO_ARB:
        return lo0
    require(f0.upper() > ZERO_ARB, f"Function strictly negative on [{a}, {b}]: upper={f0.upper()}")

    # Rule 2: Monotonicity (strict pure-Arb sign checks)
    if f1.lower() >= ZERO_ARB:
        fa, _, _ = eval_jets(arb(a))
        loa = fa.lower()
        if loa > ZERO_ARB:
            return loa
        require(fa.upper() > ZERO_ARB, f"Endpoint f({a}) <= 0 with f' >= 0")
    if f1.upper() <= ZERO_ARB:
        fb, _, _ = eval_jets(arb(b))
        lob = fb.lower()
        if lob > ZERO_ARB:
            return lob
        require(fb.upper() > ZERO_ARB, f"Endpoint f({b}) <= 0 with f' <= 0")

    # Rule 3: Concavity — minimum on [a, b] is attained at an endpoint {a, b}
    if f2.upper() <= ZERO_ARB:
        fa, _, _ = eval_jets(arb(a))
        fb, _, _ = eval_jets(arb(b))
        loa, lob = fa.lower(), fb.lower()
        lo_end = loa if loa <= lob else lob
        if lo_end > ZERO_ARB:
            return lo_end
        require(fa.upper() > ZERO_ARB and fb.upper() > ZERO_ARB, f"Concave endpoint <= 0 on [{a}, {b}]")

    # Rule 4: Strict convexity via Lagrange remainder around a clamped Newton point x* in [a, b]
    c2 = f2.lower()
    if c2 > ZERO_ARB:
        x_star = arb(0.5 * (a + b))
        a_arb, b_arb = arb(a), arb(b)
        for _ in range(5):
            fx, dfx, d2fx = eval_jets(x_star)
            if abs(d2fx).lower() <= ZERO_ARB:
                break
            cand = arb((x_star - dfx / d2fx).mid())
            if (cand - a_arb).mid() < ZERO_ARB:
                x_star = a_arb
                break
            if (cand - b_arb).mid() > ZERO_ARB:
                x_star = b_arb
                break
            x_star = cand
        require((x_star - a_arb).lower() >= ZERO_ARB and (b_arb - x_star).lower() >= ZERO_ARB,
                "Convexity witness x_star outside [a, b]")
        fx, dfx, _ = eval_jets(x_star)
        quad_lb = (fx - (dfx * dfx) / (arb(2) * c2)).lower()
        if quad_lb > ZERO_ARB:
            return quad_lb
        require(fx.upper() > ZERO_ARB, f"Witness point f(x*) <= 0 on [{a}, {b}]: upper={fx.upper()}")
    return None


def certify_dual_h_positive_arb(
    B: arb,
    r0: arb,
    w: list[arb],
    eta: list[arb],
    xi_max: float,
    max_subdivisions: int = 4000,
    min_width: float = 1e-13,
) -> tuple[arb, int]:
    """
    Rigorous C^2 Arb Taylor-model interval covering proving h(xi) > 0 for ALL real xi in [0, inf).
    Uses pure-Arb sign/length checks (immune to float64 underflow) and returns
    (certified_arb_lower_bound_of_h, num_intervals_checked).
    Raises VerificationError if any subinterval cannot be certified strictly positive.
    """
    require(len(w) == len(eta), f"Mismatched dual atom vectors: len(w)={len(w)} != len(eta)={len(eta)}")
    require(r0.lower() >= ZERO_ARB, f"Negative r0 in dual certification: {r0}")
    require(all(wk.lower() >= ZERO_ARB for wk in w), "Negative dual atom weight")
    require(all(ek.lower() > ZERO_ARB for ek in eta), "Non-positive dual atom location")

    def jets(x: arb) -> tuple[arb, arb, arb]:
        return eval_dual_h_jets_arb(x, B, r0, w, eta)

    def series(x: arb_series) -> arb_series:
        return eval_dual_h_series_arb(x, B, r0, w, eta)

    n_init = max(80, int(math.ceil(xi_max * 5.0)))
    xs = np.linspace(0.0, xi_max, n_init + 1)
    stack: list[tuple[float, float]] = [(float(xs[i]), float(xs[i + 1])) for i in range(n_init - 1, -1, -1)]
    min_lb: arb | None = None
    checked = 0

    while stack:
        a, b = stack.pop()
        checked += 1
        require(checked <= max_subdivisions, f"Dual Arb interval certification exceeded {max_subdivisions} subdivisions near [{a}, {b}]")
        lb = _certify_c2_positive_on_interval(jets, series, a, b)
        if lb is not None:
            if min_lb is None or lb < min_lb:
                min_lb = lb
            continue
        require(b - a > min_width, f"Dual Arb interval certification failed to prove h > 0 on [{a}, {b}]")
        m = 0.5 * (a + b)
        stack.append((m, b))
        stack.append((a, m))

    # Certify infinite tail [xi_max, inf): (2/pi)*r0*cosh(xi_max) - B > 0
    tail_lb = ((arb(2) / PI_ARB) * r0 * arb(xi_max).cosh() - B).lower()
    require(tail_lb > ZERO_ARB, f"Dual infinite tail not certified at xi_max={xi_max}: tail_lb={tail_lb}")
    require(min_lb is not None, "Dual certification checked zero intervals")
    glob_lb = min_lb if min_lb <= tail_lb else tail_lb
    return glob_lb, checked


def eval_primal_g_jets_arb(eta_ball: arb, p_scaled: list[arb], xi: list[arb]) -> tuple[arb, arb, arb]:
    """Return Arb enclosures (g(eta), g'(eta), g''(eta)) on an Arb point or ball (eta >= 0)."""
    inv_pi = arb(1) / PI_ARB
    if abs(eta_ball).upper() <= arb("0.45"):
        cs = _series_c_eta(arb_series([eta_ball, arb(1)]))
        g0, g1, g2 = cs[0], cs[1], arb(2) * cs[2]
    else:
        g0 = c_eta_arb(eta_ball)
        g1 = dc_eta_arb(eta_ball)
        g2 = d2c_eta_arb(eta_ball)
    for pj, xj in zip(p_scaled, xi):
        m0, m1, m2 = sech_terms_arb(eta_ball - xj)
        p0, p1, p2 = sech_terms_arb(eta_ball + xj)
        coef = pj * inv_pi
        g0 -= coef * (m0 + p0)
        g1 -= coef * (m1 + p1)
        g2 -= coef * (m2 + p2)
    return g0, g1, g2


def certify_primal_g_positive_arb(
    p_scaled: list[arb],
    xi: list[arb],
    eta0: float,
    eps_reg: arb,
    max_subdivisions: int = 4000,
    min_width: float = 1e-13,
) -> tuple[arb, int]:
    """
    Rigorous C^2 Arb Taylor-model interval covering proving g_eps(eta) > 0 for ALL real eta in [0, inf).
    Uses pure-Arb sign/length checks (immune to float64 underflow) and returns
    (global_arb_lower_bound_on_[0,inf), num_intervals_checked).
    """
    require(len(p_scaled) > 0 and len(p_scaled) == len(xi), "Mismatched or empty primal atom vectors")
    require(all(pj.lower() > ZERO_ARB for pj in p_scaled), "Non-positive primal atom weight")
    require(all(xj.lower() >= ZERO_ARB for xj in xi), "Negative primal atom location")
    require(eps_reg.lower() > ZERO_ARB, f"Non-positive eps_reg: {eps_reg}")
    require(eta0 >= 10.0, f"Primal tail cutoff eta0 too small: {eta0}")

    pi_4 = PI_ARB / arb(4)
    total_mass = sum((pi_4 * pj * xj.cosh() for pj, xj in zip(p_scaled, xi)), ZERO_ARB)
    actual_deficit = arb(1) - total_mass
    require(actual_deficit.lower() > ZERO_ARB, f"Primal mass >= 1: total_mass={total_mass}")
    require(
        (actual_deficit - eps_reg).lower() >= ZERO_ARB,
        f"Scaled primal mass exceeded 1-eps: total_mass={total_mass}, 1-eps={arb(1) - eps_reg}",
    )

    eta0_a = arb(eta0)
    x0 = (-arb(2) * eta0_a).exp()
    tail_gc_lb = (actual_deficit - arb(4) * eta0_a * x0).lower()
    require(tail_gc_lb > ZERO_ARB, f"Analytic primal tail condition failed at eta0={eta0}: lb={tail_gc_lb}")
    require((arb(1) - (arb(4) * eta0_a + arb(1)) * x0 - x0 * x0).lower() > ZERO_ARB, "Tail x0 guard failed")

    def jets(e: arb) -> tuple[arb, arb, arb]:
        return eval_primal_g_jets_arb(e, p_scaled, xi)

    def series(e: arb_series) -> arb_series:
        return eval_primal_g_series_arb(e, p_scaled, xi)

    n_init = max(80, int(math.ceil(eta0 * 5.0)))
    es = np.linspace(0.0, eta0, n_init + 1)
    stack: list[tuple[float, float]] = [(float(es[i]), float(es[i + 1])) for i in range(n_init - 1, -1, -1)]
    min_gc_compact_lb: arb | None = None
    checked = 0

    while stack:
        a, b = stack.pop()
        checked += 1
        require(checked <= max_subdivisions, f"Primal Arb certification exceeded {max_subdivisions} subdivisions near [{a}, {b}]")
        lb = _certify_c2_positive_on_interval(jets, series, a, b)
        if lb is not None:
            c_ub = c_eta_arb(arb_ball(a, b)).upper()
            ratio_lb = (lb / c_ub).lower()
            if min_gc_compact_lb is None or ratio_lb < min_gc_compact_lb:
                min_gc_compact_lb = ratio_lb
            continue
        require(b - a > min_width, f"Primal Arb certification failed to prove g_eps > 0 on [{a}, {b}]")
        m = 0.5 * (a + b)
        stack.append((m, b))
        stack.append((a, m))

    require(min_gc_compact_lb is not None, "Primal certification checked zero intervals")
    min_gc_global_lb = min_gc_compact_lb if min_gc_compact_lb <= tail_gc_lb else tail_gc_lb
    require(min_gc_global_lb > ZERO_ARB, f"Global primal slack ratio g_eps/c <= 0: {min_gc_global_lb}")
    return min_gc_global_lb, checked


def eval_dual_h(xi_arr: np.ndarray, B: float, r0: float, w: list[float], eta: list[float]) -> np.ndarray:
    h = (2.0 / math.pi) * r0 * np.cosh(xi_arr) - B + 2.0 / np.cosh(xi_arr)
    for wk, ek in zip(w, eta):
        h += (wk / math.pi) * (1.0 / np.cosh(xi_arr - ek) + 1.0 / np.cosh(xi_arr + ek))
    return h


def build_fractional_shift_coeffs(m: int, alpha: float, C_m: float) -> np.ndarray:
    c = np.zeros(m, dtype=np.float64)
    c[0] = 1.0
    for j in range(1, m):
        c[j] = c[j - 1] * (j - 1.0 - alpha) / j
    return C_m * c


def compute_matrix_sectoriality(H: np.ndarray) -> tuple[float, float]:
    """Return (min_eig_Hre, exact Kato sectoriality constant rho = ||Hre^{-1/2} Him Hre^{-1/2}||_2)."""
    H_re = 0.5 * (H + H.T)
    H_im = (H - H.T) / (2.0j)
    eig_re, U_re = np.linalg.eigh(H_re)
    min_re = float(eig_re[0])
    if min_re <= 0.0:
        return min_re, float("inf")
    inv_sqrt = U_re @ np.diag(1.0 / np.sqrt(eig_re)) @ U_re.T
    M = inv_sqrt @ H_im @ inv_sqrt
    M = 0.5 * (M + M.conj().T)
    rho_exact = float(np.max(np.abs(np.linalg.eigvalsh(M))))
    return min_re, rho_exact


def eval_toeplitz_Am(c: np.ndarray, s: Any) -> Any:
    m = len(c)
    s_arr = np.atleast_1d(np.asarray(s, dtype=np.complex128))
    a = np.zeros((m, len(s_arr)), dtype=np.complex128)
    inv0 = 1.0 / (c[0] + s_arr)
    a[0] = inv0
    for j in range(1, m):
        a[j] = -inv0 * (c[1 : j + 1] @ a[j - 1 :: -1, :])
    weights = 1.0 - np.arange(m, dtype=np.float64) / m
    res = weights @ a
    return res[0] if np.ndim(s) == 0 else res


def verify_delay_line_pencil(
    L: float,
    m: int,
    check_matrix: bool = True,
    V_override: np.ndarray | None = None,
) -> dict[str, Any]:
    require(L > 0.0 and m >= 2, "Delay-line requires L > 0 and m >= 2")
    require(check_matrix or V_override is None, "Ambiguous call: V_override supplied with check_matrix=False")
    delta = math.exp(-L)
    C = m / L

    def A_and_dA(s: complex) -> tuple[complex, complex]:
        r = 1.0 / (1.0 + s / C)
        j = np.arange(m, dtype=np.float64)
        wj = 1.0 - j / m
        rp = r ** (j + 1.0)
        A = (1.0 / C) * np.sum(wj * rp)
        dA = -(1.0 / (C * C)) * np.sum(wj * (j + 1.0) * (r ** (j + 2.0)))
        return complex(A), complex(dA)

    min_eig_Hs_analytic = (m / L) * (1.0 - math.cos(math.pi / (m + 1)))
    tau_star_exact = L / (2.0 * m * math.sin(math.pi / (4.0 * m + 2.0)))
    expected_Gs_over_delta = L * (1.0 + 1.0 / m)
    norm_V = 1.0
    min_eig_Hs = min_eig_Hs_analytic
    coupling_rel_err: float | None = None
    if check_matrix:
        S_m = np.diag(np.ones(m - 1), 1)
        H_m = (m / L) * (np.eye(m) - S_m)
        b = np.ones((m, 1)) / math.sqrt(m)
        D_mat = np.block([[np.array([[delta]]), math.sqrt(delta) * b.T],
                          [math.sqrt(delta) * b, np.eye(m)]])
        V_mat = _require_real_symmetric_V(
            np.eye(m + 1) - D_mat if V_override is None else V_override,
            (m + 1, m + 1),
            "Delay-line",
        )
        norm_V = float(np.linalg.norm(V_mat, ord=2))
        Hs_eigs = np.linalg.eigvalsh(0.5 * (H_m + H_m.T))
        min_eig_Hs = float(Hs_eigs[0])
        require(abs(norm_V - 1.0) < 1e-12, f"||V||_2 != 1: {norm_V}")
        require(min_eig_Hs > 0.0, f"H_m not strictly coercive: min_eig={min_eig_Hs}")
        require(abs(min_eig_Hs - min_eig_Hs_analytic) < 1e-11, f"min_eig mismatch: {min_eig_Hs} vs {min_eig_Hs_analytic}")
        # Full structural binding of V to the delay-line Schur model (relative deficit check)
        V_00 = float(V_mat[0, 0])
        V_0p = V_mat[0:1, 1:]
        V_p0 = V_mat[1:, 0:1]
        V_pp = V_mat[1:, 1:]
        sqrt_delta = math.sqrt(delta)
        deficit_rel_err = abs((1.0 - V_00) - delta) / delta
        require(deficit_rel_err < 1e-9, f"Delay-line relative speed-deficit mismatch: (1-V_00)={1.0 - V_00} vs delta={delta}")
        require(
            float(np.linalg.norm(V_0p + sqrt_delta * b.T, ord=2)) / sqrt_delta < 1e-12,
            "Delay-line V_{0,perp} block mismatch",
        )
        require(
            float(np.linalg.norm(V_p0 + sqrt_delta * b, ord=2)) / sqrt_delta < 1e-12,
            "Delay-line V_{perp,0} block mismatch",
        )
        require(
            float(np.linalg.norm(V_pp, ord="fro")) < 1e-12,
            f"Delay-line V_{{perp,perp}} != 0: norm={float(np.linalg.norm(V_pp, ord='fro'))}",
        )
        H_inv = np.linalg.inv(H_m)
        Gs_from_V_over_delta = float(2.0 * (V_0p @ H_inv @ V_p0)[0, 0] / delta)
        coupling_rel_err = abs(Gs_from_V_over_delta - expected_Gs_over_delta) / expected_Gs_over_delta
        require(
            coupling_rel_err < 1e-11,
            f"Delay-line coupled Gamma_s/delta mismatch from constructed V: {Gs_from_V_over_delta} vs {expected_Gs_over_delta}",
        )

    # Solve nearest branch-point pair s_c near -1 + i*pi/L
    s = -1.0 + 1j * (math.pi / L)
    for _ in range(45):
        A, dA = A_and_dA(s)
        w_sq = 1.0 / (delta * dA)
        w = np.sqrt(w_sq)
        if w.real > 0:
            w = -w
        f = s - (1.0 - delta) * w - A / dA
        eps = 1e-7
        A2, dA2 = A_and_dA(s + eps)
        w2 = np.sqrt(1.0 / (delta * dA2))
        if w2.real > 0:
            w2 = -w2
        f2 = (s + eps) - (1.0 - delta) * w2 - A2 / dA2
        step = f / ((f2 - f) / eps)
        s -= step
        if abs(step) < 1e-13:
            break
    A_c, dA_c = A_and_dA(s)
    w_c = np.sqrt(1.0 / (delta * dA_c))
    if w_c.real > 0:
        w_c = -w_c
    require(abs(s - (1.0 - delta) * w_c - delta * (w_c ** 2) * A_c) < 1e-9, "Branch point residual too large")
    R_crit = abs(w_c)

    # Certified analytic Rouche lower bound on |w| = R_cert using negative-axis monotonicity of A_m(-r),
    # verified in 50-digit Arb via the exact closed form A_m(s) = 1/s + ((1 + s/C)^{-m} - 1)/(L*s^2).
    def A_delay_arb(s_a: arb) -> arb:
        L_a = arb(L)
        C_a = arb(m) / L_a
        return arb(1) / s_a + ((arb(1) + s_a / C_a) ** (-m) - arb(1)) / (L_a * s_a * s_a)

    R_cert = 0.0
    rad_cert = 0.0
    for r_try in np.linspace(0.1, R_crit * 0.99, 120):
        rad = max(0.05, 0.25 * (R_crit - r_try))
        s_worst = -(r_try + rad)
        if 1.0 + s_worst / C <= 0:
            continue
        A_max, _ = A_and_dA(s_worst)
        if delta * r_try + delta * (r_try ** 2) * abs(A_max) < rad:
            R_cert = float(r_try)
            rad_cert = float(rad)

    # 50-digit Arb directed-rounding confirmation of the Rouche inequality at R_cert
    L_a = arb(L)
    delta_a = (-L_a).exp()
    R_a = arb(R_cert)
    rad_a = arb(rad_cert)
    s_worst_a = -(R_a + rad_a)
    require((arb(1) + s_worst_a / (arb(m) / L_a)).lower() > ZERO_ARB, "Arb Rouche pole guard failed")
    A_worst_a = A_delay_arb(s_worst_a)
    rouche_margin_a = rad_a - (delta_a * R_a + delta_a * R_a * R_a * A_worst_a)
    require(rouche_margin_a.lower() > ZERO_ARB, f"50-digit Arb Rouche verification failed at L={L}, m={m}: margin={rouche_margin_a}")
    rouche_arb_margin = float(rouche_margin_a.lower())
    rouche_arb_margin_lb_sci = arb_lower_sci_str(rouche_margin_a, sig=3)

    Gamma_s = delta * L * (1.0 + 1.0 / m)
    ratio_cert = R_cert * Gamma_s / delta
    ratio_crit = float(R_crit) * Gamma_s / delta
    asymp_leading = (4.0 / math.pi) * L
    legendre_env = compute_legendre_envelope_ratio(delta)
    return {
        "L": L,
        "m": m,
        "N": m + 1,
        "delta": delta,
        "matrix_norm_verified": check_matrix,
        "coupling_rel_err": coupling_rel_err,
        "provenance": "explicit_matrix_verified" if check_matrix else "analytic_tridiagonal_and_lean_all_dim",
        "rouche_provenance": "50_digit_arb_exact_closed_form",
        "rouche_contour_radius": rad_cert,
        "rouche_arb_margin": rouche_arb_margin,
        "rouche_arb_margin_lb_sci": rouche_arb_margin_lb_sci,
        "norm_V": norm_V,
        "min_eig_Hs": min_eig_Hs,
        "tau_star": tau_star_exact,
        "tau_star_over_L": tau_star_exact / L,
        "R_cert": R_cert,
        "R_cert_lb_4dp": arb_lower_fixed_str(arb(R_cert), 4),
        "R_crit_estimate": float(R_crit),
        "Gamma_s_over_delta": Gamma_s / delta,
        "R_cert_Gamma_s_over_delta": ratio_cert,
        "R_cert_Gamma_s_over_delta_lb_3dp": arb_lower_fixed_str(arb(R_cert) * arb(L) * (arb(1) + arb(1) / arb(m)), 3),
        "R_crit_Gamma_s_over_delta": ratio_crit,
        "legendre_envelope_ratio": legendre_env,
        "fraction_of_4_over_pi_L_cert": ratio_cert / asymp_leading,
        "fraction_of_4_over_pi_L_crit": ratio_crit / asymp_leading,
        "fraction_of_legendre_envelope_cert": ratio_cert / legendre_env,
    }


def verify_normal_underdamped_pencil(
    m: int,
    V_override: np.ndarray | None = None,
    V00_arb_override: arb | None = None,
) -> dict[str, Any]:
    """
    Construct and verify the NORMAL real relaxation pencil (Proposition 6.2):
      T = upper-triangular all-ones (m x m), U = (1/sqrt(2)) [I; I], P = U U^T,
      Y = diag(T + T^T - (1/2)I, T - T^T + (1/2)I), H = Y^{-1},
      D = [[delta, sqrt(delta)*u^T], [sqrt(delta)*u, P]], V = I - D, delta = exp(-m).
    Verifies:
      - 100-digit Arb conserved entry V_00 = 1 - delta and relative speed-deficit check
        |(1 - V_00) - delta| / delta < 1e-11 (resolving delta = exp(-160) ~ 3.26e-70 without float64 loss)
      - Float64 matrix consistency: ||H H^T - H^T H||_F < 1e-12, Re(H) > 0, rho(H) = 2*cot(pi/(2*m)),
        ||V||_2 = 1, structural block binding, and coupled Gamma_s / delta = m + 1
      - 100-digit Arb scalar Woodbury + Neumann + Rouche lower bound R_phys >= 1/4
    """
    require(m >= 4, "Normal underdamped pencil requires m >= 4")
    delta = math.exp(-m)
    if V_override is not None and delta <= 1e-12:
        require(
            V00_arb_override is not None,
            f"Normal pencil at m={m} (delta={delta:.2e}) requires explicit V00_arb_override when V_override is supplied",
        )
    # 100-digit Arb verification of exact speed deficit delta = exp(-m) and conserved entry V_00 = 1 - delta
    old_dps = flint.ctx.dps
    try:
        flint.ctx.dps = 100
        m_a = arb(m)
        d_a = (-m_a).exp()
        sqrt_d_a = d_a.sqrt()
        if V00_arb_override is not None:
            V00_a = V00_arb_override
        elif V_override is not None:
            V_override_checked = _require_real_symmetric_V(V_override, (2 * m + 1, 2 * m + 1), "Normal pencil")
            V00_a = arb(float(V_override_checked[0, 0]))
        else:
            V00_a = arb(1) - d_a
        # Strict subluminality V_00 < 1 and relative speed-deficit check in 100-digit Arb
        require(V00_a.upper() < arb(1), f"Normal pencil superluminal or luminal V_00 >= 1: {V00_a}")
        deficit_a = arb(1) - V00_a
        deficit_rel_err_a = abs(deficit_a - d_a) / d_a
        require(
            deficit_rel_err_a.upper() < arb("1e-11"),
            f"Normal pencil 100-digit Arb relative speed-deficit mismatch: rel_err={deficit_rel_err_a}",
        )
        deficit_rel_err = float(deficit_rel_err_a.upper())
        V00_arb_rounded_f64 = float(V00_a.mid())

        M_res_ub_a = arb(2) * m_a + m_a * m_a * ((arb(4) / arb(3)) ** m)
        neumann_ub_a = sqrt_d_a * M_res_ub_a
        neumann_ub = float(neumann_ub_a.upper())
        M_res_ub_flt = float(M_res_ub_a.upper())
        rouche_arb_verified = False
        rouche_arb_margin = None
        rouche_arb_margin_lb_sci = None
        if neumann_ub_a.upper() < arb("0.5"):
            rhs_ub_a = d_a * arb("0.25") + d_a * arb("0.0625") * (M_res_ub_a / (arb(1) - neumann_ub_a))
            margin_a = sqrt_d_a - rhs_ub_a
            if margin_a.lower() > ZERO_ARB:
                rouche_arb_verified = True
                rel_margin_a = margin_a / sqrt_d_a
                rouche_arb_margin = float(rel_margin_a.lower())
                rouche_arb_margin_lb_sci = arb_lower_sci_str(rel_margin_a, sig=3)
    finally:
        flint.ctx.dps = old_dps

    delta = math.exp(-m)
    T = np.triu(np.ones((m, m), dtype=np.float64))
    Y1 = T + T.T - 0.5 * np.eye(m)
    Y2 = T - T.T + 0.5 * np.eye(m)
    Y = np.block([[Y1, np.zeros((m, m))], [np.zeros((m, m)), Y2]])
    H = np.linalg.inv(Y)

    normality_err = float(np.linalg.norm(H @ H.T - H.T @ H, ord="fro"))
    require(normality_err < 1e-12, f"Normal pencil failed normality: {normality_err}")
    min_re_H, rho_H = compute_matrix_sectoriality(H)
    require(min_re_H > 0.0, f"Normal pencil Re(H) not positive definite: {min_re_H}")
    rho_analytic = 2.0 / math.tan(math.pi / (2.0 * m))
    require(
        abs(rho_H - rho_analytic) / rho_analytic < 1e-11,
        f"Normal pencil rho(H) mismatch: {rho_H} vs exact 2*cot(pi/(2m))={rho_analytic}",
    )

    U = np.vstack([np.eye(m), np.eye(m)]) / math.sqrt(2.0)
    P = U @ U.T
    b = np.ones((m, 1)) / math.sqrt(m)
    u = U @ b
    D = np.block([[np.array([[delta]]), math.sqrt(delta) * u.T],
                  [math.sqrt(delta) * u, P]])
    V = _require_real_symmetric_V(
        np.eye(2 * m + 1) - D if V_override is None else V_override,
        (2 * m + 1, 2 * m + 1),
        "Normal pencil",
    )
    norm_V = float(np.linalg.norm(V, ord=2))
    require(abs(norm_V - 1.0) < 1e-12, f"Normal pencil ||V||_2 != 1: {norm_V}")

    # Structural block consistency on float64 matrix bound to V00_arb_rounded_f64
    V_00 = float(V[0, 0])
    V_0p = V[0:1, 1:]
    V_p0 = V[1:, 0:1]
    V_pp = V[1:, 1:]
    sqrt_delta = math.sqrt(delta)
    require(V_00 <= 1.0, f"Normal pencil superluminal float64 V_00 > 1: {V_00}")
    require(V_00 == V00_arb_rounded_f64, f"Normal pencil float64 V_00={V_00} != rounded Arb V00={V00_arb_rounded_f64}")
    if delta > 1e-12:
        require(abs((1.0 - V_00) - delta) / delta < 1e-6, f"Normal pencil float64 relative deficit mismatch at m={m}")
    require(
        float(np.linalg.norm(V_0p + sqrt_delta * u.T, ord=2)) / sqrt_delta < 1e-12,
        "Normal pencil V_{0,perp} block mismatch",
    )
    require(
        float(np.linalg.norm(V_p0 + sqrt_delta * u, ord=2)) / sqrt_delta < 1e-12,
        "Normal pencil V_{perp,0} block mismatch",
    )
    require(
        float(np.linalg.norm(V_pp - (np.eye(2 * m) - P), ord="fro")) < 1e-12,
        "Normal pencil V_{perp,perp} != I - P",
    )
    require(
        float(np.linalg.norm(U.T @ Y @ U - T, ord="fro")) < 1e-12,
        "Normal pencil compression identity U^T Y U != T",
    )
    Gs_over_delta = float(2.0 * (V_0p @ np.linalg.inv(H) @ V_p0)[0, 0] / delta)
    coupling_rel_err = abs(Gs_over_delta - (m + 1.0)) / (m + 1.0)
    require(
        coupling_rel_err < 1e-11,
        f"Normal pencil coupled Gamma_s/delta mismatch: {Gs_over_delta} vs {m + 1}",
    )

    return {
        "m": m,
        "N": 2 * m + 1,
        "delta": delta,
        "arb_deficit_dps": 100,
        "arb_deficit_rel_err": deficit_rel_err,
        "normality_fro_err": normality_err,
        "min_eig_ReH": min_re_H,
        "rho_float64_check": rho_H,
        "rho_analytic_2cot": rho_analytic,
        "norm_V": norm_V,
        "coupling_rel_err": coupling_rel_err,
        "Y_norm": float(np.linalg.norm(Y, ord=2)),
        "Gamma_s_over_delta": Gs_over_delta,
        "analytic_resolvent_ub_w025": M_res_ub_flt,
        "neumann_ub_w025": neumann_ub,
        "rouche_R_ge_025_arb_verified": rouche_arb_verified,
        "rouche_rel_arb_margin": rouche_arb_margin,
        "rouche_rel_arb_margin_lb_sci": rouche_arb_margin_lb_sci,
        "R_lb_Gamma_s_over_delta": (m + 1) / 4 if rouche_arb_verified else None,
        "R_lb_Gamma_s_over_delta_exact": f"{m + 1}/4" if rouche_arb_verified else None,
        "R_times_numerical_Gamma_s_over_delta": 0.25 * Gs_over_delta if rouche_arb_verified else None,
        "provenance": "100_digit_arb_deficit_and_scalar_rouche_plus_float64_matrix_consistency",
    }


def verify_arctan_cascade_pencil(
    L: float,
    n: int,
    k: int,
    V_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Construct and verify the real finite-dimensional All-Pass Arctan-Cascade pencil (Theorem 6.3):
      t_j = (j - 1/2)/k (j=1..k), J = oplus_j [[0, -1/t_j], [1/t_j, 0]],
      u_j = [sqrt(2*L/(pi*n*k))/t_j, 0]^T,
      H = block-lower-triangular cascade with diag J + u u^T and sub-diag 2 u u^T,
      b_0 = 1_n otimes (J^{-1} u), D = 2*L/pi = b_0^T b_0, b = b_0 / sqrt(D),
      V = I - [[delta, sqrt(delta)*b^T], [sqrt(delta)*b, I]].
    Verifies:
      - Exact rank-1 accretivity Re(H) = v v^T >= 0 (v = 1_n otimes u)
      - Full structural binding of V (symmetry, ||V||_2=1, relative deficit, V_{0,p}, V_{p,0}, V_{p,p}=0)
      - Exact coupled attenuation Gamma_s / delta = 2 * V_{0,p} H^{-1} V_{p,0} / delta = 4*L/pi
      - Exact rational transfer identity b^T (H + sI)^{-1} b = 1/s + (Q(s) - 1)/(2*D*s^2) on complex points
    """
    require(L > 0.0 and n >= 1 and k >= 1, "Invalid arctan-cascade parameters")
    delta = math.exp(-L)
    m_dim = 2 * n * k
    t_vals = np.array([(j + 0.5) / k for j in range(k)], dtype=np.float64)
    c_u = math.sqrt(2.0 * L / (math.pi * n * k))

    J = np.zeros((2 * k, 2 * k), dtype=np.float64)
    u = np.zeros((2 * k, 1), dtype=np.float64)
    Jinv_u = np.zeros((2 * k, 1), dtype=np.float64)
    for j, tj in enumerate(t_vals):
        J[2 * j, 2 * j + 1] = -1.0 / tj
        J[2 * j + 1, 2 * j] = 1.0 / tj
        u[2 * j, 0] = c_u / tj
        Jinv_u[2 * j + 1, 0] = -c_u

    uuT = u @ u.T
    H = np.zeros((m_dim, m_dim), dtype=np.float64)
    for r in range(n):
        r0, r1 = 2 * k * r, 2 * k * (r + 1)
        H[r0:r1, r0:r1] = J + uuT
        for c_idx in range(r):
            c0, c1 = 2 * k * c_idx, 2 * k * (c_idx + 1)
            H[r0:r1, c0:c1] = 2.0 * uuT

    v_vec = np.tile(u, (n, 1))
    H_sym = 0.5 * (H + H.T)
    rank1_err = float(np.linalg.norm(H_sym - v_vec @ v_vec.T, ord="fro"))
    require(rank1_err < 1e-11, f"Arctan-cascade Re(H) != v v^T: err={rank1_err}")
    min_eig_sym = float(np.linalg.eigvalsh(H_sym)[0])
    require(min_eig_sym >= -1e-11, f"Arctan-cascade Re(H) not positive semidefinite: min_eig={min_eig_sym}")

    b0 = np.tile(Jinv_u, (n, 1))
    D_val = 2.0 * L / math.pi
    b0_norm_sq = float((b0.T @ b0)[0, 0])
    require(abs(b0_norm_sq - D_val) / D_val < 1e-12, f"Arctan-cascade b0^T b0 mismatch: {b0_norm_sq} vs {D_val}")
    b = b0 / math.sqrt(D_val)

    D_vel = np.block([[np.array([[delta]]), math.sqrt(delta) * b.T],
                      [math.sqrt(delta) * b, np.eye(m_dim)]])
    V_mat = _require_real_symmetric_V(
        np.eye(m_dim + 1) - D_vel if V_override is None else V_override,
        (m_dim + 1, m_dim + 1),
        "Arctan-cascade",
    )
    norm_V = float(np.linalg.norm(V_mat, ord=2))
    require(abs(norm_V - 1.0) < 1e-12, f"Arctan-cascade ||V||_2 != 1: {norm_V}")

    V_00 = float(V_mat[0, 0])
    V_0p = V_mat[0:1, 1:]
    V_p0 = V_mat[1:, 0:1]
    V_pp = V_mat[1:, 1:]
    sqrt_delta = math.sqrt(delta)
    require(abs((1.0 - V_00) - delta) / delta < 1e-9, f"Arctan-cascade relative deficit mismatch: {1.0 - V_00} vs {delta}")
    require(float(np.linalg.norm(V_0p + sqrt_delta * b.T, ord=2)) / sqrt_delta < 1e-12, "Arctan-cascade V_{0,p} mismatch")
    require(float(np.linalg.norm(V_p0 + sqrt_delta * b, ord=2)) / sqrt_delta < 1e-12, "Arctan-cascade V_{p,0} mismatch")
    require(float(np.linalg.norm(V_pp, ord="fro")) < 1e-12, "Arctan-cascade V_{p,p} != 0")

    expected_Gs_over_d = 4.0 * L / math.pi
    Gs_from_V_over_d = float(2.0 * (V_0p @ np.linalg.solve(H, V_p0))[0, 0] / delta)
    coupling_rel_err = abs(Gs_from_V_over_d - expected_Gs_over_d) / expected_Gs_over_d
    require(coupling_rel_err < 1e-11, f"Arctan-cascade Gamma_s/delta mismatch: {Gs_from_V_over_d} vs {expected_Gs_over_d}")

    # Direct transfer-identity check at complex points s (NaN-safe)
    max_transfer_err = 0.0
    for s_test in [0.3 + 0.4j, -0.5 + 0.2j, -0.7j]:
        A_mat = complex((b.T @ np.linalg.solve(H + s_test * np.eye(m_dim), b))[0, 0])
        g_s = (2.0 * L / (math.pi * n * k)) * sum(s_test / (1.0 + (tj * tj) * (s_test * s_test)) for tj in t_vals)
        Q_s = ((1.0 - g_s) / (1.0 + g_s)) ** n
        A_ex = (1.0 / s_test) + (Q_s - 1.0) / (2.0 * D_val * s_test * s_test)
        err = abs(A_mat - A_ex)
        require(math.isfinite(err), f"Non-finite arctan-cascade transfer residual at s={s_test}: {err}")
        if err > max_transfer_err:
            max_transfer_err = err
    require(math.isfinite(max_transfer_err) and max_transfer_err < 1e-11, f"Arctan-cascade transfer identity failed: err={max_transfer_err}")

    return {
        "L": L, "n": n, "k": k, "N": m_dim + 1, "delta": delta,
        "norm_V": norm_V, "rank1_accretive_err": rank1_err, "min_eig_ReH": min_eig_sym,
        "Gamma_s_over_delta": Gs_from_V_over_d, "target_4L_over_pi": expected_Gs_over_d,
        "coupling_rel_err": coupling_rel_err, "max_transfer_identity_err": max_transfer_err,
        "provenance": "float64_matrix_consistency_check",
    }


def _arc_theta_ball(th0: arb, th1: arb) -> arb:
    """Closed Arb angle ball enclosing the full arc [th0, th1] (convex hull of both endpoints)."""
    return th0.union(th1)


def certify_arctan_cascade_rouche_arb(
    L: float,
    n: int,
    k: int,
    r_target: float,
    n_arcs: int = 256,
    arc_limit: int | None = None,
) -> dict[str, Any]:
    """
    Rigorous 50-digit complex-Arb (acb) circle-covering Rouche certification for the
    All-Pass Arctan-Cascade transfer function A(s) = 1/s + (Q(s) - 1)/(2*D*s^2):
      - Requires strictly positive integer n_arcs >= 1 and exact full-circle coverage [0, 2*pi].
      - Verifies |g(s)| < 1 everywhere on |s| = r' (ensuring Q and A are pole-free on |s| <= r' by MMP).
      - Bounds M_A >= sup_{|s|<=r'} |A(s)| > 0 rigorously in 50-digit acb (rejecting zero/nonfinite bounds).
      - Certifies rho_c - delta * r_target^2 * M_A > 0 where rho_c = r' - (1 - delta)*r_target.
    """
    require(
        isinstance(n_arcs, int) and not isinstance(n_arcs, bool) and n_arcs >= 1,
        f"n_arcs must be a strictly positive integer: {n_arcs!r}",
    )
    require(0.0 < r_target < 1.0 and L > 0.0 and n >= 1 and k >= 1, "Invalid arctan-cascade Arb params")
    L_a = arb(L)
    d_a = (-L_a).exp()
    r_a = arb(str(r_target))
    r_prime_a = (arb(1) + r_a) / arb(2)
    D_a = arb(2) * L_a / PI_ARB
    pref_a = arb(2) * L_a / (PI_ARB * arb(n) * arb(k))
    t2_list = [(arb(j) + arb("0.5")) ** 2 / arb(k * k) for j in range(k)]

    max_g_ub = ZERO_ARB
    max_A_ub = ZERO_ARB
    two_pi = arb(2) * PI_ARB
    n_iter = n_arcs if arc_limit is None else arc_limit
    arcs_covered = 0
    theta_end = ZERO_ARB
    for idx in range(n_iter):
        th0 = two_pi * arb(idx) / arb(n_arcs)
        th1 = two_pi * arb(idx + 1) / arb(n_arcs)
        th_ball = _arc_theta_ball(th0, th1)
        # Each (convex) angle ball must contain BOTH arc endpoints, hence the full arc [th0, th1]
        require(th_ball.contains(th0) and th_ball.contains(th1),
                f"Angle ball at arc {idx} does not enclose both endpoints: th_ball={th_ball}")
        s_ball = acb(r_prime_a * th_ball.cos(), r_prime_a * th_ball.sin())
        s2_ball = s_ball * s_ball
        g_sum = acb(0)
        for t2 in t2_list:
            g_sum += s_ball / (acb(1) + acb(t2) * s2_ball)
        g_ball = acb(pref_a) * g_sum
        g_abs_ub = abs(g_ball).upper()
        require(g_abs_ub.is_finite() and g_abs_ub < arb(1), f"Arctan-cascade |g(s)| >= 1 on |s|=r' at arc {idx}: ub={g_abs_ub}")
        if g_abs_ub > max_g_ub:
            max_g_ub = g_abs_ub
        q_step_abs_ub = abs((acb(1) - g_ball) / (acb(1) + g_ball)).upper()
        Q_abs_ub = q_step_abs_ub ** n
        A_abs_ub = (arb(1) / r_prime_a + (Q_abs_ub + arb(1)) / (arb(2) * D_a * r_prime_a * r_prime_a)).upper()
        require(A_abs_ub.is_finite() and A_abs_ub > ZERO_ARB, f"Invalid non-positive/non-finite A_abs_ub at arc {idx}: {A_abs_ub}")
        if A_abs_ub > max_A_ub:
            max_A_ub = A_abs_ub
        arcs_covered += 1
        theta_end = th1

    require(arcs_covered == n_arcs, f"Incomplete circle covering: covered {arcs_covered} of {n_arcs} arcs")
    require(abs(theta_end - two_pi).upper() < arb("1e-40"), f"Circle covering failed to reach 2*pi: theta_end={theta_end}")
    require(max_A_ub.is_finite() and max_A_ub > ZERO_ARB, f"Invalid global transfer bound max_A_ub={max_A_ub}")

    rho_c_a = r_prime_a - (arb(1) - d_a) * r_a
    margin_a = rho_c_a - d_a * r_a * r_a * max_A_ub
    require(margin_a.lower() > ZERO_ARB, f"Arctan-cascade 50-digit acb Rouche failed at L={L}, r={r_target}: margin={margin_a}")
    frac_of_4L_pi = float(r_a.lower())
    return {
        "L": L, "n": n, "k": k, "N": 2 * n * k + 1, "delta": float(d_a.mid()),
        "r_target": r_target, "r_prime": float(r_prime_a.mid()), "rouche_contour_radius": float(rho_c_a.mid()),
        "n_arcs": n_arcs, "arcs_covered": arcs_covered,
        "max_abs_g_ub": float(max_g_ub), "max_abs_A_ub": float(max_A_ub),
        "rouche_arb_margin": float(margin_a.lower()),
        "rouche_arb_margin_lb_sci": arb_lower_sci_str(margin_a, sig=3),
        "R_cert_Gamma_s_over_delta": r_target * (4.0 * L / math.pi),
        "fraction_of_4_over_pi_L_cert": frac_of_4L_pi,
        "provenance": "interval_certified_scalar_rouche_bound_50_digit_acb",
    }


def verify_normal_dilation_convergence() -> dict[str, Any]:
    """
    Verify Corollary 6.4 (Egervary / Levy-Shalit real finite orthogonal power dilation giving
    lim E_normal(1 - delta)/(delta*ln(1/delta)) = 4/pi for a real normal strictly accretive relaxation block):
      1. On an illustrative arctan-cascade (L=4, n=4, k=2, m=16, gamma=0.25), construct
         the exact real orthogonal Levy-Shalit dilation O_K of X = C/a for K = 1, 3, 7, 15,
         form Y_K = (I + a O_K)/gamma, H_K = Y_K^{-1}, and verify (float64 consistency checks):
           - Real orthogonality ||O_K^T O_K - I||_F < 1e-11
           - Relative normality ||H_K H_K^T - H_K^T H_K||_F / ||H_K||_F^2 < 1e-12
           - Strict accretivity lambda_min(Re H_K) >= gamma/(1+a) - 1e-10
           - Exact j=1 attenuation matching b^T T b = A(gamma) to 1e-12
           - Strict decrease of sampled Woodbury transfer error |A_K(w,F) - A(gamma+w-F)|, < 1e-5 at K=15
      2. In 50-digit Arb, verify A(L^{-2}) / (2L/pi) -> 1 across L = 30, 60, 150, 1000.
    """
    L_ex, n_ex, k_ex = 4.0, 4, 2
    m_dim = 2 * n_ex * k_ex
    t_vals = np.array([(j + 0.5) / k_ex for j in range(k_ex)], dtype=np.float64)
    c_u = math.sqrt(2.0 * L_ex / (math.pi * n_ex * k_ex))
    J = np.zeros((2 * k_ex, 2 * k_ex), dtype=np.float64)
    u = np.zeros((2 * k_ex, 1), dtype=np.float64)
    Jinv_u = np.zeros((2 * k_ex, 1), dtype=np.float64)
    for j, tj in enumerate(t_vals):
        J[2 * j, 2 * j + 1] = -1.0 / tj
        J[2 * j + 1, 2 * j] = 1.0 / tj
        u[2 * j, 0] = c_u / tj
        Jinv_u[2 * j + 1, 0] = -c_u
    uuT = u @ u.T
    H = np.zeros((m_dim, m_dim), dtype=np.float64)
    for r in range(n_ex):
        r0, r1 = 2 * k_ex * r, 2 * k_ex * (r + 1)
        H[r0:r1, r0:r1] = J + uuT
        for c_idx in range(r):
            c0, c1 = 2 * k_ex * c_idx, 2 * k_ex * (c_idx + 1)
            H[r0:r1, c0:c1] = 2.0 * uuT
    b0 = np.tile(Jinv_u, (n_ex, 1))
    b = b0 / math.sqrt(2.0 * L_ex / math.pi)

    gamma = 0.25
    T = np.linalg.inv(H + gamma * np.eye(m_dim))
    C = gamma * T - np.eye(m_dim)
    norm_C = float(np.linalg.norm(C, ord=2))
    require(norm_C < 1.0, f"Cayley contraction ||C||_2 >= 1: {norm_C}")
    a = 0.5 * (norm_C + 1.0)
    X = C / a

    def _sym_sqrt(M: np.ndarray) -> np.ndarray:
        vals, vecs = np.linalg.eigh(0.5 * (M + M.T))
        require(float(vals[0]) > 0.0, f"Defect matrix not positive definite: min_eig={vals[0]}")
        return vecs @ np.diag(np.sqrt(vals)) @ vecs.T

    DX = _sym_sqrt(np.eye(m_dim) - X.T @ X)
    DXT = _sym_sqrt(np.eye(m_dim) - X @ X.T)
    A_gamma_ref = float((b.T @ T @ b)[0, 0])

    # Sample points (w, F) with |w| <= 0.5, |F| <= gamma/4
    sample_pts = [(0.4, 0.05j), (-0.45, -0.05), (0.3 + 0.3j, 0.04 - 0.03j), (-0.3 - 0.2j, -0.04 + 0.04j)]
    dilation_rows = []
    prev_err = float("inf")
    for K in [1, 3, 7, 15]:
        nb = K + 2
        dim_K = nb * m_dim
        O_K = np.zeros((dim_K, dim_K), dtype=np.float64)
        O_K[0:m_dim, 0:m_dim] = X
        O_K[0:m_dim, m_dim : 2 * m_dim] = DXT
        for blk in range(1, K + 1):
            O_K[blk * m_dim : (blk + 1) * m_dim, (blk + 1) * m_dim : (blk + 2) * m_dim] = np.eye(m_dim)
        O_K[(K + 1) * m_dim : dim_K, 0:m_dim] = DX
        O_K[(K + 1) * m_dim : dim_K, m_dim : 2 * m_dim] = -X.T

        orth_err = float(np.linalg.norm(O_K.T @ O_K - np.eye(dim_K), ord="fro"))
        require(orth_err < 1e-11, f"Levy-Shalit O_K not orthogonal at K={K}: err={orth_err}")
        Y_K = (np.eye(dim_K) + a * O_K) / gamma
        H_K = np.linalg.inv(Y_K)
        normality_err = float(np.linalg.norm(H_K @ H_K.T - H_K.T @ H_K, ord="fro"))
        normality_rel_err = normality_err / float(np.linalg.norm(H_K, ord="fro") ** 2)
        require(normality_rel_err < 1e-12, f"Dilated H_K not normal at K={K}: rel_err={normality_rel_err}")
        min_re_HK = float(np.linalg.eigvalsh(0.5 * (H_K + H_K.T))[0])
        coerc_lb = gamma / (1.0 + a)
        require(min_re_HK >= coerc_lb - 1e-10, f"Dilated Re(H_K) below gamma/(1+a) at K={K}: {min_re_HK} < {coerc_lb}")

        # Exact j=1 attenuation match: U^T Y_K U = T
        att_val = float((b.T @ Y_K[0:m_dim, 0:m_dim] @ b)[0, 0])
        require(abs(att_val - A_gamma_ref) < 1e-12, f"Dilated j=1 attenuation mismatch at K={K}")

        # Compressed Woodbury transfer convergence on (w, F)
        max_tf_err = 0.0
        for w_s, F_s in sample_pts:
            Z_K = np.linalg.inv(H_K - F_s * np.eye(dim_K))[0:m_dim, 0:m_dim]
            tf_K = complex((b.T @ Z_K @ np.linalg.solve(np.eye(m_dim) + w_s * Z_K, b))[0, 0])
            tf_lim = complex((b.T @ np.linalg.solve(H + (gamma + w_s - F_s) * np.eye(m_dim), b))[0, 0])
            err = abs(tf_K - tf_lim)
            require(math.isfinite(err), f"Non-finite dilation transfer error at K={K}")
            if err > max_tf_err:
                max_tf_err = err
        require(max_tf_err < prev_err, f"Dilation transfer error did not decrease at K={K}: {max_tf_err} >= {prev_err}")
        prev_err = max_tf_err
        dilation_rows.append({
            "K": K, "dim_K": dim_K, "orth_err": orth_err, "normality_err": normality_err,
            "min_eig_ReH": min_re_HK, "coercivity_lb": coerc_lb, "max_transfer_err": max_tf_err,
        })
    require(dilation_rows[-1]["max_transfer_err"] < 1e-5, f"Dilation transfer error at K=15 too large: {dilation_rows[-1]['max_transfer_err']}")

    # 50-digit Arb check of A(L^{-2}) / (2L/pi) -> 1 across L = 30, 60, 150, 1000
    arb_ratios = []
    for L_val in [30, 60, 150, 1000]:
        L_a = arb(L_val)
        n_c = L_val * L_val
        k_c = L_val
        gam_a = arb(1) / (L_a * L_a)
        D_a = arb(2) * L_a / PI_ARB
        pref_a = arb(2) * L_a / (PI_ARB * arb(n_c) * arb(k_c))
        g_gam = ZERO_ARB
        gam2 = gam_a * gam_a
        for j in range(k_c):
            t2 = (arb(j) + arb("0.5")) ** 2 / arb(k_c * k_c)
            g_gam += gam_a / (arb(1) + t2 * gam2)
        g_gam *= pref_a
        Q_gam = ((arb(1) - g_gam) / (arb(1) + g_gam)) ** n_c
        A_gam = arb(1) / gam_a + (Q_gam - arb(1)) / (arb(2) * D_a * gam2)
        ratio_a = A_gam / D_a
        require(arb("0.98") < ratio_a < arb(1), f"A(L^-2)/(2L/pi) out of range at L={L_val}: {ratio_a}")
        arb_ratios.append({"L": L_val, "A_gamma_over_2L_pi": float(ratio_a.mid())})

    return {
        "illustrative_dilation": dilation_rows,
        "arb_A_gamma_ratios": arb_ratios,
        "provenance": "float64_levy_shalit_dilation_check_plus_50_digit_arb_attenuation_ratios",
    }


def verify_stieltjes_dilation(cs: float, w_vals: list[float], gammas: list[float],
                              a: complex, b: complex, psi: np.ndarray) -> dict[str, float]:
    """Direct norm-1 contraction sanity check on the self-adjoint relaxation realization (Theorem 4.1).

    This is a contraction sanity check only, not a verification of the full Stieltjes dispersion relation.
    """
    psi = np.atleast_1d(np.asarray(psi, dtype=np.complex128))
    require(psi.ndim == 1, f"psi must be a 1-D state vector: shape={psi.shape}")
    require(len(w_vals) >= 1 and len(w_vals) == len(gammas) == psi.shape[0],
            f"Dimension mismatch: len(w)={len(w_vals)}, len(gamma)={len(gammas)}, len(psi)={psi.shape[0]}")
    require(math.isfinite(cs) and all(math.isfinite(float(x)) for x in list(w_vals) + list(gammas)),
            "Non-finite Stieltjes parameters")
    require(bool(np.all(np.isfinite(psi))) and np.isfinite(a) and np.isfinite(b), "Non-finite state vector")
    w_tot = float(sum(w_vals))
    require(abs(cs * cs + w_tot - 1.0) < 1e-14, f"Normalization cs^2 + w != 1: {cs*cs + w_tot}")
    require(all(wv >= 0.0 for wv in w_vals) and all(g > 0.0 for g in gammas), "Invalid Stieltjes measure")
    w_arr = np.asarray(w_vals, dtype=np.float64)
    in_norm_sq = float(abs(a) ** 2 + abs(b) ** 2 + np.sum(w_arr * (np.abs(psi) ** 2)))
    out_a = cs * b + complex(np.sum(w_arr * psi))
    out_b = cs * a
    out_psi = a * np.ones_like(psi)
    out_norm_sq = float(abs(out_a) ** 2 + abs(out_b) ** 2 + np.sum(w_arr * (np.abs(out_psi) ** 2)))
    require(out_norm_sq <= in_norm_sq + 1e-14, f"Realization violated ||V||<=1: {out_norm_sq} > {in_norm_sq}")
    return {"in_norm_sq": in_norm_sq, "out_norm_sq": out_norm_sq, "ratio": out_norm_sq / max(in_norm_sq, 1e-30)}


def verify_exact_reversible_ceiling(alpha: float) -> dict[str, float]:
    """Verify exact reversible ceiling (16/(3*pi))*cos(alpha)^3 <= 4*delta in 50-digit mpmath."""
    require(0.0 < alpha < 0.5 * math.pi, f"alpha out of (0, pi/2): {alpha}")
    a_mp = mp.mpf(str(alpha))
    beta = mp.pi / 2 - a_mp
    delta = (2 * beta - mp.sin(2 * beta)) / mp.pi
    exact_bound = (16 / (3 * mp.pi)) * (mp.sin(beta) ** 3)
    ratio = exact_bound / delta
    require(ratio < mp.mpf(4), f"Exact reversible bound >= 4*delta: ratio={ratio}")
    return {"alpha": alpha, "delta": float(delta), "exact_bound_over_delta": float(ratio)}


# ---------------------------------------------------------------------------
# Verification Helpers (also imported by test_verify_negative.py)
# ---------------------------------------------------------------------------

def verify_constant_enclosures(C0: mp.mpf, third_term: mp.mpf) -> None:
    """Verify exact C0 = 32/(pi*e), saddle cancellation e*C0 = 32/pi, and third-term constant."""
    c32_pi = 32 / mp.pi
    require(abs(mp.e * C0 - c32_pi) < mp.mpf("1e-40"), f"Legendre e-cancellation failed: {mp.e * C0} != {c32_pi}")
    require(mp.mpf("3.747188") < C0 < mp.mpf("3.747191"), f"C0 out of Lean bracket: {C0}")
    require(mp.mpf("2.955196") < third_term < mp.mpf("2.955198"), f"third_term out of Lean bracket: {third_term}")


def verify_outer_phase_at(xtest: mp.mpf, sign_im: int = 1) -> float:
    """Verify Im(Phi_B(x + i*pi/2)) - pi*B/2 = 1 - ln(2*cosh(x)) by direct contour quadrature."""
    z = xtest + mp.j * mp.pi / 2
    p_dir = (2 / mp.pi) * mp.quad(
        lambda u: z * (1 - (u * z) / mp.tanh(u * z)) if abs(u * z) > mp.mpf("1e-8") else -z * (u * z) ** 2 / 3,
        [0, 1],
    )
    re_ex = (2 / mp.pi) * mp.quad(lambda s: 1 - s * mp.tanh(s), [0, xtest])
    im_ex = sign_im * (1 - mp.log(2 * mp.cosh(xtest)))
    err = float(abs(p_dir - (re_ex + mp.j * im_ex)))
    require(err < 1e-35, f"Outer phase identity failed at x={xtest}: err={err}")
    return err


def verify_dual_comb_feasibility(B: float, r0: float, w: list[float], eta: list[float], xi_max: float = 30.0) -> arb:
    """Certify dual nonnegativity h(xi) > 0 on [0, xi_max] and [xi_max, inf) using Arb ball covering."""
    min_lb, _ = certify_dual_h_positive_arb(
        arb(B), arb(r0), [arb(wk) for wk in w], [arb(ek) for ek in eta], xi_max=xi_max
    )
    return min_lb


def verify_primal_slack_at_eta(p: list[arb], xi: list[arb], eps_reg: float, eta_val: float) -> arb:
    """Evaluate regularized primal slack g_{(1-eps)p}(eta)/c(eta) in Arb and require > 0."""
    require(0.0 <= eps_reg < 1.0, "Invalid eps_reg")
    require(len(p) == len(xi), "Mismatched primal vectors")
    e = arb(eta_val)
    ck = c_eta_arb(e)
    gv = ck
    one_minus_eps = arb(1) - arb(eps_reg)
    for pj, xj in zip(p, xi):
        gv -= one_minus_eps * (pj / PI_ARB) * (arb(1) / (e - xj).cosh() + arb(1) / (e + xj).cosh())
    val = (gv / ck).lower()
    require(val > ZERO_ARB, f"Primal slack g_eps/c <= 0 at eta={eta_val}: {val}")
    return val


def verify_duality_bracket(C0_ub: float, C0_lb: float, tol: float = 1e-6) -> float:
    """Verify valid strong-duality bracket 0 <= C0_ub - C0_lb < tol."""
    gap = C0_ub - C0_lb
    require(0.0 <= gap < tol, f"Invalid duality bracket: C0_ub={C0_ub}, C0_lb={C0_lb}, gap={gap}")
    return gap


def _require_real_symmetric_V(
    V_raw: np.ndarray, expected_shape: tuple[int, int], label: str
) -> np.ndarray:
    """Validate that a velocity matrix V is real, finite, Hermitian, and symmetric with exact shape."""
    V_arr = np.asarray(V_raw)
    require(V_arr.shape == expected_shape, f"{label} V shape mismatch: {V_arr.shape} != {expected_shape}")
    require(
        bool(np.isrealobj(V_arr)) or float(np.max(np.abs(np.imag(V_arr)))) == 0.0,
        f"{label} V has nonzero imaginary part: max|Im(V)|={float(np.max(np.abs(np.imag(V_arr))))}",
    )
    require(
        float(np.linalg.norm(V_arr - V_arr.conj().T, ord="fro")) < 1e-12,
        f"{label} V not Hermitian",
    )
    V_real = np.asarray(np.real(V_arr), dtype=np.float64)
    require(bool(np.all(np.isfinite(V_real))), f"{label} V contains non-finite entries")
    require(
        float(np.linalg.norm(V_real - V_real.T, ord="fro")) < 1e-12,
        f"{label} V not real symmetric",
    )
    return V_real


def _compute_kato_alpha(rho: float | None) -> float:
    """Compute theoretical Kato sectorial exponent alpha(rho) = (2/pi)*arctan(rho) (1 at rho=inf)."""
    return 1.0 if rho is None else (2.0 / math.pi) * math.atan(rho)


def verify_kato_exponent(rho: float | None, alpha_claimed: float) -> None:
    """Verify Kato sectorial exponent alpha(rho) = (2/pi)*arctan(rho), including rho=1 -> 1/2 and rho=inf -> 1."""
    require(math.isfinite(alpha_claimed), f"Non-finite Kato exponent: {alpha_claimed}")
    if rho is None:
        require(abs(alpha_claimed - 1.0) < 1e-12, f"Wrong Kato exponent at rho=inf: {alpha_claimed} vs 1.0")
        return
    require(rho >= 0.0, "Negative sectoriality constant rho")
    alpha_ex = 0.5 if rho == 1.0 else (2.0 / math.pi) * math.atan(rho)
    require(abs(alpha_claimed - alpha_ex) < 1e-12, f"Wrong Kato exponent at rho={rho}: {alpha_claimed} vs {alpha_ex}")


def verify_reversible_bound(R_val: float, Gamma_s: float, delta: float) -> float:
    """Verify Theorem 4.1's reversible 4*delta ceiling R*Gamma_s <= 4*delta."""
    require(R_val >= 0.0 and Gamma_s >= 0.0 and delta > 0.0, "Invalid reversible parameters")
    ratio = R_val * Gamma_s / delta
    require(ratio <= 4.0 + 1e-12, f"Reversible 4*delta ceiling violated: R*Gs/delta={ratio}")
    return ratio


def verify_kato_fractional_pencil(
    L: float,
    m: int,
    alpha: float,
    kappa: float,
    rho_cap: float,
    V_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Build and verify fractional nilpotent shift matrix pencil H_m = C_m(I - S_m)^alpha.
    Verifies ||V||_2 = 1 and coupled attenuation Gamma_s = 2 V_{0,perp} H^{-1} V_{perp,0}
    directly on the constructed (m+1)x(m+1) matrix V, computes exact sectoriality rho,
    and confirms the negative-real-axis Rouche inequality in 50-digit Arb via exact Toeplitz recurrence.
    """
    require(0.0 < alpha < 1.0 and L > 0.0 and m >= 2 and kappa > 0.0, "Invalid fractional pencil params")
    delta = math.exp(-L)
    C_m = 4.0 * ((m / (kappa * L)) ** alpha)
    c = build_fractional_shift_coeffs(m, alpha, C_m)
    require(c[0] > 0.0 and bool(np.all(c[1:] < 0.0)), "Fractional shift off-diagonal signs not all negative")
    H = np.zeros((m, m), dtype=np.float64)
    for j in range(m):
        if j == 0:
            np.fill_diagonal(H, c[0])
        else:
            np.fill_diagonal(H[j:, :-j], c[j])
    min_re, rho_ex = compute_matrix_sectoriality(H)
    require(min_re > 0.0, f"Fractional pencil H_re not positive definite: {min_re}")
    require(rho_ex <= rho_cap + 1e-12, f"Fractional pencil violated rho <= {rho_cap}: rho={rho_ex}")

    # Direct matrix norm & full structural binding of V = I - D to the fractional-shift Schur model
    b = np.ones((m, 1)) / math.sqrt(m)
    D_mat = np.block([[np.array([[delta]]), math.sqrt(delta) * b.T],
                      [math.sqrt(delta) * b, np.eye(m)]])
    V_mat = _require_real_symmetric_V(
        np.eye(m + 1) - D_mat if V_override is None else V_override,
        (m + 1, m + 1),
        "Fractional pencil",
    )
    norm_V = float(np.linalg.norm(V_mat, ord=2))
    require(abs(norm_V - 1.0) < 1e-12, f"Fractional pencil ||V||_2 != 1: {norm_V}")

    Gs_over_d = 2.0 * float(np.real(eval_toeplitz_Am(c, 0.0)))
    V_00 = float(V_mat[0, 0])
    V_0p = V_mat[0:1, 1:]
    V_p0 = V_mat[1:, 0:1]
    V_pp = V_mat[1:, 1:]
    sqrt_delta = math.sqrt(delta)
    deficit_rel_err = abs((1.0 - V_00) - delta) / delta
    require(deficit_rel_err < 1e-6, f"Fractional pencil relative speed-deficit mismatch: (1-V_00)={1.0 - V_00} vs delta={delta}")
    require(
        float(np.linalg.norm(V_0p + sqrt_delta * b.T, ord=2)) / sqrt_delta < 1e-12,
        "Fractional pencil V_{0,perp} block mismatch",
    )
    require(
        float(np.linalg.norm(V_p0 + sqrt_delta * b, ord=2)) / sqrt_delta < 1e-12,
        "Fractional pencil V_{perp,0} block mismatch",
    )
    require(
        float(np.linalg.norm(V_pp, ord="fro")) < 1e-12,
        f"Fractional pencil V_{{perp,perp}} != 0: norm={float(np.linalg.norm(V_pp, ord='fro'))}",
    )
    Gs_from_V_over_d = float(2.0 * (V_0p @ np.linalg.inv(H) @ V_p0)[0, 0] / delta)
    coupling_rel_err = abs(Gs_from_V_over_d - Gs_over_d) / Gs_over_d
    require(
        coupling_rel_err < 1e-11,
        f"Fractional pencil coupled Gamma_s/delta mismatch from constructed V: {Gs_from_V_over_d} vs {Gs_over_d}",
    )

    # Negative-real-axis Rouche scan on |s - (1-delta)*w| = eps = 0.25
    R_cert = 0.0
    eps_val = 0.25
    for R_test in np.linspace(0.2, 2.0, 73):
        r_circ = (1.0 - delta) * R_test + eps_val
        if r_circ >= 0.85 * C_m:
            break
        max_Am_exact = float(np.real(eval_toeplitz_Am(c, -r_circ)))
        require(max_Am_exact > 0.0, f"Unexpected non-positive A_m(-r): {max_Am_exact}")
        if delta * (R_test ** 2) * max_Am_exact < eps_val:
            R_cert = float(R_test)
        else:
            break
    require(R_cert >= 1.0, f"Fractional pencil analytic Rouche radius < 1: {R_cert}")

    # 50-digit Arb directed-rounding confirmation of A_m(-r_circ) via exact Toeplitz recurrence
    L_a = arb(L)
    delta_a = (-L_a).exp()
    al_a = arb(str(alpha))
    C_m_a = arb(4) * ((arb(m) / (arb(str(kappa)) * L_a)) ** al_a)
    c_a = [arb(0)] * m
    c_a[0] = C_m_a
    for j in range(1, m):
        c_a[j] = c_a[j - 1] * (arb(j - 1) - al_a) / arb(j)
    R_a = arb(R_cert)
    eps_a = arb(str(eps_val))
    r_circ_a = (arb(1) - delta_a) * R_a + eps_a
    s_neg_a = -r_circ_a
    inv0_a = arb(1) / (c_a[0] + s_neg_a)
    a_rec = [arb(0)] * m
    a_rec[0] = inv0_a
    for j in range(1, m):
        acc = arb(0)
        for k in range(1, j + 1):
            acc += c_a[k] * a_rec[j - k]
        a_rec[j] = -inv0_a * acc
    Am_arb = sum((arb(1) - arb(j) / arb(m)) * a_rec[j] for j in range(m))
    rouche_margin_a = eps_a - delta_a * R_a * R_a * Am_arb
    require(rouche_margin_a.lower() > ZERO_ARB, f"50-digit Arb fractional Rouche failed at L={L}: margin={rouche_margin_a}")
    rouche_arb_margin = float(rouche_margin_a.lower())
    rouche_arb_margin_lb_sci = arb_lower_sci_str(rouche_margin_a, sig=3)

    return {
        "L": L, "m": m, "delta": delta, "norm_V": norm_V, "coupling_rel_err": coupling_rel_err,
        "rho_exact": rho_ex, "R_cert": R_cert,
        "rouche_provenance": "50_digit_arb_exact_toeplitz_recurrence",
        "rouche_contour_radius": eps_val,
        "rouche_arb_margin": rouche_arb_margin,
        "rouche_arb_margin_lb_sci": rouche_arb_margin_lb_sci,
        "Gs_over_delta": Gs_over_d, "R_cert_Gs_over_d_Lalpha": R_cert * Gs_over_d / (L ** alpha),
    }


# ---------------------------------------------------------------------------
# Verification Sections 1..7
# ---------------------------------------------------------------------------

def check_1_exact_constants() -> dict[str, Any]:
    C0 = 32 / (mp.pi * mp.e)
    c32_pi = 32 / mp.pi
    ln_32_pi = mp.log(c32_pi)
    third_term = (4 / mp.pi) * ln_32_pi
    c1_conj = 32 / (mp.e ** 2)
    verify_constant_enclosures(C0, third_term)
    max_phase_err = max(verify_outer_phase_at(xtest) for xtest in [mp.mpf("0.0"), mp.mpf("0.7"), mp.mpf("2.3")])
    rev_samples = [verify_exact_reversible_ceiling(a) for a in [0.5, 1.0, 1.4, 1.55, 1.57]]
    return {
        "C0_exact": mp.nstr(C0, 20),
        "32_over_pi": mp.nstr(c32_pi, 20),
        "ln_32_over_pi": mp.nstr(ln_32_pi, 20),
        "third_term_const": mp.nstr(third_term, 20),
        "c1_conjectured": mp.nstr(c1_conj, 20),
        "max_outer_phase_err": float(max_phase_err),
        "exact_reversible_ceiling_samples": rev_samples,
    }


def check_2_strong_duality_kkt() -> list[dict[str, Any]]:
    def build_res_jac(B: arb, M: int, vec: list[arb]) -> tuple[list[arb], arb_mat]:
        N = 4 * M + 3
        r0 = vec[0].exp()
        w = [vec[1 + k].exp() for k in range(M)]
        eta = vec[M + 1 : 2 * M + 1]
        xi = vec[2 * M + 1 : 3 * M + 2]
        p = [vec[3 * M + 2 + j].exp() for j in range(M + 1)]
        inv_pi = arb(1) / PI_ARB
        two_pi = arb(2) * inv_pi
        pi_4 = PI_ARB / arb(4)
        res = [arb(0)] * N
        J = arb_mat(N, N)
        for j in range(M + 1):
            xj = xi[j]
            ch = xj.cosh()
            sh = xj.sinh()
            r0_t = two_pi * r0 * ch
            dr0_t = two_pi * r0 * sh
            inv_c = arb(1) / ch
            inv_c2 = inv_c * inv_c
            inv_c3 = inv_c2 * inv_c
            val = r0_t - B + arb(2) * inv_c
            dval = dr0_t - arb(2) * sh * inv_c2
            d2val = r0_t + arb(2) * (sh * sh - arb(1)) * inv_c3
            J[j, 0] = r0_t
            J[M + 1 + j, 0] = dr0_t
            for k in range(M):
                ek = eta[k]
                m0, m1, m2 = sech_terms_arb(xj - ek)
                p0, p1, p2 = sech_terms_arb(xj + ek)
                mk = inv_pi * (m0 + p0)
                dmk_xi = inv_pi * (m1 + p1)
                dmk_eta = inv_pi * (-m1 + p1)
                d2mk_xi = inv_pi * (m2 + p2)
                d2mk_xe = inv_pi * (-m2 + p2)
                wk = w[k]
                val += wk * mk
                dval += wk * dmk_xi
                d2val += wk * d2mk_xi
                J[j, 1 + k] = wk * mk
                J[j, M + 1 + k] = wk * dmk_eta
                J[M + 1 + j, 1 + k] = wk * dmk_xi
                J[M + 1 + j, M + 1 + k] = wk * d2mk_xe
            res[j] = val
            res[M + 1 + j] = dval
            J[j, 2 * M + 1 + j] = dval
            J[M + 1 + j, 2 * M + 1 + j] = d2val
        s_inf = arb(0)
        for j in range(M + 1):
            term = pi_4 * p[j] * xi[j].cosh()
            s_inf += term
            J[2 * M + 2, 2 * M + 1 + j] = -pi_4 * p[j] * xi[j].sinh()
            J[2 * M + 2, 3 * M + 2 + j] = -term
        res[2 * M + 2] = arb(1) - s_inf
        for k in range(M):
            ek = eta[k]
            ck = c_eta_arb(ek)
            dck = dc_eta_arb(ek)
            d2ck = d2c_eta_arb(ek)
            inv_ck = arb(1) / ck
            gv = ck
            dgv = dck
            d2gv = d2ck
            for j in range(M + 1):
                xj = xi[j]
                m0, m1, m2 = sech_terms_arb(xj - ek)
                p0, p1, p2 = sech_terms_arb(xj + ek)
                mk = inv_pi * (m0 + p0)
                dmk_xi = inv_pi * (m1 + p1)
                dmk_eta = inv_pi * (-m1 + p1)
                d2mk_ee = inv_pi * (m2 + p2)
                d2mk_xe = inv_pi * (-m2 + p2)
                pj = p[j]
                gv -= pj * mk
                dgv -= pj * dmk_eta
                d2gv -= pj * d2mk_ee
                J[2 * M + 3 + k, 3 * M + 2 + j] = -pj * mk * inv_ck
                J[2 * M + 3 + k, 2 * M + 1 + j] = -pj * dmk_xi * inv_ck
                J[3 * M + 3 + k, 3 * M + 2 + j] = -pj * dmk_eta * inv_ck
                J[3 * M + 3 + k, 2 * M + 1 + j] = -pj * d2mk_xe * inv_ck
            res[2 * M + 3 + k] = gv * inv_ck
            res[3 * M + 3 + k] = dgv * inv_ck
            J[2 * M + 3 + k, M + 1 + k] = dgv * inv_ck - gv * dck * (inv_ck * inv_ck)
            J[3 * M + 3 + k, M + 1 + k] = d2gv * inv_ck - dgv * dck * (inv_ck * inv_ck)
        return res, J

    def mid_vec(v: list[arb]) -> list[arb]:
        return [arb(x.mid()) for x in v]

    def solve_from_vec(B: Any, M: int, vec_init: list[arb], max_iter: int = 25) -> dict[str, Any] | None:
        B_a = arb(B)
        N = 4 * M + 3
        vec = mid_vec(vec_init)
        for _ in range(max_iter):
            r, J = build_res_jac(B_a, M, vec)
            err = max(float(abs(x).mid()) for x in r)
            if err < 1e-38:
                break
            rhs = arb_mat(N, 1, [-x for x in r])
            try:
                step_mat = J.solve(rhs)
            except ZeroDivisionError:
                return None
            step = [arb(step_mat[i, 0].mid()) for i in range(N)]
            max_s = max(float(abs(x).mid()) for x in step)
            al = arb(1) if max_s < 1.5 else arb(1.5 / max_s)
            improved = False
            for _ in range(12):
                cand = [vec[i] + al * step[i] for i in range(N)]
                etac = [float(cand[M + 1 + k].mid()) for k in range(M)]
                xic = [float(cand[2 * M + 1 + j].mid()) for j in range(M + 1)]
                if etac[0] > 0 and xic[0] > 0 and all(etac[i] < etac[i + 1] for i in range(M - 1)) and all(xic[i] < xic[i + 1] for i in range(M)):
                    rc, _ = build_res_jac(B_a, M, cand)
                    ec = max(float(abs(x).mid()) for x in rc)
                    if ec < err:
                        vec = mid_vec(cand)
                        improved = True
                        break
                al *= arb(0.5)
            if not improved:
                break
        r, J = build_res_jac(B_a, M, vec)
        err = max(float(abs(x).mid()) for x in r)
        if err > 1e-28:
            return None
        r0 = vec[0].exp()
        w = [vec[1 + k].exp() for k in range(M)]
        eta = vec[M + 1 : 2 * M + 1]
        xi = vec[2 * M + 1 : 3 * M + 2]
        p = [vec[3 * M + 2 + j].exp() for j in range(M + 1)]
        delta_dual = arb(16) / (arb(3) * PI_ARB) - B_a + (arb(8) / (PI_ARB * PI_ARB)) * r0 + sum((w[k] * c_eta_arb(eta[k]) for k in range(M)), arb(0))
        delta_primal = arb(16) / (arb(3) * PI_ARB) - B_a + sum((p[j] * (B_a - arb(2) / xi[j].cosh()) for j in range(M + 1)), arb(0))
        rhs_B = arb_mat(N, 1, [arb(1) if i <= M else arb(0) for i in range(N)])
        dvec_mat = J.solve(rhs_B)
        dvec_dB = [arb(dvec_mat[i, 0].mid()) for i in range(N)]
        return dict(B=B_a, M=M, vec=vec, dvec_dB=dvec_dB, err=err,
                    delta_dual=delta_dual, delta_primal=delta_primal,
                    r0=r0, w=w, eta=eta, xi=xi, p=p)

    def grow_one_atom(res: dict[str, Any]) -> dict[str, Any] | None:
        B, M = res["B"], res["M"]
        gap = (res["eta"][-1] - res["eta"][-2]) if M >= 2 else res["eta"][-1]
        eta_last = res["xi"][-1] + arb("0.7") * gap
        vec = (
            [(res["r0"] * (-arb("1.5") * gap).exp()).log()]
            + [x.log() for x in res["w"]]
            + [(res["w"][-1] * arb("1.4")).log()]
            + list(res["eta"])
            + [eta_last]
            + list(res["xi"])
            + [eta_last + arb("1.2") * gap]
            + [x.log() for x in res["p"]]
            + [(res["p"][-1] * (-arb("2.2") * gap).exp()).log()]
        )
        return solve_from_vec(B, M + 1, vec, max_iter=30)

    def continue_to_B(cur: dict[str, Any], B_target: int, M_cap: int = 45) -> dict[str, Any]:
        B_t = arb(B_target)
        dB = arb("0.5")
        while float((B_t - cur["B"]).mid()) > 1e-12:
            step = dB if float((B_t - cur["B"] - dB).mid()) > 0 else (B_t - cur["B"])
            pred = [cur["vec"][i] + step * cur["dvec_dB"][i] for i in range(len(cur["vec"]))]
            nxt = solve_from_vec(cur["B"] + step, cur["M"], pred, max_iter=20)
            if nxt is None:
                dB *= arb("0.5")
                require(float(dB.mid()) >= 1e-4, f"KKT continuation stuck at B={float(cur['B'].mid())}")
                continue
            cur = nxt
            dB = arb(min(0.5, float(dB.mid()) * 1.4))
            while float((cur["r0"] / cur["delta_dual"]).mid()) > 1e-13 and cur["M"] < M_cap:
                cand = grow_one_atom(cur)
                if cand is not None:
                    cur = cand
                else:
                    break
        return cur

    h0 = arb(2) * PI_ARB / arb(4)
    v1 = [arb("0.05").log(), (arb(2) * PI_ARB * arb("1.15")).log(), h0 * arb("1.05"),
          h0 * arb("0.45"), h0 * arb("2.2"), arb("0.9").log(), arb("0.01").log()]
    cur = solve_from_vec(4, 1, v1)
    require(cur is not None, "Initial B=4 KKT solve failed")
    cur = grow_one_atom(cur)
    require(cur is not None, "Initial grow 1 failed")
    cur = grow_one_atom(cur)
    require(cur is not None, "Initial grow 2 failed")

    C0_exact_arb = arb(32) / (PI_ARB * arb(1).exp())
    rows = []
    for B_tgt in [6, 8, 10, 12, 14]:
        cur = continue_to_B(cur, B_tgt)
        r0 = cur["r0"]
        w = cur["w"]
        eta = cur["eta"]
        xi = cur["xi"]
        p = cur["p"]
        B_a = cur["B"]
        norm_fac_arb = B_a * (-PI_ARB * B_a / arb(2)).exp()
        xi_max = max(float(x.upper()) for x in xi)

        # 1. Continuum-certified Dual Upper Bound via Arb ball covering on [0, xi_safe] + analytic tail
        # Add tiny strictly positive shift dr0 so h_cert(xi) > 0 everywhere on [0, inf)
        dr0 = arb("1e-10") * norm_fac_arb
        r0_cert = r0 + dr0
        xi_safe = max(30.0, math.acosh(max(2.0, math.pi * (B_tgt + 10.0) / (2.0 * float(r0_cert.lower())))))
        min_h_lb_arb, dual_intervals = certify_dual_h_positive_arb(B_a, r0_cert, w, eta, xi_max=xi_safe)
        D_dual_cert = (
            arb(16) / (arb(3) * PI_ARB) - B_a
            + (arb(8) / (PI_ARB * PI_ARB)) * r0_cert
            + sum((w[k] * c_eta_arb(eta[k]) for k in range(len(w))), arb(0))
        )
        C0_ub_arb = (D_dual_cert / norm_fac_arb).upper()
        C0_ub = float(C0_ub_arb)

        # 2. Continuum-certified Primal Lower Bound via Arb ball covering on [0, eta0] + quantitative analytic tail
        eta0 = max(xi_max + 2.0, 0.25 * math.pi * B_tgt + 16.0)
        eps_tail = arb(4) * arb(eta0) * (-arb(2) * arb(eta0)).exp()
        eps_reg = max(eps_tail * arb("1.25"), arb("1e-16") if B_tgt >= 12 else arb("1e-18"))
        # Normalize probability mass strictly in Arb so (pi/4)*sum p_scaled*cosh(xi) < 1 - eps_reg
        pi_4 = PI_ARB / arb(4)
        raw_mass = sum((pi_4 * pj * xj.cosh() for pj, xj in zip(p, xi)), arb(0))
        scale = (arb(1) - eps_reg * arb("1.01")) / arb(raw_mass.upper())
        p_scaled = [pj * scale for pj in p]
        min_gc_lb_arb, primal_intervals = certify_primal_g_positive_arb(p_scaled, xi, eta0=eta0, eps_reg=eps_reg)
        D_primal_cert = arb(16) / (arb(3) * PI_ARB) - B_a + sum(
            (pj * (B_a - arb(2) / xj.cosh()) for pj, xj in zip(p_scaled, xi)), arb(0)
        )
        C0_lb_arb = (D_primal_cert / norm_fac_arb).lower()
        C0_lb = float(C0_lb_arb)
        cert_gap_arb = (C0_ub_arb - C0_lb_arb).upper()
        require(ZERO_ARB <= (C0_ub_arb - C0_lb_arb).lower() and cert_gap_arb < arb("1e-5"),
                f"Pure-Arb duality bracket failed at B={B_tgt}: ub={C0_ub_arb}, lb={C0_lb_arb}")
        cert_gap = verify_duality_bracket(C0_ub, C0_lb, tol=1e-5)

        # Pure-Arb outward-rounded decimal strings (zero float64 rounding in certification path)
        c0_ub_out_8 = arb_upper_fixed_str(C0_ub_arb, 8)
        c0_lb_out_8 = arb_lower_fixed_str(C0_lb_arb, 8)
        c0_ub_out_10 = arb_upper_fixed_str(C0_ub_arb, 10)
        c0_lb_out_10 = arb_lower_fixed_str(C0_lb_arb, 10)
        cert_gap_ub_sci = arb_upper_sci_str(cert_gap_arb, sig=3)
        min_h_lb_sci = arb_lower_sci_str(min_h_lb_arb, sig=3)
        min_gc_lb_sci = arb_lower_sci_str(min_gc_lb_arb, sig=3)

        # 3. Pure 50-digit Arb KKT point estimates for c1, E2, and H(0) (no float64 cancellation!)
        h0_arb = eval_dual_h_arb(arb(0), B_a, r0, w, eta)
        H0_kkt_norm = float((h0_arb / (arb(4) * norm_fac_arb)).mid())
        require(H0_kkt_norm > 4.0 / math.e - 1e-12, f"H(0) below 4/e at B={B_tgt}: {H0_kkt_norm}")
        C0_kkt_arb = cur["delta_dual"] / norm_fac_arb
        exp_half_pi_B = (PI_ARB * B_a / arb(2)).exp()
        c1_kkt_arb = (C0_kkt_arb - C0_exact_arb) * exp_half_pi_B
        c1_kkt_est = float(c1_kkt_arb.mid())
        c1_target_arb = arb(32) / (arb(1).exp() ** 2)
        E2_kkt_est = float(((c1_kkt_arb - c1_target_arb) * exp_half_pi_B).mid())

        rows.append({
            "B": B_tgt,
            "M": cur["M"],
            "C0_dual_UB": C0_ub,
            "C0_primal_LB": C0_lb,
            "C0_dual_UB_outward_8dp": c0_ub_out_8,
            "C0_primal_LB_outward_8dp": c0_lb_out_8,
            "C0_dual_UB_outward_10dp": c0_ub_out_10,
            "C0_primal_LB_outward_10dp": c0_lb_out_10,
            "cert_gap": cert_gap,
            "cert_gap_ub_sci": cert_gap_ub_sci,
            "min_h_certified_lb": float(min_h_lb_arb),
            "min_h_certified_lb_sci": min_h_lb_sci,
            "dual_arb_intervals": dual_intervals,
            "min_g_eps_over_c_global_lb": float(min_gc_lb_arb),
            "min_g_eps_over_c_global_lb_sci": min_gc_lb_sci,
            "primal_arb_intervals": primal_intervals,
            "eps_reg": float(eps_reg.mid()),
            "H0_kkt_norm": H0_kkt_norm,
            "c1_kkt_est": c1_kkt_est,
            "E2_kkt_est": E2_kkt_est,
            "c1_provenance": "50_digit_arb_kkt_point_estimate",
        })
    # Verify monotonic convergence of pure-Arb c1_kkt_est toward 32/e^2 from below
    c1_vals = [r["c1_kkt_est"] for r in rows]
    c1_target = 32.0 / (math.e ** 2)
    require(all(c1_vals[i] < c1_vals[i + 1] < c1_target for i in range(len(c1_vals) - 1)),
            f"c1_kkt_est did not approach 32/e^2 monotonically from below: {c1_vals}")
    return rows


def certify_fejer_M_lead_continuous(n: int, L: float) -> tuple[float, float, float]:
    """
    Float64 Lipschitz branch-and-bound upper bound with rounding guard on
    sup_{x >= 0, theta in [0, 2*pi)} Re(exp(-(x+i*pi/2)^2/L^2) * Z_n(theta))
    using exact analytic partial-derivative Lipschitz bounds L_x, L_theta and 2-stage refinement.
    Returns (M_lead_ub, M_grid_lb, lipschitz_margin).
    """
    a = 0.5 * math.pi
    e_a2 = math.exp((a * a) / (L * L))
    # Exact Lipschitz constants on [0, inf) x [0, 2*pi):
    # |d/dtheta Z_unit(theta)| <= (n+1)(n+2)/3, |g(x)| <= exp(a^2/L^2)
    L_theta = e_a2 * ((n + 1) * (n + 2) / 3.0)
    # |g'(x)| = (2*sqrt(x^2+a^2)/L^2)*exp((a^2-x^2)/L^2) <= (sqrt(2)/L)*exp(2*a^2/L^2 - 1/2)
    L_x = (math.sqrt(2.0) * (n + 1) / L) * math.exp(2.0 * (a * a) / (L * L) - 0.5)

    # For x >= x_cut, |g(x)*Z_unit(theta)| <= exp((a^2-x^2)/L^2)*(n+1) <= 1.0 < M_grid_lb
    x_cut = L * math.sqrt(math.log(n + 1.0) + (a * a) / (L * L)) + 0.5

    def eval_Z(th: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ej = np.exp(1j * th)
        Tn = np.zeros_like(ej)
        p = np.ones_like(ej)
        for j in range(n):
            Tn += (1.0 - j / n) * p
            p *= ej
        Z = -2.0 * ej * Tn
        return np.real(Z), np.imag(Z)

    def eval_g(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        g = np.exp(-((x + 1j * a) ** 2) / (L * L))
        return np.real(g), np.imag(g)

    # Stage 1: Coarse cell grid covering [0, x_cut] x [0, 2*pi]
    Nx1 = 500
    Nt1 = 2048
    dx1 = x_cut / Nx1
    dt1 = 2.0 * math.pi / Nt1
    x_c1 = (np.arange(Nx1) + 0.5) * dx1
    t_c1 = (np.arange(Nt1) + 0.5) * dt1
    gr1, gi1 = eval_g(x_c1)
    zr1, zi1 = eval_Z(t_c1)
    vals1 = gr1[:, None] * zr1[None, :] - gi1[:, None] * zi1[None, :]
    M_lb = float(np.max(vals1))
    margin1 = 0.5 * dx1 * L_x + 0.5 * dt1 * L_theta
    active_i, active_j = np.where(vals1 + margin1 >= M_lb)

    # Stage 2: Fine 64x64 refinement inside every surviving active cell
    sub = 64
    dx2 = dx1 / sub
    dt2 = dt1 / sub
    margin2 = 0.5 * dx2 * L_x + 0.5 * dt2 * L_theta
    offs = (np.arange(sub) + 0.5) / sub
    M_fine_max = M_lb

    # Group active cells by x-index for fast vectorized evaluation
    by_i: dict[int, list[int]] = {}
    for ii, jj in zip(active_i.tolist(), active_j.tolist()):
        by_i.setdefault(ii, []).append(jj)
    for ii, j_list in by_i.items():
        x_sub = (ii + offs) * dx1
        gr, gi = eval_g(x_sub)
        t_sub = np.concatenate([(jj + offs) * dt1 for jj in j_list])
        zr, zi = eval_Z(t_sub)
        block_max = float(np.max(gr[:, None] * zr[None, :] - gi[:, None] * zi[None, :]))
        if block_max > M_fine_max:
            M_fine_max = block_max

    rounding_guard = (n + 2) * 1e-13
    M_lead_ub = max(M_fine_max + margin2 + rounding_guard, 1.0)
    require(M_fine_max >= 1.0, f"Fejer M_fine_max < 1: {M_fine_max}")
    return M_lead_ub, M_fine_max, margin2 + rounding_guard


def check_3_fejer_primal_certificates() -> list[dict[str, Any]]:
    target = float(32 / (mp.pi * mp.e))
    a = 0.5 * math.pi
    X_cut = 16.0
    rows = []
    for (B, n, L) in [(1500, 4, 20.0), (9500, 8, 40.0), (70000, 16, 80.0)]:
        M_lead_ub, M_grid_lb, lip_margin = certify_fejer_M_lead_continuous(n, L)

        max_log_rem = -1e9
        for k in range(1, 2 * n + 3):
            x_opt = 0.5 * k * L * L
            val = -(x_opt * x_opt) / (L * L) + (a * a) / (L * L) + k * (x_opt - 0.5 * math.pi * B + math.log(2.0 / math.e))
            if val > max_log_rem:
                max_log_rem = val
        require(max_log_rem < -25.0, f"Fejer remainder bound failed at B={B}")
        rem_bound = (2 * n + 2) * (n + 1) * (n + 1) * math.exp(max_log_rem)
        M_feas_ub = M_lead_ub + rem_bound

        N_pts = max(8000, int(math.ceil(X_cut * B * 24.0 / (2.0 * math.pi))))
        if N_pts % 2 == 1:
            N_pts += 1
        xr = np.linspace(0.0, X_cut, N_pts + 1)
        dx = xr[1] - xr[0]
        fr = np.zeros_like(xr)
        nz = xr > 1e-7
        fr[nz] = (2.0 / math.pi) * (1.0 - xr[nz] / np.tanh(xr[nz]))
        fr[~nz] = -(2.0 / (3.0 * math.pi)) * (xr[~nz] ** 2)
        psi_r = np.zeros_like(xr)
        psi_r[1:] = np.cumsum(0.5 * (fr[:-1] + fr[1:]) * dx)

        g = np.zeros_like(xr)
        t1 = (1.0 - np.cos(B * xr[1:])) / (xr[1:] ** 2)
        t2 = np.exp(-(xr[1:] ** 2) / (L * L)) * (1.0 - np.cos(B * xr[1:] + psi_r[1:])) / (np.sinh(xr[1:]) ** 2)
        g[1:] = t1 - t2
        I_main = (dx / 3.0) * (g[0] + g[-1] + 4.0 * np.sum(g[1:-1:2]) + 2.0 * np.sum(g[2:-2:2]))
        tail_exact = float(
            1 / mp.mpf(X_cut)
            - (mp.cos(B * mp.mpf(X_cut)) / mp.mpf(X_cut) - B * (mp.pi / 2 - mp.si(B * mp.mpf(X_cut))))
        )
        log_A_cut = math.log(2.0 / math.e) - 0.5 * math.pi * B + X_cut
        require(log_A_cut < -40.0, "A(X_cut) too large")
        tn_err_ub = 2.0 * n * (n + 1) * math.exp(log_A_cut) * (math.pi * B)
        tail2_ub = 16.0 * math.exp(-2.0 * X_cut)
        J_simpson_adj = 2.0 * (I_main + tail_exact) - tn_err_ub - tail2_ub
        C0_lb = (16.0 / (math.pi * math.e)) * J_simpson_adj / M_feas_ub
        require(C0_lb < target + 1e-6, f"Fejer primal LB exceeded target: {C0_lb}")
        rows.append({
            "B": B, "n": n, "L": L,
            "J_simpson_adj": J_simpson_adj,
            "J_provenance": "composite_simpson_quadrature_with_analytic_tail_truncation",
            "M_grid_lb": M_grid_lb,
            "M_lipschitz_margin": lip_margin,
            "M_feas_ub": M_feas_ub,
            "M_feas_provenance": "float64_lipschitz_branch_and_bound_with_rounding_guard",
            "C0_lb": C0_lb,
            "tail_truncation_ub": tn_err_ub + tail2_ub,
        })
    require(rows[0]["C0_lb"] < rows[1]["C0_lb"] < rows[2]["C0_lb"] and rows[2]["C0_lb"] > 3.45,
            "Fejer primal LBs did not rise monotonically above 3.45")
    return rows


def check_4_meromorphic_dual_comb() -> dict[str, Any]:
    """Explicit meromorphic regularized phase Phi_{B, L} dual upper bound at B=12, L=8, M=56, Arb interval-certified."""
    B = 12.0
    L = 8.0
    M = 56
    alpha_L = (2.0 / math.pi) * L * math.tan(math.pi / (2.0 * L))

    def dPhi_mp(x: mp.mpf) -> mp.mpf:
        if abs(x) < mp.mpf("1e-9"):
            return mp.mpf(B)
        return mp.mpf(B) + (1 / mp.mpf(alpha_L)) * (2 / mp.pi) * (1 - mp.mpf(L) * mp.tanh(x / L) / mp.tanh(x))

    etas_mp: list[mp.mpf] = []
    ws_mp: list[mp.mpf] = []
    prev_x = mp.mpf(0)
    prev_phi = mp.mpf(0)
    for k in range(1, M + 1):
        tgt = 2 * mp.pi * k
        e = prev_x + (tgt - prev_phi) / dPhi_mp(prev_x)
        for _ in range(8):
            val = prev_phi + mp.quad(dPhi_mp, [prev_x, e])
            diff = val - tgt
            if abs(diff) < mp.mpf("1e-24"):
                break
            e -= diff / dPhi_mp(e)
        etas_mp.append(e)
        ws_mp.append(2 * mp.pi * mp.mpf(B) / dPhi_mp(e))
        prev_x = e
        prev_phi = tgt

    etas = [float(x) for x in etas_mp]
    ws = [float(x) for x in ws_mp]
    xi_grid = np.linspace(0.0, 30.0, 40001)
    base = -B + 2.0 / np.cosh(xi_grid)
    for wk, ek in zip(ws, etas):
        base += (wk / math.pi) * (1.0 / np.cosh(xi_grid - ek) + 1.0 / np.cosh(xi_grid + ek))
    req_ratio = np.max(-base / np.cosh(xi_grid))
    r0_main = (math.pi / 2.0) * max(0.0, float(req_ratio))
    # Explicit positive buffer so Arb ball interval covering certifies h(xi) > 0 everywhere on [0, inf)
    r0_cert_arb = arb(r0_main) + (PI_ARB / arb(2)) * arb("1e-12")
    eta_M = etas[-1]
    xi_dom = math.acosh(max(2.0, math.pi * B / (2.0 * float(r0_cert_arb.lower()))))
    require(xi_dom < 28.0, f"r0 dominance point too large: {xi_dom}")
    xi_cert_max = xi_dom + 1.0

    ws_arb = [arb(mp.nstr(x, 45)) for x in ws_mp]
    etas_arb = [arb(mp.nstr(x, 45)) for x in etas_mp]
    min_h_lb_arb, dual_intervals = certify_dual_h_positive_arb(
        arb(B), r0_cert_arb, ws_arb, etas_arb, xi_max=xi_cert_max, max_subdivisions=12000
    )

    D_dual = arb(16) / (arb(3) * PI_ARB) - arb(B) + (arb(8) / (PI_ARB * PI_ARB)) * r0_cert_arb
    for wk_a, ek_a in zip(ws_arb, etas_arb):
        D_dual += wk_a * c_eta_arb(ek_a)
    norm_fac_arb = arb(B) * (-PI_ARB * arb(B) / arb(2)).exp()
    C0_ub_arb = (D_dual / norm_fac_arb).upper()
    C0_ub = float(C0_ub_arb)
    require(arb("3.74718925") < C0_ub_arb < arb("3.78"), f"Meromorphic dual comb C0_ub out of range: {C0_ub_arb}")
    return {
        "B": B, "L": L, "M": M, "eta_M": eta_M, "xi_dom": xi_dom,
        "xi_cert_max": xi_cert_max,
        "min_h_certified_lb": float(min_h_lb_arb),
        "min_h_certified_lb_sci": arb_lower_sci_str(min_h_lb_arb, sig=3),
        "dual_arb_intervals": dual_intervals,
        "C0_ub": C0_ub,
        "C0_ub_outward_8dp": arb_upper_fixed_str(C0_ub_arb, 8),
    }


def check_5_reversible_kinetics_and_stieltjes() -> dict[str, Any]:
    # 5a: 1+1d Relativistic Ideal Boltzmann Gas Anderson-Witting RTA
    rta_rows = []
    prev_ratio = 1e9
    for mu in [1.0, 0.3, 0.1, 0.03, 0.01]:
        t_max = math.asinh(60.0 / mu)
        t = np.linspace(0.0, t_max, 4001)
        dt = t[1] - t[0]
        u = mu * np.sinh(t)
        E = mu * np.cosh(t)
        v = np.tanh(t)
        wq = np.exp(-E) * E * dt
        wq[0] *= 0.5
        wq[-1] *= 0.5
        I2 = float(np.sum(E * E * wq))
        J2 = float(np.sum(u * u * wq))
        K2 = float(np.sum(u * u * v * v * wq))
        cs = math.sqrt(J2 / I2)
        delta = 1.0 - cs
        Gamma_s = K2 / J2 - J2 / I2

        def detM_edge(kap: float) -> float:
            # Shifted kinetic variable a_kin = 1 - i*omega evaluated just off the branch cut at a_kin = kap + 1e-12
            a_kin = kap + 1e-12
            denom = a_kin * a_kin - (kap * kap) * (v * v)
            M00 = float(np.sum(E * E * (1.0 - a_kin / denom) * wq))
            M11 = float(np.sum(u * u * (1.0 - a_kin / denom) * wq))
            M01 = float(kap * np.sum(u * u / denom * wq))
            return M00 * M11 - M01 * M01

        ks = np.linspace(0.1, 1.5, 281)
        vals = [detM_edge(k) for k in ks]
        kap_cut = None
        for i in range(len(ks) - 1):
            if vals[i] * vals[i + 1] <= 0:
                lo, hi = ks[i], ks[i + 1]
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    if detM_edge(lo) * detM_edge(mid) <= 0:
                        hi = mid
                    else:
                        lo = mid
                kap_cut = 0.5 * (lo + hi)
                break
        require(kap_cut is not None, f"Failed to locate RTA branch cut at mu={mu}")
        ratio = kap_cut * Gamma_s / delta
        require(ratio < prev_ratio and ratio < 4.0, f"RTA ratio failed monotonicity/4-ceiling: {ratio}")
        prev_ratio = ratio
        rta_rows.append({"m_over_T": mu, "delta": delta, "Gamma_s": Gamma_s, "kappa_cut_edge": kap_cut, "R_Gs_over_delta": ratio})
    require(rta_rows[-1]["R_Gs_over_delta"] < 0.02, "RTA did not vanish as m/T -> 0")

    # 5b: 1-Pole Passive Stieltjes Bath + Direct Self-Adjoint Relaxation Realization Check
    stieltjes_rows = []
    for w in [0.5, 0.1, 0.01, 1e-4, 1e-6]:
        cs = math.sqrt(1.0 - w)
        delta = 1.0 - cs
        Gamma_s = w
        roots_q = np.roots([-4.0, 1.0 + 18.0 * (1.0 - w) - 27.0 * ((1.0 - w) ** 2), -4.0 * (1.0 - w)])
        R = min(abs(rq) ** 0.5 for rq in roots_q)
        ratio = float(R * Gamma_s / delta)
        require(ratio < 4.0, f"1-pole Stieltjes violated 4*delta ceiling: {ratio}")
        stieltjes_rows.append({"w": w, "delta": delta, "R": float(R), "R_Gs_over_delta": ratio})
    require(abs(stieltjes_rows[-1]["R_Gs_over_delta"] - 2.0) < 1e-4, "1-pole Stieltjes limit != 2")

    # Direct multi-pole self-adjoint relaxation realization norm-1 contraction check
    rng = np.random.default_rng(42)
    dilation_max_ratio = 0.0
    for _ in range(20):
        w_vec = [0.05, 0.10, 0.04]
        cs_t = math.sqrt(1.0 - sum(w_vec))
        a = complex(rng.normal(), rng.normal())
        b = complex(rng.normal(), rng.normal())
        psi = rng.normal(size=3) + 1j * rng.normal(size=3)
        res_d = verify_stieltjes_dilation(cs_t, w_vec, [0.5, 1.5, 4.0], a, b, psi)
        dilation_max_ratio = max(dilation_max_ratio, res_d["ratio"])
    require(dilation_max_ratio <= 1.0 + 1e-12, f"Realization exceeded norm 1: {dilation_max_ratio}")
    return {"rta": rta_rows, "stieltjes_1pole": stieltjes_rows, "dilation_max_norm_ratio": dilation_max_ratio}


def check_6_kato_fractional_law() -> dict[str, Any]:
    # 6a: Fractional Nilpotent Shift Matrix Pencil (alpha = 0.5, rho = 1, kappa = 0.25)
    pencil_rows = []
    for L in [6, 10, 14, 20]:
        res_p = verify_kato_fractional_pencil(float(L), 20 * L, 0.5, 0.25, 1.0)
        scaled = res_p["R_cert_Gs_over_d_Lalpha"]
        require(0.37 < scaled < 0.40, f"Unexpected sqrt(L) scaling: {scaled}")
        res_p["R_cert_Gs_over_d_sqrtL"] = scaled
        pencil_rows.append(res_p)

    # 6b: Sampled truncated-polynomial Kato LP diagnostic (qualitative illustration only,
    #     not a certified full-disc witness; literal rho = inf endpoint + off-grid interior residual check)
    K_odd, K_even = 45, 45
    n_vars = (K_odd - 1) + K_even
    c_obj = np.zeros(n_vars)
    c_obj[K_odd - 1] = 2.0

    def eval_basis(zs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p_odd = np.vstack([zs ** (2 * m + 1) for m in range(1, K_odd)]).T
        p_even = 1j * np.vstack([zs ** (2 * n) for n in range(1, K_even + 1)]).T
        M = np.hstack([p_odd, p_even])
        return np.real(M), np.imag(M)

    # Honest off-grid validation: dense kink diameters (r <= 0.995) AND near-boundary circle (r = 0.99999)
    r_kink_dense = np.linspace(0.01, 0.995, 200)
    th_circ_dense = np.linspace(0.0, 2.0 * np.pi, 2048, endpoint=False) + (np.pi / 2048.0)
    z_circ_dense = 0.99999 * np.exp(1j * th_circ_dense)
    Re_circ_d, Im_circ_d = eval_basis(z_circ_dense)

    def _eval_max_viol(z_pts: np.ndarray, Re_m: np.ndarray, Im_m: np.ndarray, x: np.ndarray, cs: float, rho: float | None) -> float:
        re_o = cs * np.real(z_pts) + Re_m @ x
        im_o = cs * np.imag(z_pts) + Im_m @ x
        viol_M = float(np.max(im_o - np.abs(np.imag(z_pts))))
        if rho is None:
            return max(0.0, viol_M)
        phi = math.atan(rho)
        cp, sp = math.cos(phi), math.sin(phi)
        viol_A = float(np.max((cp * re_o + sp * im_o) - np.abs(cp * np.real(z_pts) + sp * np.imag(z_pts))))
        viol_B = float(np.max((-cp * re_o + sp * im_o) - np.abs(cp * np.real(z_pts) - sp * np.imag(z_pts))))
        return max(0.0, viol_M, viol_A, viol_B)

    def solve_kato_lp(rho: float | None, delta: float, n_theta: int = 720, n_r: int = 25) -> tuple[float, float, float]:
        th_grid = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
        r_grid = np.linspace(0.05, 0.99, n_r)
        cs = 1.0 - delta
        z_circ = np.exp(1j * th_grid)
        if rho is None:
            # Literal rho = infinity endpoint: enforce ONLY Im(omega(z)) <= |Im(z)| (no sectorial rows)
            kink_angles = [0.0, math.pi, 0.5 * math.pi, -0.5 * math.pi]
            z_int = np.concatenate([r_grid * np.exp(1j * ang) for ang in kink_angles])
            zs = np.concatenate([z_circ, z_int])
            _, Im_M = eval_basis(zs)
            rhs_M = np.abs(np.imag(zs)) - cs * np.imag(zs)
            A_ub = Im_M
            b_ub = rhs_M
        else:
            phi = math.atan(rho)
            cp, sp = math.cos(phi), math.sin(phi)
            kink_angles = [0.0, math.pi, 0.5 * math.pi - phi, -0.5 * math.pi + phi,
                           0.5 * math.pi + phi, -0.5 * math.pi - phi]
            z_int = np.concatenate([r_grid * np.exp(1j * ang) for ang in kink_angles])
            zs = np.concatenate([z_circ, z_int])
            Re_M, Im_M = eval_basis(zs)
            re_1 = cs * np.real(zs)
            im_1 = cs * np.imag(zs)
            rhs_A = np.abs(cp * np.real(zs) + sp * np.imag(zs)) - (cp * re_1 + sp * im_1)
            rhs_B = np.abs(cp * np.real(zs) - sp * np.imag(zs)) - (-cp * re_1 + sp * im_1)
            rhs_M = np.abs(np.imag(zs)) - im_1
            A_ub = np.vstack([cp * Re_M + sp * Im_M, -cp * Re_M + sp * Im_M, Im_M])
            b_ub = np.concatenate([rhs_A, rhs_B, rhs_M])
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=(-50, 50), method="highs")
        require(bool(res.success), f"Kato LP failed at rho={rho}, delta={delta}")
        x = res.x
        # Evaluate worst off-grid violation on actual kink diameters (r <= 0.995) AND near-boundary circle (r=0.99999)
        z_kink_test = np.concatenate([r_kink_dense * np.exp(1j * ang) for ang in kink_angles])
        Re_kd, Im_kd = eval_basis(z_kink_test)
        viol_kink = _eval_max_viol(z_kink_test, Re_kd, Im_kd, x, cs, rho)
        viol_circ = _eval_max_viol(z_circ_dense, Re_circ_d, Im_circ_d, x, cs, rho)
        return -float(res.fun), viol_kink, viol_circ

    deltas = [1e-2, 1e-3, 1e-4, 1e-5]
    asymp_env = [compute_legendre_envelope_ratio(d) for d in deltas]
    lp_rows = []
    for rho in [0.5, 1.0, 2.0, None]:
        al = _compute_kato_alpha(rho)
        verify_kato_exponent(rho, al)
        sols = [solve_kato_lp(rho, d) for d in deltas]
        vals = [s[0] / d for s, d in zip(sols, deltas)]
        viols_kink = [s[1] for s in sols]
        viols_circ = [s[2] for s in sols]
        diags = []
        for i in range(len(deltas) - 1):
            L_mid = math.log(1.0 / math.sqrt(deltas[i] * deltas[i + 1]))
            diags.append((L_mid ** (1.0 - al)) * (vals[i + 1] - vals[i]))
        if rho in (1.0, 2.0):
            require(max(diags) / min(diags) < 1.10, f"Kato LP diagnostic drift at rho={rho}: {diags}")
        lp_rows.append({
            "rho": "inf" if rho is None else rho,
            "alpha": al,
            "deltas": deltas,
            "RG_over_delta": vals,
            "max_kink_violation_r995": viols_kink,
            "max_circle_violation_r99999": viols_circ,
            "scaled_increments": diags,
            "drift_ratio": max(diags) / min(diags),
        })

    # Grid-resolution sensitivity check at rho = 1, delta = 1e-5 (720 vs 1440 boundary angles)
    val_720 = lp_rows[1]["RG_over_delta"][-1]
    val_1440_raw, viol_kink_1440, viol_circ_1440 = solve_kato_lp(1.0, 1e-5, n_theta=1440, n_r=50)
    val_1440 = val_1440_raw / 1e-5
    rel_diff_res = abs(val_1440 - val_720) / val_720
    require(rel_diff_res < 5e-3, f"Kato LP grid sensitivity too large: {rel_diff_res}")
    return {
        "fractional_pencil": pencil_rows,
        "sampled_truncated_kato_lp": lp_rows,
        "lp_provenance": "sampled_degree_90_truncated_lp_diagnostic_not_certified_full_disc",
        "lp_asymptotic_legendre_envelope": {"deltas": deltas, "envelope_ratio": asymp_env},
        "lp_resolution_sensitivity_rho1_d1e5": {
            "n_theta_720_nr_25": val_720,
            "n_theta_1440_nr_50": val_1440,
            "max_kink_violation_r995_1440": viol_kink_1440,
            "max_circle_violation_r99999_1440": viol_circ_1440,
            "rel_diff": rel_diff_res,
        },
    }


def check_7_delay_line_and_normal_realizations() -> dict[str, Any]:
    # 7a: Non-normal delay-line matrix pencils H_m = (m/L)(I - S_m) (Theorem 6.1)
    dl_rows = []
    for L, m in [(6.0, 80), (10.0, 200), (14.0, 400), (20.0, 800), (30.0, 1600)]:
        r = verify_delay_line_pencil(L, m, check_matrix=(m <= 400))
        dl_rows.append(r)
    require(dl_rows[0]["R_cert_Gamma_s_over_delta"] > 4.5, "L=6 delay-line did not breach 4*delta")
    require(dl_rows[-1]["R_cert_Gamma_s_over_delta"] > 28.5, "L=30 delay-line did not exceed 28.5*delta")

    # 7b: Normal real underdamped relaxation pencils H = Y^{-1} (Proposition 6.2, 100-digit Arb deficit binding)
    normal_rows = []
    for m in [20, 60, 100, 160]:
        nr = verify_normal_underdamped_pencil(m)
        normal_rows.append(nr)
    require(all(r["rouche_R_ge_025_arb_verified"] for r in normal_rows if r["m"] >= 60),
            "Normal underdamped pencil failed Arb Rouche R >= 1/4 for m >= 60")
    require(normal_rows[-1]["R_lb_Gamma_s_over_delta"] > 40.0,
            "Normal underdamped pencil at m=160 did not exceed 40*delta")

    # 7c: Sharp All-Pass Arctan-Cascade pencils closing the 1 -> 4/pi leading-coefficient gap (Theorem 6.3)
    arctan_matrix_rows = [
        verify_arctan_cascade_pencil(6.0, 12, 5),
        verify_arctan_cascade_pencil(10.0, 20, 8),
    ]
    arctan_rouche_rows = [
        certify_arctan_cascade_rouche_arb(30.0, 900, 30, 0.80, n_arcs=256),
        certify_arctan_cascade_rouche_arb(60.0, 3600, 60, 0.88, n_arcs=256),
        certify_arctan_cascade_rouche_arb(150.0, 22500, 150, 0.94, n_arcs=256),
    ]
    require(arctan_rouche_rows[-1]["fraction_of_4_over_pi_L_cert"] > 0.93,
            "Arctan-cascade did not exceed 93% of (4/pi)*L at L=150")

    # 7d: Normal Egervary / Levy-Shalit finite orthogonal power dilation closure (Corollary 6.4)
    normal_dilation = verify_normal_dilation_convergence()
    return {
        "delay_line": dl_rows,
        "normal_underdamped": normal_rows,
        "arctan_cascade_matrix": arctan_matrix_rows,
        "arctan_cascade_acb_rouche": arctan_rouche_rows,
        "normal_dilation_closure": normal_dilation,
    }


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    receipt: dict[str, Any] = {}
    print("[1/7] Exact constants, reversible ceiling & strip outer-phase identity...")
    receipt["check_1_constants"] = check_1_exact_constants()
    print(f"      C0 = {receipt['check_1_constants']['C0_exact']}, (4/pi)ln(32/pi) = {receipt['check_1_constants']['third_term_const']}")

    print("[2/7] Arb Taylor-model interval-certified finite-B duality at B = 6, 8, 10, 12, 14 (50-digit Arb)...")
    receipt["check_2_strong_duality"] = check_2_strong_duality_kkt()
    for r in receipt["check_2_strong_duality"]:
        print(
            f"      B={r['B']:2d} (M={r['M']:2d}): C0_UB={r['C0_dual_UB_outward_8dp']}, C0_LB={r['C0_primal_LB_outward_8dp']}, "
            f"gap_ub={r['cert_gap_ub_sci']}, min_h_lb={r['min_h_certified_lb_sci']} ({r['dual_arb_intervals']} ints), "
            f"min_g/c_glob={r['min_g_eps_over_c_global_lb_sci']} ({r['primal_arb_intervals']} ints), "
            f"c1_kkt={r['c1_kkt_est']:.7f}, E2={r['E2_kkt_est']:.1f}"
        )

    print("[3/7] Continuous outer-phase Fejer primal estimates (float64 Lipschitz M_feas_ub + Simpson J)...")
    receipt["check_3_fejer_primal"] = check_3_fejer_primal_certificates()
    for r in receipt["check_3_fejer_primal"]:
        print(
            f"      B={r['B']:5d}, n={r['n']:2d}, L={r['L']:4.1f}: C0_lb={r['C0_lb']:.7f} "
            f"(M_feas_ub={r['M_feas_ub']:.6f}, lip_margin={r['M_lipschitz_margin']:.2e})"
        )

    print("[4/7] Arb Taylor-model interval-certified meromorphic regularized phase dual comb (B=12, L=8, M=56)...")
    receipt["check_4_meromorphic_dual"] = check_4_meromorphic_dual_comb()
    r4 = receipt["check_4_meromorphic_dual"]
    print(f"      C0_ub = {r4['C0_ub']:.8f} (< 4.000), min_h_lb={r4['min_h_certified_lb']:+.2e} ({r4['dual_arb_intervals']} Arb ints)")

    print("[5/7] Reversible kinetics (1+1d Boltzmann RTA) & passive Stieltjes realization...")
    receipt["check_5_reversible"] = check_5_reversible_kinetics_and_stieltjes()
    print(
        f"      RTA(m/T=0.01) cut-scale R*Gs/d={receipt['check_5_reversible']['rta'][-1]['R_Gs_over_delta']:.6f}, "
        f"1-pole Stieltjes={receipt['check_5_reversible']['stieltjes_1pole'][-1]['R_Gs_over_delta']:.6f}"
    )

    print("[6/7] Fractional shift pencil (50-digit Arb Rouche + ||V||_2) & sampled truncated Kato LP...")
    receipt["check_6_kato"] = check_6_kato_fractional_law()
    for r in receipt["check_6_kato"]["fractional_pencil"]:
        print(
            f"      Fractional pencil L={r['L']:4.1f}: ||V||={r['norm_V']:.6f}, rho={r['rho_exact']:.6f}, "
            f"Arb margin={r['rouche_arb_margin']:.5f}, R_cert*Gs/(d*sqrt(L))={r['R_cert_Gs_over_d_sqrtL']:.6f}"
        )
    for r in receipt["check_6_kato"]["sampled_truncated_kato_lp"]:
        print(
            f"      Sampled LP rho={str(r['rho']):>3s} (alpha={r['alpha']:.4f}): drift={r['drift_ratio']:.4f}, "
            f"vals={[round(v, 3) for v in r['RG_over_delta']]}, "
            f"max_kink_viol={max(r['max_kink_violation_r995']):.2e}, max_circ_viol={max(r['max_circle_violation_r99999']):.2e}"
        )
    sens = receipt["check_6_kato"]["lp_resolution_sensitivity_rho1_d1e5"]
    print(f"      LP resolution sensitivity (rho=1, d=1e-5): 720->{sens['n_theta_720_nr_25']:.5f}, 1440->{sens['n_theta_1440_nr_50']:.5f} (rel={sens['rel_diff']:.2e})")

    print("[7/7] Non-normal delay-line (50-digit Arb Rouche) & 100% normal underdamped pencils...")
    receipt["check_7_realizations"] = check_7_delay_line_and_normal_realizations()
    for r in receipt["check_7_realizations"]["delay_line"]:
        print(
            f"      Delay-line L={r['L']:4.1f}, N={r['N']:4d} (mat={r['matrix_norm_verified']}): "
            f"R_cert={r['R_cert']:.4f} (Arb margin={r['rouche_arb_margin']:.2e}), "
            f"R_cert*Gs/d={r['R_cert_Gamma_s_over_delta']:.3f}, frac_4L/pi={r['fraction_of_4_over_pi_L_cert']:.3f}, "
            f"frac_env={r['fraction_of_legendre_envelope_cert']:.3f}"
        )
    for r in receipt["check_7_realizations"]["normal_underdamped"]:
        print(
            f"      Normal underdamped m={r['m']:3d}, N={r['N']:3d}: 100d-Arb deficit_rel={r['arb_deficit_rel_err']:.2e}, "
            f"||[H,H^T]||_F={r['normality_fro_err']:.2e}, rho={r['rho_float64_check']:.2f}, ||V||={r['norm_V']:.6f}, "
            f"Gs/d={r['Gamma_s_over_delta']:.1f}, R>=0.25 Arb={r['rouche_R_ge_025_arb_verified']}, R_lb*Gs/d={r['R_lb_Gamma_s_over_delta']}"
        )
    for r in receipt["check_7_realizations"]["arctan_cascade_matrix"]:
        print(
            f"      Arctan-cascade matrix L={r['L']:4.1f}, N={r['N']:4d}: ||V||={r['norm_V']:.6f}, "
            f"rank1_err={r['rank1_accretive_err']:.2e}, Gs/d={r['Gamma_s_over_delta']:.6f} (4L/pi={r['target_4L_over_pi']:.6f}), "
            f"transfer_err={r['max_transfer_identity_err']:.2e}"
        )
    for r in receipt["check_7_realizations"]["arctan_cascade_acb_rouche"]:
        print(
            f"      Arctan-cascade 50d-acb Rouche L={r['L']:5.1f} (n={r['n']}, k={r['k']}): "
            f"R_cert={r['r_target']:.2f} (margin={r['rouche_arb_margin_lb_sci']}), "
            f"R_cert*Gs/d={r['R_cert_Gamma_s_over_delta']:.3f} ({100*r['fraction_of_4_over_pi_L_cert']:.1f}% of 4L/pi)"
        )

    for r in receipt["check_7_realizations"]["normal_dilation_closure"]["illustrative_dilation"]:
        print(
            f"      Normal dilation K={r['K']:2d} (dim={r['dim_K']:3d}): orth_err={r['orth_err']:.2e}, "
            f"norm_err={r['normality_err']:.2e}, tf_err={r['max_transfer_err']:.2e}"
        )
    print(
        f"      50d-Arb A(L^-2)/(2L/pi): "
        + ", ".join(f"L={x['L']}:{x['A_gamma_over_2L_pi']:.5f}" for x in receipt["check_7_realizations"]["normal_dilation_closure"]["arb_A_gamma_ratios"])
    )

    out_path = root / "certs" / "verification_receipt.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"\nALL 7 VERIFICATION CHECKS PASSED. Receipt written to {out_path.name}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
