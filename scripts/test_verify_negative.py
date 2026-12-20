#!/usr/bin/env python3
"""
Adversarial Fail-Closed Negative Control Suite for `verify.py`.
Verifies that corrupted constants, infeasible dual/primal witnesses (including
tiny between-grid dips caught by Arb Taylor-model interval covering),
broken Stieltjes normalizations, wrong Kato exponents, and invalid pencils
strictly raise `verify.VerificationError` (NEVER generic `Exception`) under
`python3 -B -O`.
"""
from __future__ import annotations

import math
import pathlib
import sys
from typing import Callable

from flint import arb
import mpmath as mp
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import verify as V  # noqa: E402

mp.mp.dps = 50


def expect_fail(name: str, fn: Callable[[], object]) -> None:
    try:
        fn()
    except V.VerificationError as exc:
        print(f"  [PASS-NEG] {name}: caught VerificationError ({exc})")
        return
    raise RuntimeError(f"Negative control FAILED to raise VerificationError: {name}")


def main() -> int:
    print("Running 49 adversarial negative controls (catching VerificationError ONLY, python -O safe)...")
    c0_ex = 32 / (mp.pi * mp.e)
    c3_ex = (4 / mp.pi) * mp.log(32 / mp.pi)

    # 1..4: Exact constants, outer-phase & reversible ceiling controls
    expect_fail("01_corrupted_C0_wrong_e_cancel", lambda: V.verify_constant_enclosures(mp.mpf("3.75"), c3_ex))
    expect_fail("02_corrupted_third_term_const", lambda: V.verify_constant_enclosures(c0_ex, mp.mpf("2.90")))
    expect_fail("03_wrong_outer_phase_sign", lambda: V.verify_outer_phase_at(mp.mpf("0.7"), sign_im=-1))
    expect_fail("04_reversible_alpha_out_of_range", lambda: V.verify_exact_reversible_ceiling(1.7))

    # 5..10: Arb Taylor-model dual & primal interval covering controls
    expect_fail("05_dual_negative_r0", lambda: V.certify_dual_h_positive_arb(arb(6), arb("-0.1"), [arb(1)], [arb(1)], 10.0))
    expect_fail("06_dual_negative_atom_weight", lambda: V.certify_dual_h_positive_arb(arb(6), arb(1), [arb("-0.5")], [arb(1)], 10.0))
    expect_fail("07_dual_zero_atom_location", lambda: V.certify_dual_h_positive_arb(arb(6), arb(1), [arb(1)], [arb(0)], 10.0))
    expect_fail("08_dual_infeasible_zero_comb", lambda: V.certify_dual_h_positive_arb(arb(10), arb("1e-8"), [arb(1)], [arb(1)], 20.0))
    # Control 09: interior dip strictly between initial grid points (h > 0 at every initial grid node!)
    def _control_09_interior_dip() -> None:
        r0_c = arb("0.2")
        w_c = [arb("4.0")]
        eta_c = [arb("2.0")]
        # Find exact global minimum of h0(xi) + B on [0, 10]
        xs_scan = np.linspace(0.0, 10.0, 20001)
        vals0 = V.eval_dual_h(xs_scan, 0.0, 0.2, [4.0], [2.0])
        h_min = float(np.min(vals0))
        # Set B = h_min + 1e-5 so h(xi*) = -1e-5 at interior minimum while every initial grid node (n_init=80) has h > 0
        B_dip = h_min + 1e-5
        grid_nodes = np.linspace(0.0, 10.0, 81)
        node_min = float(np.min(V.eval_dual_h(grid_nodes, B_dip, 0.2, [4.0], [2.0])))
        if node_min <= 0.0:
            raise RuntimeError(f"Control 09 setup error: grid node already <= 0 ({node_min})")
        V.certify_dual_h_positive_arb(arb(B_dip), r0_c, w_c, eta_c, xi_max=10.0)

    expect_fail("09_dual_interior_dip_missed_by_grid", _control_09_interior_dip)
    # Control 10: h > +10 on ALL of [0, 2.0], failing ONLY the infinite-tail guard (2/pi)*r0*cosh(xi_max) - B > 0
    expect_fail(
        "10_dual_tail_guard_fails_despite_positive_compact_region",
        lambda: V.certify_dual_h_positive_arb(arb(6), arb("1e-4"), [arb(50)], [arb(1)], xi_max=2.0),
    )

    # 11..14: Primal interval certification & duality bracket controls
    expect_fail(
        "11_primal_mass_exceeds_one",
        lambda: V.certify_primal_g_positive_arb([arb(2)], [arb(1)], eta0=15.0, eps_reg=arb("1e-8")),
    )
    def _control_12_tail_deficit_too_small() -> None:
        # Actual mass deficit is 1e-12 < 4*12*exp(-24) ~= 1.81e-9, so tail guard must reject
        p_near1 = (arb(4) / (arb.pi() * arb(1).cosh())) * (arb(1) - arb("1e-12"))
        V.certify_primal_g_positive_arb([p_near1], [arb(1)], eta0=12.0, eps_reg=arb("1e-13"))

    expect_fail("12_primal_tail_deficit_too_small", _control_12_tail_deficit_too_small)
    expect_fail(
        "13_primal_slack_overloaded_point",
        lambda: V.verify_primal_slack_at_eta([arb(5)], [arb(1)], 0.0, 1.0),
    )
    expect_fail("14_inverted_duality_bracket", lambda: V.verify_duality_bracket(3.7470, 3.7472))
    expect_fail("15_excessive_duality_gap", lambda: V.verify_duality_bracket(3.75, 3.74, tol=1e-5))

    # 16..19: Reversible 4*delta & self-adjoint Stieltjes realization controls
    expect_fail("16_reversible_ceiling_breach_4.1", lambda: V.verify_reversible_bound(1.0, 4.1e-3, 1e-3))
    expect_fail("17_reversible_negative_delta", lambda: V.verify_reversible_bound(1.0, 1e-3, -1e-3))
    expect_fail(
        "18_stieltjes_broken_normalization",
        lambda: V.verify_stieltjes_dilation(0.9, [0.3], [1.0], 1.0 + 0j, 0.0j, np.array([0.0 + 0j])),
    )
    expect_fail(
        "19_stieltjes_negative_weight",
        lambda: V.verify_stieltjes_dilation(math.sqrt(1.1), [-0.1], [1.0], 1.0 + 0j, 0.0j, np.array([0.0 + 0j])),
    )

    # 20..24: Kato fractional exponent, fractional shift pencil & delay-line controls
    expect_fail("20_wrong_kato_exponent_rho1", lambda: V.verify_kato_exponent(1.0, 0.6))
    expect_fail("21_negative_sectoriality_rho", lambda: V.verify_kato_exponent(-0.5, 0.0))
    expect_fail(
        "22_fractional_pencil_rho_cap_violated",
        lambda: V.verify_kato_fractional_pencil(6.0, 60, 0.5, 0.25, rho_cap=0.5),
    )
    expect_fail(
        "23_fractional_pencil_invalid_alpha",
        lambda: V.verify_kato_fractional_pencil(6.0, 60, 1.2, 0.25, rho_cap=10.0),
    )
    expect_fail("24_delay_line_invalid_m1", lambda: V.verify_delay_line_pencil(6.0, 1, check_matrix=False))

    # 25..26: Arb primal mass overload (1 + 1e-31) & negative primal weight
    def _control_25_overloaded_tiny_mass() -> None:
        x = arb(3)
        p = (arb(4) / (arb.pi() * x.cosh())) * (arb(1) + arb("1e-31"))
        V.certify_primal_g_positive_arb([p], [x], 38.0, arb("3e-31"))

    expect_fail("25_primal_overloaded_mass_1e-31_exploit", _control_25_overloaded_tiny_mass)
    expect_fail(
        "26_primal_negative_atom_weight_exploit",
        lambda: V.certify_primal_g_positive_arb([arb(-1)], [arb(1)], 20.0, arb("1e-10")),
    )

    # 27..28: Pure-Arb underflow & vector-length controls (immune to float64 -1e-400 -> -0.0 underflow)
    expect_fail(
        "27_dual_underflowing_negative_weight_1e-400",
        lambda: V.certify_dual_h_positive_arb(arb(6), arb(10), [arb("-1e-400")], [arb(1)], 10.0),
    )
    expect_fail(
        "28_dual_mismatched_weight_location_lengths",
        lambda: V.certify_dual_h_positive_arb(arb(6), arb(10), [arb(1), arb(1)], [arb(1)], 10.0),
    )

    # 29..30: Coupled-pencil block mutations (zero-coupling & half-coupling on normal pencil with ||V||_2 = 1)
    def _build_mutated_normal_V(m: int, scale: float) -> np.ndarray:
        delta = math.exp(-m)
        U = np.vstack([np.eye(m), np.eye(m)]) / math.sqrt(2.0)
        P = U @ U.T
        b = np.ones((m, 1)) / math.sqrt(m)
        u = U @ b
        D = np.block([[np.array([[delta]]), scale * math.sqrt(delta) * u.T],
                      [scale * math.sqrt(delta) * u, P]])
        V_mut = np.eye(2 * m + 1) - D
        # Confirm ||V_mut||_2 remains 1 so the coupled-block / Gamma_s check is what rejects it
        if abs(float(np.linalg.norm(V_mut, ord=2)) - 1.0) > 1e-12:
            raise RuntimeError("Mutated normal V unexpectedly changed norm away from 1")
        return V_mut

    expect_fail(
        "29_normal_pencil_zero_coupling_mutation",
        lambda: V.verify_normal_underdamped_pencil(10, V_override=_build_mutated_normal_V(10, 0.0)),
    )
    expect_fail(
        "30_normal_pencil_half_coupling_mutation",
        lambda: V.verify_normal_underdamped_pencil(10, V_override=_build_mutated_normal_V(10, 0.5)),
    )

    # 31..33: Full matrix structural-binding mutations (kinetic block V_{perp,perp} & conserved entry V_00)
    def _build_mutated_kinetic_V(L: float, m: int) -> np.ndarray:
        delta = math.exp(-L)
        b = np.ones((m, 1)) / math.sqrt(m)
        v = -math.sqrt(delta) * b
        # Symmetric contraction with identical V_00 and coupling blocks, but V_{perp,perp} = b b^T - I != 0
        return np.block([[np.array([[1.0 - delta]]), v.T], [v, b @ b.T - np.eye(m)]])

    expect_fail(
        "31_delay_line_mutated_kinetic_block_Vpp",
        lambda: V.verify_delay_line_pencil(6.0, 80, check_matrix=True, V_override=_build_mutated_kinetic_V(6.0, 80)),
    )
    expect_fail(
        "32_fractional_pencil_mutated_kinetic_block_Vpp",
        lambda: V.verify_kato_fractional_pencil(6.0, 120, 0.5, 0.25, 1.0, V_override=_build_mutated_kinetic_V(6.0, 120)),
    )

    def _build_mutated_normal_V00(m: int) -> np.ndarray:
        delta = math.exp(-m)
        U = np.vstack([np.eye(m), np.eye(m)]) / math.sqrt(2.0)
        P = U @ U.T
        b = np.ones((m, 1)) / math.sqrt(m)
        u = U @ b
        D = np.block([[np.array([[delta]]), math.sqrt(delta) * u.T],
                      [math.sqrt(delta) * u, P]])
        V_mut = np.eye(2 * m + 1) - D
        V_mut[0, 0] = 0.5
        return V_mut

    expect_fail(
        "33_normal_pencil_mutated_conserved_entry_V00",
        lambda: V.verify_normal_underdamped_pencil(
            60, V_override=_build_mutated_normal_V00(60), V00_arb_override=arb(1) - (-arb(60)).exp()
        ),
    )

    # 34..35: Extreme-delta 100-digit Arb speed-deficit mutations (superluminal 1+5e-13 & corrupted 1-5e-13 at m=160)
    def _control_34_superluminal_normal_V00() -> None:
        V_mut = _build_mutated_normal_V00(60)
        V_mut[0, 0] = 1.0000000000005
        V.verify_normal_underdamped_pencil(60, V_override=V_mut, V00_arb_override=arb("1.0000000000005"))

    expect_fail("34_normal_pencil_superluminal_V00_1p5e13", _control_34_superluminal_normal_V00)
    expect_fail(
        "35_normal_pencil_corrupted_relative_deficit_m160",
        lambda: V.verify_normal_underdamped_pencil(160, V00_arb_override=arb(1) - arb("5e-13")),
    )

    # 36: Mutated kinetic block V_{perp,perp} on sharp arctan-cascade pencil (using exact cascade b so V_{0,p} matches!)
    def _control_36_arctan_cascade_mutated_Vpp() -> None:
        n_c, k_c = 4, 3
        m_dim = 2 * n_c * k_c
        delta = math.exp(-6.0)
        b = np.zeros((m_dim, 1), dtype=np.float64)
        b[1::2, 0] = -1.0 / math.sqrt(n_c * k_c)
        v = -math.sqrt(delta) * b
        V_mut = np.block([[np.array([[1.0 - delta]]), v.T], [v, b @ b.T - np.eye(m_dim)]])
        V.verify_arctan_cascade_pencil(6.0, n_c, k_c, V_override=V_mut)

    expect_fail("36_arctan_cascade_mutated_kinetic_block_Vpp", _control_36_arctan_cascade_mutated_Vpp)

    # 37..39: Arctan-cascade circle-covering fail-closed controls (n_arcs=0, n_arcs=-1, truncated covering)
    expect_fail(
        "37_arctan_cascade_zero_arcs_vacuous",
        lambda: V.certify_arctan_cascade_rouche_arb(30.0, 900, 30, 0.999, n_arcs=0),
    )
    expect_fail(
        "38_arctan_cascade_negative_arcs",
        lambda: V.certify_arctan_cascade_rouche_arb(30.0, 900, 30, 0.999, n_arcs=-1),
    )
    expect_fail(
        "39_arctan_cascade_truncated_circle_covering",
        lambda: V.certify_arctan_cascade_rouche_arb(30.0, 900, 30, 0.80, n_arcs=256, arc_limit=128),
    )

    # 40..41: Bound normal-pencil extreme-delta override & ambiguous check_matrix=False with V_override
    def _control_40_unbound_nextafter_normal_override() -> None:
        m = 60
        delta = math.exp(-m)
        U = np.vstack([np.eye(m), np.eye(m)]) / math.sqrt(2.0)
        P = U @ U.T
        b = np.ones((m, 1)) / math.sqrt(m)
        u = U @ b
        D = np.block([[np.array([[delta]]), math.sqrt(delta) * u.T], [math.sqrt(delta) * u, P]])
        V_mut = np.eye(2 * m + 1) - D
        V_mut[0, 0] = float(np.nextafter(1.0, 0.0))
        # Must fail because V_override at extreme delta requires explicit V00_arb_override
        V.verify_normal_underdamped_pencil(m, V_override=V_mut)

    expect_fail("40_normal_pencil_unbound_nextafter_V00_override", _control_40_unbound_nextafter_normal_override)
    expect_fail(
        "41_delay_line_check_matrix_false_with_V_override",
        lambda: V.verify_delay_line_pencil(6.0, 80, check_matrix=False, V_override=3.0 * np.eye(81)),
    )

    # 42: Insufficient global series cap (flint.ctx.cap = 2) on a genuinely negative off-grid empty-comb witness
    def _control_42_insufficient_series_cap() -> None:
        import flint as _flint
        x_star = arb("1.31723465789")
        c = x_star.cosh()
        r0_w = arb.pi() / (c * c)
        B_w = arb(4) / c + arb("1e-26")
        old_cap = _flint.ctx.cap
        try:
            _flint.ctx.cap = 2
            V.certify_dual_h_positive_arb(B_w, r0_w, [], [], xi_max=10.0)
        finally:
            _flint.ctx.cap = old_cap

    expect_fail("42_strip_certifier_insufficient_series_cap_2", _control_42_insufficient_series_cap)

    # 43: Endpoint-only angle "ball" (th_ball = th1) at L=30, r=0.999 must be rejected by endpoint containment
    def _control_43_endpoint_only_arc_ball() -> None:
        original = V._arc_theta_ball
        try:
            V._arc_theta_ball = lambda th0, th1: th1
            V.certify_arctan_cascade_rouche_arb(30.0, 900, 30, 0.999, n_arcs=256)
        finally:
            V._arc_theta_ball = original

    expect_fail("43_arctan_cascade_endpoint_only_arc_ball", _control_43_endpoint_only_arc_ball)

    # 44: Dimensionally inconsistent Stieltjes contraction inputs (previously accepted via NumPy broadcasting)
    expect_fail(
        "44_stieltjes_dimension_mismatch_broadcast",
        lambda: V.verify_stieltjes_dilation(0.8, [0.18, 0.18], [1.0], 0j, 0j, np.array([1j])),
    )

    # 45..48: Complex non-Hermitian velocity overrides (M[0,0] += 5e-7j) must be rejected in all four pencil verifiers
    def _control_45_complex_V_delay_line() -> None:
        L_c, m_c = 6.0, 80
        d_c = math.exp(-L_c)
        M = np.zeros((m_c + 1, m_c + 1), dtype=complex)
        M[0, 1:] = M[1:, 0] = -math.sqrt(d_c / m_c)
        M[0, 0] = 1.0 - d_c + 5e-7j
        V.verify_delay_line_pencil(L_c, m_c, V_override=M)

    def _control_46_complex_V_normal_pencil() -> None:
        m_c = 10
        d_c = math.exp(-m_c)
        U = np.vstack([np.eye(m_c), np.eye(m_c)]) / math.sqrt(2.0)
        P = U @ U.T
        b = np.ones((m_c, 1)) / math.sqrt(m_c)
        u = U @ b
        D = np.block([[np.array([[d_c]]), math.sqrt(d_c) * u.T], [math.sqrt(d_c) * u, P]])
        M = (np.eye(2 * m_c + 1) - D).astype(complex)
        M[0, 0] += 5e-7j
        V.verify_normal_underdamped_pencil(m_c, V_override=M)

    def _control_47_complex_V_arctan_cascade() -> None:
        L_c, n_c, k_c = 8.0, 4, 2
        m_dim = 2 * n_c * k_c
        d_c = math.exp(-L_c)
        M = np.zeros((m_dim + 1, m_dim + 1), dtype=complex)
        M[0, 0] = 1.0 - d_c + 5e-7j
        V.verify_arctan_cascade_pencil(L_c, n_c, k_c, V_override=M)

    def _control_48_complex_V_fractional_pencil() -> None:
        L_c, m_c = 6.0, 20
        d_c = math.exp(-L_c)
        M = np.zeros((m_c + 1, m_c + 1), dtype=complex)
        M[0, 1:] = M[1:, 0] = -math.sqrt(d_c / m_c)
        M[0, 0] = 1.0 - d_c + 5e-7j
        V.verify_kato_fractional_pencil(L_c, m_c, 0.5, 0.2, 1.0, V_override=M)

    expect_fail("45_delay_line_complex_V_override", _control_45_complex_V_delay_line)
    expect_fail("46_normal_pencil_complex_V_override", _control_46_complex_V_normal_pencil)
    expect_fail("47_arctan_cascade_complex_V_override", _control_47_complex_V_arctan_cascade)
    expect_fail("48_fractional_pencil_complex_V_override", _control_48_complex_V_fractional_pencil)

    # 49: Check 6 production Kato exponent wiring (+0.04 finite-rho mutation must fail before LP solve)
    def _control_49_check6_wrong_kato_exponent() -> None:
        orig_fn = V._compute_kato_alpha
        try:
            V._compute_kato_alpha = lambda rho: 1.0 if rho is None else (2.0 / math.pi) * math.atan(rho) + 0.04
            V.check_6_kato_fractional_law()
        finally:
            V._compute_kato_alpha = orig_fn

    expect_fail("49_check6_wrong_kato_exponent_plus_0p04", _control_49_check6_wrong_kato_exponent)

    print("\nALL 49 ADVERSARIAL NEGATIVE CONTROLS PASSED (VerificationError strictly enforced).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
