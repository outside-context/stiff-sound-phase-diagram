/-
  StiffSoundPhaseDiagram.lean
  Zero-dependency, zero-`sorry`, zero-`native_decide`, standard-axiom Lean 4 (v4.36.0)
  supplementary formalization of selected algebraic identities, finite-sum formulas,
  operator-norm contraction bounds, all-dimensional discrete coercivity, and
  conditional rational-constant enclosures supporting:
    "Sharp Stiff-Fluid Sound Asymptotics and Sectorial Bounds
     for Causal Relaxation Systems"

  Toolchain: leanprover/lean4:v4.36.0 (pure Init, zero external imports)

  Honest Scope Delimitation:
    This Lean package does NOT formalize the main complex-analytic, measure-theoretic,
    or transcendental theorems (Theorems 2.2, 3.1, 4.1, 4.2, 5.1, 6.1), which are proved
    classically in paper/main.pdf. Instead, it certifies strictly inside Lean's kernel:
      1. Section 1 (Theorem 2.2 & Proposition 2.3): Stieltjes-to-strip algebraic kernel
         identities and exact e^{-eta} tail cancellation / eventual negativity of the
         e^{-3*eta} asymptotic coefficient.
      2. Section 2 (Theorem 3.1): Legendre-saddle e^{-1} cancellation, strip prefactor
         and Fejer B^2-cancellation identities, plus zero-axiom integer enclosures for
         32/(pi*e), 32/pi, (4/pi)*ln(32/pi), and 32/e^2 conditional on 7-digit rational
         brackets for pi, e, and ln(32/pi).
      3. Section 3 (Theorem 4.1): Reversible 4*delta Fourier-deficit algebra
         (|g| <= |c| => c^2 - g*c >= 0 and (pi/2)*G <= 2*pi*delta => G <= 4*delta),
         monotonicity derivative factor 4*s^2*(1 - c) >= 0 for the exact angle ceiling
         (16/(3*pi))*cos^3(alpha) <= 4*delta, passive Stieltjes norm-1 contraction bound
         ||V||_op <= 1, and exact Schur-complement identity omega^2 = k^2*(1 - Pi).
      4. Section 4 (Theorem 5.1): Corner-map exponent identity p = 1/(2 - alpha) in [1/2, 1]
         and endpoint values of alpha = (2/pi)*phi.
      5. Section 5 (Theorem 6.1): All-delta norm-1 contraction for V = I - D,
         all-dimensional telescoping strict coercivity of 2*I - S_m - S_m^T for EVERY
         m >= 1, all-m exact attenuation sum 2*sum_{j=0}^{m-1}(m - j) = m*(m + 1)
         giving Gamma_s = delta*L*(1 + 1/m), and exact rational breach certificates
         at L = 6, m = 80 (R_cert >= 74/100) and L = 30, m = 1600 (R_cert >= 19/20).
-/

set_option linter.unusedSectionVars false

namespace StiffSoundPhaseDiagram

open Lean.Grind

/-! ## Section 0: Ordered-Field Helpers -/

section Helpers

variable {K : Type} [Field K] [LE K] [LT K]
  [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [OrderedRing K]

theorem sq_nonneg (a : K) : 0 ≤ a * a := by
  cases Std.IsLinearOrder.le_total 0 a with
  | inl h => exact OrderedRing.mul_nonneg h h
  | inr h =>
    have hn : 0 ≤ -a := by grind
    have hsq : 0 ≤ (-a) * (-a) := OrderedRing.mul_nonneg hn hn
    have heq : (-a) * (-a) = a * a := by grind
    rw [heq] at hsq
    exact hsq

theorem sq_pos {a : K} (ha : 0 < a) : 0 < a * a :=
  OrderedRing.mul_pos ha ha

theorem sq_pos_of_ne_zero {a : K} (ha : a ≠ 0) : 0 < a * a := by
  cases Std.IsLinearOrder.le_total 0 a with
  | inl h => exact OrderedRing.mul_pos (by grind) (by grind)
  | inr h =>
    have hn : 0 < -a := by grind
    have hsq : 0 < (-a) * (-a) := OrderedRing.mul_pos hn hn
    have heq : (-a) * (-a) = a * a := by grind
    rw [heq] at hsq
    exact hsq

theorem inv_pos_of_pos {a : K} (ha : 0 < a) : 0 < a⁻¹ := by
  have hne : a ≠ 0 := by grind
  cases Std.IsLinearOrder.le_total a⁻¹ 0 with
  | inl hle =>
    have hneg : 0 ≤ -a⁻¹ := by grind
    have ha_le : 0 ≤ a := by grind
    have hmul : 0 ≤ a * (-a⁻¹) := OrderedRing.mul_nonneg ha_le hneg
    have h1 : a * a⁻¹ = 1 := Field.mul_inv_cancel hne
    have h01 : (0 : K) < 1 := OrderedRing.zero_lt_one
    grind
  | inr hge =>
    have hne_inv : a⁻¹ ≠ 0 := by
      intro h0
      have h1 : a * a⁻¹ = 1 := Field.mul_inv_cancel hne
      rw [h0] at h1
      have h01 : (0 : K) < 1 := OrderedRing.zero_lt_one
      grind
    grind

theorem div_pos_of_pos {a b : K} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  rw [Field.div_eq_mul_inv]
  exact OrderedRing.mul_pos ha (inv_pos_of_pos hb)

theorem div_le_div_of_pos {a b c : K} (hab : a ≤ b) (hc : 0 < c) : a / c ≤ b / c := by
  rw [Field.div_eq_mul_inv, Field.div_eq_mul_inv]
  have hcinv : 0 < c⁻¹ := inv_pos_of_pos hc
  have hdiff : 0 ≤ b - a := by grind
  have hmul : 0 ≤ (b - a) * c⁻¹ := OrderedRing.mul_nonneg hdiff (by grind)
  grind

theorem cauchy_schwarz_2d (a1 a2 b1 b2 : K) :
    (a1 * b1 + a2 * b2) * (a1 * b1 + a2 * b2) ≤
      (a1 * a1 + a2 * a2) * (b1 * b1 + b2 * b2) := by
  have hsq : 0 ≤ (a1 * b2 - a2 * b1) * (a1 * b2 - a2 * b1) := sq_nonneg (a1 * b2 - a2 * b1)
  grind

end Helpers

/-! ## Section 1: Theorem 2.2 & Proposition 2.3 (Strong Duality Bridge & Infinite Support) -/

section DualityAndSupport

variable {K : Type} [Field K] [LE K] [LT K]
  [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [OrderedRing K]

/-- Stieltjes difference kernel identity used in Theorem 2.2:
    1 / v^2 - 1 / (v^2 + u^2) = u^2 / (v^2 * (v^2 + u^2)). -/
theorem stieltjes_diff_identity {v u : K} (hv : v ≠ 0) (hvu : v * v + u * u ≠ 0) :
    1 / (v * v) - 1 / (v * v + u * u) = (u * u) / ((v * v) * (v * v + u * u)) := by
  have hv2 : v * v ≠ 0 := by
    intro h
    have hp := sq_pos_of_ne_zero hv
    grind
  grind

/-- Hyperbolic strip conversion of the Stieltjes kernel with u = 1/cosh(xi), v = 1/sinh(eta):
    1/v^2 - 1/(v^2 + u^2) = sinh^4(eta) / (cosh^2(xi) + sinh^2(eta)). -/
theorem strip_stieltjes_conversion {s c : K} (hs : s ≠ 0) (hc : c ≠ 0) (hd : c * c + s * s ≠ 0) :
    let v := 1 / s
    let u := 1 / c
    1 / (v * v) - 1 / (v * v + u * u) = (s * s * s * s) / (c * c + s * s) := by
  intro v u
  have hv : v ≠ 0 := by
    intro h
    have h1 : s * (1 / s) = 1 := by grind
    have h01 : (0 : K) < 1 := OrderedRing.zero_lt_one
    grind
  have hc2 : c * c ≠ 0 := by
    intro h
    have hp := sq_pos_of_ne_zero hc
    grind
  have hs2 : s * s ≠ 0 := by
    intro h
    have hp := sq_pos_of_ne_zero hs
    grind
  have hvu : v * v + u * u = (c * c + s * s) / ((s * s) * (c * c)) := by grind
  have hvu_ne : v * v + u * u ≠ 0 := by
    rw [hvu]
    intro h
    have hden : (s * s) * (c * c) ≠ 0 := by
      intro h0
      have hp1 := sq_pos_of_ne_zero hs
      have hp2 := sq_pos_of_ne_zero hc
      have hp3 := OrderedRing.mul_pos hp1 hp2
      grind
    grind
  grind

/-- Proposition 2.3 (exact e^{-eta} tail cancellation):
    When (pi/4) * S = 1, the leading e^{-eta} coefficient 16/pi^2 - (4/pi)*S vanishes identically. -/
theorem primal_leading_tail_cancel {pi S : K} (hpi : pi ≠ 0)
    (hnorm : (pi / 4) * S = 1) :
    16 / (pi * pi) - (4 / pi) * S = 0 := by
  have hpi2 : pi * pi ≠ 0 := by
    intro h
    have hp := sq_pos_of_ne_zero hpi
    grind
  have h4 : (4 : K) ≠ 0 := by
    have h01 : (0 : K) < 1 := OrderedRing.zero_lt_one
    grind
  grind

/-- Proposition 2.3 (eventual negativity of the e^{-3*eta} asymptotic coefficient):
    For any finite C3 and any eta > (pi^2 / 64) * C3, C3 - (64 / pi^2) * eta < 0. -/
theorem primal_cubic_tail_negative {pi C3 eta : K} (hpi : 0 < pi)
    (heta : (pi * pi / 64) * C3 < eta) :
    C3 - (64 / (pi * pi)) * eta < 0 := by
  have hpi2 : 0 < pi * pi := sq_pos hpi
  have h64 : (0 : K) < 64 := by
    have h01 : (0 : K) < 1 := OrderedRing.zero_lt_one
    grind
  have hfac : 0 < 64 / (pi * pi) := div_pos_of_pos h64 hpi2
  have hmul : (64 / (pi * pi)) * ((pi * pi / 64) * C3) < (64 / (pi * pi)) * eta := by
    have hd : 0 < eta - (pi * pi / 64) * C3 := by grind
    have hp := OrderedRing.mul_pos hfac hd
    grind
  have hcancel : (64 / (pi * pi)) * ((pi * pi / 64) * C3) = C3 := by grind
  rw [hcancel] at hmul
  grind

end DualityAndSupport

/-! ## Section 2: Theorem 3.1 (Exact Constant C0 = 32/(pi*e) & Legendre Cancellation) -/

section ExactConstant

variable {K : Type} [Field K] [LE K] [LT K]
  [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [OrderedRing K]

/-- Exact algebraic cancellation of e^{-1} at the Legendre saddle:
    e * (32 / (pi * e)) = 32 / pi. -/
theorem legendre_e_cancellation {pi e : K} (hpi : pi ≠ 0) (he : e ≠ 0) :
    e * (32 / (pi * e)) = 32 / pi := by
  have hpe : pi * e ≠ 0 := by
    intro h
    have h1 := sq_pos_of_ne_zero hpi
    have h2 := sq_pos_of_ne_zero he
    have h3 := OrderedRing.mul_pos h1 h2
    have h4 : (pi * e) * (pi * e) = (pi * pi) * (e * e) := by grind
    grind
  grind

/-- Strip-to-Legendre leading-constant identity:
    (16/pi) * B * ((2/e) * E) = (32 / (pi * e)) * B * E. -/
theorem strip_prefactor_identity {pi e B E : K} (hpi : pi ≠ 0) (he : e ≠ 0) :
    (16 / pi) * B * ((2 / e) * E) = (32 / (pi * e)) * B * E := by
  have hpe : pi * e ≠ 0 := by
    intro h
    have h1 := sq_pos_of_ne_zero hpi
    have h2 := sq_pos_of_ne_zero he
    have h3 := OrderedRing.mul_pos h1 h2
    have h4 : (pi * e) * (pi * e) = (pi * pi) * (e * e) := by grind
    grind
  grind

/-- Fejer primal objective B^2-cancellation identity (Theorem 3.1):
    2*pi * ((4*t/pi)*B^2) - B * ((8*t/pi)*(pi*B - 2)) = (16/pi)*B*t. -/
theorem fejer_objective_cancellation {pi t B : K} (_hpi : pi ≠ 0) :
    2 * pi * ((4 * t / pi) * (B * B)) - B * ((8 * t / pi) * (pi * B - 2)) = (16 / pi) * B * t := by
  grind

/-- Integer rational bracket 3.747188 < 32/(pi*e) < 3.747191
    conditional on pi in [3.1415926, 3.1415927] and e in [2.7182818, 2.7182819]. -/
theorem cert_C0_lower_int :
    (3747188 : Int) * 31415927 * 27182819 < 32 * 1000000 * 10000000 * 10000000 := by
  decide

theorem cert_C0_upper_int :
    (32 : Int) * 1000000 * 10000000 * 10000000 < 3747191 * 31415926 * 27182818 := by
  decide

/-- Integer rational bracket 10.185916 < 32/pi < 10.185917 conditional on pi in [3.1415926, 3.1415927]. -/
theorem cert_32_over_pi_lower_int :
    (10185916 : Int) * 31415927 < 32 * 1000000 * 10000000 := by
  decide

theorem cert_32_over_pi_upper_int :
    (32 : Int) * 1000000 * 10000000 < 10185917 * 31415926 := by
  decide

/-- Integer rational bracket 2.955196 < (4/pi)*ln(32/pi) < 2.955198
    conditional on pi in [3.1415926, 3.1415927] and ln(32/pi) in [2.3210060, 2.3210061]. -/
theorem cert_third_term_const_lower_int :
    (2955196 : Int) * 31415927 < 4 * 23210060 * 1000000 := by
  decide

theorem cert_third_term_const_upper_int :
    (4 : Int) * 23210061 * 1000000 < 2955198 * 31415926 := by
  decide

/-- Strict containment of 32/(pi*e) inside the prior bracket [(4/pi)*e^{1/3}, 4]. -/
theorem cert_C0_strictly_inside_prior_bracket :
    (1777 : Int) * 1000 < 3747188 ∧ (3747191 : Int) < 4000000 := by
  decide

/-- Integer rational bracket for the conjectured second-order constant 32 / e^2 in (4.330728, 4.330730). -/
theorem cert_c1_bracket_int :
    (4330728 : Int) * 27182819 * 27182819 < 32 * 1000000 * 10000000 * 10000000 ∧
    (32 : Int) * 1000000 * 10000000 * 10000000 < 4330730 * 27182818 * 27182818 := by
  decide

end ExactConstant

/-! ## Section 3: Theorem 4.1 (Reversible 4*delta Bound & Passive Stieltjes Realization) -/

section ReversibleNoGo

variable {K : Type} [Field K] [LE K] [LT K]
  [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [OrderedRing K]

/-- Pointwise nonnegativity of the reversible Fourier deficit d(theta) = c^2 - g*c >= 0
    whenever |g| <= |c| (i.e. g^2 <= c^2), used in the direct proof of R_phys * Gamma_s <= 4*delta. -/
theorem reversible_deficit_nonneg {g c : K} (hgc : g * g ≤ c * c) :
    0 ≤ c * c - g * c := by
  have h1 : 0 ≤ (c - g) * (c - g) := sq_nonneg (c - g)
  have h2 : 0 ≤ c * c - g * g := by grind
  have hid : 2 * (c * c - g * c) = (c - g) * (c - g) + (c * c - g * g) := by grind
  have h01 : (0 : K) < 1 := OrderedRing.zero_lt_one
  grind

/-- Pointwise bound -2 * d * s <= 2 * d whenever d >= 0 and -1 <= s <= 1,
    underlying (pi/2) * r * Gamma_s = -2 * int d(theta)*sin(theta) dtheta <= 2*pi*delta. -/
theorem reversible_fourier_integrand_bound {d s : K} (hd : 0 ≤ d) (hs : -1 ≤ s) :
    -(2 * d * s) ≤ 2 * d := by
  have h1 : 0 ≤ 1 + s := by grind
  have hm : 0 ≤ 2 * d * (1 + s) := OrderedRing.mul_nonneg (by have h01 : (0 : K) < 1 := OrderedRing.zero_lt_one; grind) h1
  grind

/-- Final scaling step of the direct reversible 4*delta Fourier proof:
    if pi > 0 and (pi / 2) * G <= 2 * pi * delta, then G <= 4 * delta. -/
theorem reversible_fourier_4delta {pi delta G : K} (hpi : 0 < pi)
    (hbound : (pi / 2) * G ≤ 2 * pi * delta) :
    G ≤ 4 * delta := by
  have h01 : (0 : K) < 1 := OrderedRing.zero_lt_one
  have hpi2 : 0 < pi / 2 := div_pos_of_pos hpi (by grind)
  have hdiv := div_le_div_of_pos hbound hpi2
  have hl : (pi / 2) * G / (pi / 2) = G := by grind
  have hr : 2 * pi * delta / (pi / 2) = 4 * delta := by grind
  rw [hl, hr] at hdiv
  exact hdiv

/-- Derivative nonnegativity for the exact reversible angle ceiling (16/(3*pi))*cos^3(alpha) <= 4*delta
    with (2*alpha + sin(2*alpha))/pi = 1 - delta (setting eps = pi/2 - alpha, s = sin(eps), c = cos(eps)):
    d/deps [2*eps - sin(2*eps) - (4/3)*sin^3(eps)] = 4*sin^2(eps)*(1 - cos(eps)) >= 0. -/
theorem reversible_angle_deriv_nonneg {s c : K} (hc : c ≤ 1) :
    0 ≤ 4 * (s * s) * (1 - c) := by
  have h01 : (0 : K) < 1 := OrderedRing.zero_lt_one
  have hs2 : 0 ≤ s * s := sq_nonneg s
  have h1c : 0 ≤ 1 - c := by grind
  have h4s2 : 0 ≤ 4 * (s * s) := OrderedRing.mul_nonneg (by grind) hs2
  exact OrderedRing.mul_nonneg h4s2 h1c

/-- Exact norm-1 contraction bound for the Passive Stieltjes Self-Adjoint Relaxation Realization
    (Theorem 4.1): if w >= 0, P >= 0, cs^2 + w = 1, and s^2 <= w * P (Cauchy-Schwarz), then
    (cs*b + s)^2 + cs^2*a^2 + w*a^2 <= a^2 + b^2 + P. -/
theorem stieltjes_realization_norm_one {cs w a b s P : K}
    (hw : 0 ≤ w) (hP : 0 ≤ P) (hsum : cs * cs + w = 1)
    (hcs : s * s ≤ w * P) :
    (cs * b + s) * (cs * b + s) + (cs * cs) * (a * a) + w * (a * a) ≤
      a * a + b * b + P := by
  by_cases hw_zero : w = 0
  · have hs2 : s * s ≤ 0 := by rw [hw_zero] at hcs; grind
    have hs2_ge : 0 ≤ s * s := sq_nonneg s
    have hs : s = 0 := Classical.byContradiction fun hne => by
      have hp := sq_pos_of_ne_zero hne
      grind
    rw [hw_zero, hs]
    have hcs1 : cs * cs = 1 := by rw [hw_zero] at hsum; grind
    have h1 : (cs * b + 0) * (cs * b + 0) = (cs * cs) * (b * b) := by grind
    rw [h1, hcs1]
    grind
  · have hw_pos : 0 < w := by grind
    have hsq : 0 ≤ (w * b - cs * s) * (w * b - cs * s) := sq_nonneg (w * b - cs * s)
    have hrem : 0 ≤ w * P - s * s := by grind
    have htot : 0 ≤ (w * b - cs * s) * (w * b - cs * s) + (w * P - s * s) := by grind
    have hid : w * (b * b + P - (cs * b + s) * (cs * b + s)) =
        (w * b - cs * s) * (w * b - cs * s) + (w * P - s * s) := by
      have hw_sub : w = 1 - cs * cs := by grind
      grind
    have hmul_nonneg : 0 ≤ w * (b * b + P - (cs * b + s) * (cs * b + s)) := by
      rw [hid]; exact htot
    have hdiff_nonneg : 0 ≤ b * b + P - (cs * b + s) * (cs * b + s) := by
      have hdiv := div_le_div_of_pos hmul_nonneg hw_pos
      grind
    have ha_sum : (cs * cs) * (a * a) + w * (a * a) = a * a := by
      have h1 : (cs * cs) * (a * a) + w * (a * a) = (cs * cs + w) * (a * a) := by grind
      rw [h1, hsum]
      grind
    grind

/-- Exact Schur-complement dispersion identity for the Passive Stieltjes Realization:
    if omega*a = k*cs*b + k*J, omega*b = k*cs*a, omega*J = k*a*(w - Pi), and cs^2 + w = 1,
    then (omega^2 - k^2*(1 - Pi)) * a = 0. -/
theorem stieltjes_schur_complement_exact {omega k cs w Pi a b J : K}
    (h1 : omega * a = k * cs * b + k * J)
    (h2 : omega * b = k * cs * a)
    (h3 : omega * J = k * a * (w - Pi))
    (hsum : cs * cs + w = 1) :
    (omega * omega - k * k * (1 - Pi)) * a = 0 := by
  have hm : omega * (omega * a) = k * cs * (omega * b) + k * (omega * J) := by grind
  rw [h2, h3] at hm
  grind

end ReversibleNoGo

/-! ## Section 4: Theorem 5.1 (Kato Sectorial Corner-Map Exponents) -/

section KatoSectorial

variable {K : Type} [Field K] [LE K] [LT K]
  [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [OrderedRing K]

/-- Corner-map exponent identity p = pi / (2*(pi - phi)) = 1 / (2 - alpha) when alpha = 2*phi/pi. -/
theorem corner_exponent_identity {pi phi : K} (hpi : pi ≠ 0) (hden : pi - phi ≠ 0) :
    let alpha := 2 * phi / pi
    pi / (2 * (pi - phi)) = 1 / (2 - alpha) := by
  intro alpha
  have h2a : 2 - alpha = 2 * (pi - phi) / pi := by grind
  have h2a_ne : 2 - alpha ≠ 0 := by
    rw [h2a]
    intro h
    have h2ne : (2 : K) ≠ 0 := by have h01 : (0 : K) < 1 := OrderedRing.zero_lt_one; grind
    grind
  grind

/-- For alpha in [0, 1], the corner exponent p = 1/(2 - alpha) lies in [1/2, 1]. -/
theorem corner_exponent_bounds {alpha : K} (ha0 : 0 ≤ alpha) (ha1 : alpha ≤ 1) :
    (1 : K) / 2 ≤ 1 / (2 - alpha) ∧ 1 / (2 - alpha) ≤ 1 := by
  have h01 : (0 : K) < 1 := OrderedRing.zero_lt_one
  have hpos : 0 < 2 - alpha := by grind
  have h2pos : (0 : K) < 2 := by grind
  have hden_pos : 0 < 2 * (2 - alpha) := OrderedRing.mul_pos h2pos hpos
  have hle2 : 2 - alpha ≤ 2 := by grind
  have hge1 : 1 ≤ 2 - alpha := by grind
  constructor
  · have h1 := div_le_div_of_pos hle2 hden_pos
    have hl : (2 - alpha) / (2 * (2 - alpha)) = 1 / 2 := by grind
    have hr : 2 / (2 * (2 - alpha)) = 1 / (2 - alpha) := by grind
    rw [hl, hr] at h1
    exact h1
  · have h2 := div_le_div_of_pos hge1 hpos
    have hr : (2 - alpha) / (2 - alpha) = 1 := by grind
    rw [hr] at h2
    exact h2

/-- Half-disc Poisson kernel lower-bound algebra used in Theorem 5.1 Step 2:
    for y in [R, 2*R] (so R^2 <= y^2 <= 4*R^2) and R > 0,
    1/(R^2 + y^2) - 16/(256*R^2 + y^2) >= 1/(8*R^2). -/
theorem halfdisc_poisson_kernel_lower {R y2 : K} (hR : 0 < R)
    (hy_lo : R * R ≤ y2) (hy_hi : y2 ≤ 4 * (R * R)) :
    1 / (8 * (R * R)) ≤ 1 / (R * R + y2) - 16 / (256 * (R * R) + y2) := by
  have h01 : (0 : K) < 1 := OrderedRing.zero_lt_one
  have hR2 : 0 < R * R := sq_pos hR
  have hd1 : 0 < R * R + y2 := by grind
  have hd2 : 0 < 256 * (R * R) + y2 := by grind
  have h5 : R * R + y2 ≤ 5 * (R * R) := by grind
  have h257 : 257 * (R * R) ≤ 256 * (R * R) + y2 := by grind
  have hpart1 : 1 / (5 * (R * R)) ≤ 1 / (R * R + y2) := by
    have hp := OrderedRing.mul_pos (by grind : 0 < 5 * (R * R)) hd1
    have hdiv := div_le_div_of_pos h5 hp
    have hl : (R * R + y2) / ((5 * (R * R)) * (R * R + y2)) = 1 / (5 * (R * R)) := by grind
    have hr : (5 * (R * R)) / ((5 * (R * R)) * (R * R + y2)) = 1 / (R * R + y2) := by grind
    rw [hl, hr] at hdiv
    exact hdiv
  have hpart2 : 16 / (256 * (R * R) + y2) ≤ 16 / (257 * (R * R)) := by
    have hp := OrderedRing.mul_pos (by grind : 0 < 257 * (R * R)) hd2
    have hdiv := div_le_div_of_pos h257 hp
    have hl : (257 * (R * R)) / ((257 * (R * R)) * (256 * (R * R) + y2)) = 1 / (256 * (R * R) + y2) := by grind
    have hr : (256 * (R * R) + y2) / ((257 * (R * R)) * (256 * (R * R) + y2)) = 1 / (257 * (R * R)) := by grind
    rw [hl, hr] at hdiv
    have h16 : (0 : K) ≤ 16 := by grind
    have hd := OrderedRing.mul_nonneg h16 (by grind : 0 ≤ 1 / (257 * (R * R)) - 1 / (256 * (R * R) + y2))
    grind
  -- 1/5 - 16/257 = (257 - 80)/1285 = 177/1285 >= 1/8 (since 177*8 = 1416 >= 1285)!
  have hnum : (1 : K) / (8 * (R * R)) ≤ 1 / (5 * (R * R)) - 16 / (257 * (R * R)) := by
    have hdiff : 1 / (5 * (R * R)) - 16 / (257 * (R * R)) - 1 / (8 * (R * R)) =
        131 / (10280 * (R * R)) := by grind
    have hpos : 0 < 131 / (10280 * (R * R)) := div_pos_of_pos (by grind) (by grind)
    grind
  grind

end KatoSectorial

/-! ## Section 5: Theorem 6.1 (Non-Normal Delay-Line Causal Matrix Pencil) -/

section DelayLine

variable {K : Type} [Field K] [LE K] [LT K]
  [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [OrderedRing K]

/-- Quadratic-form bounds for D = [[delta, sqrt(delta)*b^T], [sqrt(delta)*b, I_m]] (Theorem 6.1):
    0 <= <x, D x> <= (1 + delta) * ||x||^2 for all delta >= 0 and ||b|| = 1. -/
theorem delay_line_D_bounds {delta sd a beta Y : K}
    (hd0 : 0 ≤ delta) (_hd1 : delta ≤ 1)
    (hsd : sd * sd = delta)
    (_hY : 0 ≤ Y) (hcs : beta * beta ≤ Y) :
    0 ≤ delta * (a * a) + 2 * sd * a * beta + Y ∧
    delta * (a * a) + 2 * sd * a * beta + Y ≤ (1 + delta) * (a * a + Y) := by
  constructor
  · have hsq : 0 ≤ (sd * a + beta) * (sd * a + beta) := sq_nonneg (sd * a + beta)
    have hrem : 0 ≤ Y - beta * beta := by grind
    have hid : delta * (a * a) + 2 * sd * a * beta + Y =
        (sd * a + beta) * (sd * a + beta) + (Y - beta * beta) := by grind
    rw [hid]
    grind
  · have hsq : 0 ≤ (a - sd * beta) * (a - sd * beta) := sq_nonneg (a - sd * beta)
    have hrem : 0 ≤ delta * (Y - beta * beta) := OrderedRing.mul_nonneg hd0 (by grind)
    have hid : (1 + delta) * (a * a + Y) - (delta * (a * a) + 2 * sd * a * beta + Y) =
        (a - sd * beta) * (a - sd * beta) + delta * (Y - beta * beta) := by grind
    grind

/-- From 0 <= q <= 2*N (with q = <x, D x>, N = ||x||^2), -N <= <x, (I - D) x> <= N (||V||_2 <= 1). -/
theorem contraction_from_0_2 {q N : K} (h0 : 0 ≤ q) (h2 : q ≤ 2 * N) :
    -N ≤ N - q ∧ N - q ≤ N := by
  constructor <;> grind

/-- Quadratic form <x, (2*I - S_m - S_m^T) x> on vectors x : Nat -> K of length n + 1. -/
def quadSym (x : Nat → K) : Nat → K
  | 0 => 2 * (x 0 * x 0)
  | n + 1 => quadSym x n + 2 * (x (n + 1) * x (n + 1)) - 2 * (x n * x (n + 1))

/-- Telescoping sum of squared adjacent differences sum_{j=0}^{n-1} (x_j - x_{j+1})^2. -/
def sumDiffSq (x : Nat → K) : Nat → K
  | 0 => 0
  | n + 1 => sumDiffSq x n + (x n - x (n + 1)) * (x n - x (n + 1))

theorem sumDiffSq_nonneg (x : Nat → K) : ∀ n : Nat, 0 ≤ sumDiffSq x n
  | 0 => by simp [sumDiffSq]
  | n + 1 => by
    simp only [sumDiffSq]
    have ih := sumDiffSq_nonneg x n
    have hs := sq_nonneg (x n - x (n + 1))
    grind

/-- All-dimensional telescoping identity (proved by induction for every m = n + 1 >= 1):
    <x, (2*I - S_m - S_m^T) x> = x_0^2 + x_n^2 + sum_{j=0}^{n-1} (x_j - x_{j+1})^2. -/
theorem delay_line_coercivity_identity (x : Nat → K) :
    ∀ n : Nat, quadSym x n = x 0 * x 0 + x n * x n + sumDiffSq x n
  | 0 => by
    simp only [quadSym, sumDiffSq]
    grind
  | n + 1 => by
    simp only [quadSym, sumDiffSq]
    have ih := delay_line_coercivity_identity x n
    rw [ih]
    grind

/-- Nonnegativity of <x, (2*I - S_m - S_m^T) x> for every dimension m = n + 1 >= 1. -/
theorem delay_line_accretive (x : Nat → K) (n : Nat) :
    0 ≤ quadSym x n := by
  rw [delay_line_coercivity_identity]
  have h0 := sq_nonneg (x 0)
  have hn := sq_nonneg (x n)
  have hd := sumDiffSq_nonneg x n
  grind

/-- Strict coercivity for every dimension m = n + 1 >= 1:
    if <x, (2*I - S_m - S_m^T) x> = 0, then x j = 0 for all j <= n. -/
theorem delay_line_strictly_coercive (x : Nat → K) :
    ∀ n : Nat, quadSym x n = 0 → ∀ j : Nat, j ≤ n → x j = 0 := by
  intro n hq
  rw [delay_line_coercivity_identity] at hq
  have h0_nn := sq_nonneg (x 0)
  have hn_nn := sq_nonneg (x n)
  have hd_nn := sumDiffSq_nonneg x n
  have hx0_sq : x 0 * x 0 = 0 := by grind
  have hx0 : x 0 = 0 := Classical.byContradiction fun hne => by
    have hp := sq_pos_of_ne_zero hne
    grind
  have hds_zero : sumDiffSq x n = 0 := by grind
  have hadj : ∀ k : Nat, k ≤ n → sumDiffSq x k = 0 → ∀ j : Nat, j ≤ k → x j = x 0 := by
    intro k
    induction k with
    | zero =>
      intro _ _ j hj
      have hj0 : j = 0 := Nat.eq_zero_of_le_zero hj
      rw [hj0]
    | succ k ih =>
      intro hkn hsk j hj
      simp only [sumDiffSq] at hsk
      have hk_nn := sumDiffSq_nonneg x k
      have hd_sq_nn := sq_nonneg (x k - x (k + 1))
      have hsk0 : sumDiffSq x k = 0 := by grind
      have hdiff0 : (x k - x (k + 1)) * (x k - x (k + 1)) = 0 := by grind
      have heq_step : x (k + 1) = x k := Classical.byContradiction fun hne => by
        have hne_d : x k - x (k + 1) ≠ 0 := by grind
        have hp := sq_pos_of_ne_zero hne_d
        grind
      cases Nat.eq_or_lt_of_le hj with
      | inl hjeq =>
        rw [hjeq, heq_step]
        exact ih (Nat.le_of_succ_le hkn) hsk0 k (Nat.le_refl k)
      | inr hjlt =>
        exact ih (Nat.le_of_succ_le hkn) hsk0 j (Nat.le_of_lt_succ hjlt)
  intro j hj
  rw [hadj n (Nat.le_refl n) hds_zero j hj, hx0]

/-- Exact finite triangular sum sum_{j=0}^{m-1} (m - j) = m*(m + 1)/2 in Nat. -/
def delayNumSum (m : Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => delayNumSum m k + (m - k)

theorem two_mul_delayNumSum (m : Nat) :
    ∀ k : Nat, k ≤ m → 2 * delayNumSum m k = k * (2 * m + 1 - k) := by
  intro k
  induction k with
  | zero =>
    intro _
    simp [delayNumSum]
  | succ k ih =>
    intro hkm
    simp only [delayNumSum]
    have hle : k ≤ m := Nat.le_of_succ_le hkm
    have ihk := ih hle
    have hz : ((2 * (delayNumSum m k + (m - k)) : Nat) : Int) =
        (((k + 1) * (2 * m + 1 - (k + 1)) : Nat) : Int) := by
      have hih_z : ((2 * delayNumSum m k : Nat) : Int) = ((k * (2 * m + 1 - k) : Nat) : Int) :=
        congrArg Int.ofNat ihk
      grind
    exact Int.ofNat.inj hz

/-- All-m delay-line attenuation numerator identity: 2 * sum_{j=0}^{m-1} (m - j) = m * (m + 1). -/
theorem delay_line_exact_attenuation_sum (m : Nat) :
    2 * delayNumSum m m = m * (m + 1) := by
  have h := two_mul_delayNumSum m m (Nat.le_refl m)
  have heq : 2 * m + 1 - m = m + 1 := by omega
  rw [heq] at h
  exact h

/-- Field-level attenuation identity: with C = m / L and A_m(0) = (m + 1) / (2 * C),
    Gamma_s = 2 * delta * A_m(0) = delta * L * (1 + 1 / m). -/
theorem delay_line_gamma_formula {delta L m : K} (hL : L ≠ 0) (hm : m ≠ 0) :
    let C := m / L
    let A0 := (m + 1) / (2 * C)
    2 * delta * A0 = delta * L * (1 + 1 / m) := by
  intro C A0
  have h2 : (2 : K) ≠ 0 := by have h01 : (0 : K) < 1 := OrderedRing.zero_lt_one; grind
  have hC : C ≠ 0 := by
    intro h
    have hmul : C * L = m := by grind
    grind
  grind

/-- Rational breach certificate at L = 6, m = 80 (N = 81):
    given Rouche radius R_cert >= 74/100, R_cert * Gamma_s / delta >= (74/100) * 6 * (81/80) > 4. -/
theorem cert_delay_line_breaches_reversible_4 :
    (4 : Int) * (100 * 80) < 74 * 6 * 81 := by
  decide

/-- Rational breach certificate at L = 30, m = 1600 (N = 1601):
    given Rouche radius R_cert >= 19/20, R_cert * Gamma_s / delta >= (19/20) * 30 * (1601/1600) > 28.5. -/
theorem cert_delay_line_N1601_gt_28 :
    (285 : Int) * (20 * 1600) < 10 * 19 * 30 * 1601 := by
  decide

end DelayLine

end StiffSoundPhaseDiagram
