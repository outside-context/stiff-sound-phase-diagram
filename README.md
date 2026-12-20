# Sharp Stiff-Fluid Sound Asymptotics and Sectorial Bounds for Causal Relaxation Systems

![Overview of exact constant 32/(pi*e), sampled Kato LP scaling, and delay-line pencils exceeding 4*delta](assets/overview.png)

Standalone manuscript, supplementary zero-dependency Lean 4 algebraic/coercivity package (`v4.36.0`), and reproducible Python 3 verification suite accompanying:

> **Sharp Stiff-Fluid Sound Asymptotics and Sectorial Bounds for Causal Relaxation Systems**  
> Whetstone Math (December 2026) — [`paper/main.pdf`](paper/main.pdf)

---

## Two Principal Theorems

1. **Exact Stiff-Fluid Constant & Three-Term Asymptotic Law (Theorem 3.1):**
   Using the canonical strip outer phase $`\Phi_B'(z) = B + \frac{2}{\pi}(1 - z\coth z)`$, a doubled-strip capped Clark-measure dual comb, and a one-sided Fejér primal certificate,

   $$\lim_{B\to\infty}\frac{\Delta(B)}{B\,e^{-\frac{\pi}{2}B}} = \frac{32}{\pi e} = 3.747189217556426\ldots,$$

   yielding the three-term asymptotic equality for the full-disc analytic extremum $`\mathcal{E}_{\mathrm{disc}}`$ (an asymptotic upper bound on every compatible physical or operator class, approaching the leading-order Legendre surrogate from below):

   ```math
   \mathcal{E}_{\mathrm{disc}}(1-\delta) = \frac{4}{\pi}\,\delta\ln\!\left(\frac{32}{\pi\,\delta}\ln\frac{1}{\delta}\right) + o(\delta) \qquad (\delta = 1 - c_s \downarrow 0).
   ```

2. **Kato $`\rho`$-Sectorial Fractional-Logarithmic Law & Sharp Realizations (Theorem 5.1, Theorem 6.1, Proposition 6.2, Theorem 6.3):**
   Across dissipative causal pencils $`kV - iH`$ ($`V = V^\dagger`$, $`\lVert V \rVert_{\mathrm{op}} \le 1`$, $`\operatorname{Re} H \succeq 0`$) with uniform Kato $`\rho`$-sectoriality $`W(H) \subset \{\operatorname{Re} z \ge 0,\;\lvert\operatorname{Im} z\rvert \le \rho\operatorname{Re} z\}`$,

   ```math
   \mathcal{E}_{\mathrm{pencil},\rho}(1-\delta) \asymp_\rho \delta\left(\ln\frac{1}{\delta}\right)^{\frac{2}{\pi}\arctan\rho}.
   ```

   Breaching $`O(\delta)`$ to reach $`\delta\ln(1/\delta)`$ requires unbounded sectoriality ($`\rho \to \infty`$) and diverging degree ($`N \to \infty`$), **not** non-normality: an accretive all-pass $`\arctan`$-cascade pencil (Theorem 6.3) attains the leading coefficient $`\frac{4}{\pi}`$.

   Finite orthogonal power dilation (Corollary 6.4) proves that the same leading coefficient is asymptotically sharp even for causal pencils with a real, normal, strictly accretive nonhydrodynamic relaxation block (the full generator $`kV - i\mathcal{H}`$ is generally nonnormal): $`\lim_{\delta\downarrow 0}\mathcal{E}_{\mathrm{normal}}(1-\delta)/(\delta L) = \lim_{\delta\downarrow 0}\mathcal{E}_{\mathrm{pencil},\infty}(1-\delta)/(\delta L) = \frac{4}{\pi}`$ with $`L = \ln(1/\delta)`$.

---

## Operator Scaling Summary

| Class | Stiff-Fluid Scaling | Witness / Mechanism | Result |
| :--- | :--- | :--- | :--- |
| Reversible 1st-sheet ($`\rho = 0`$): linearized Boltzmann & Stieltjes | $`R_{\mathrm{phys}}\Gamma_s \le 4\delta`$ | Self-adjoint realizations; 1-pole Stieltjes $`(2+o(1))\delta`$ | Thm 4.1 |
| Fixed finite algebraic degree $`N < \infty`$ | $`R_{\mathrm{phys}}\Gamma_s \le C_N\delta`$, $`C_N = \Theta(N)`$ | Projective compactness; GZN $`C_N \ge 2(N-1)`$ & Jensen UB | Thm 4.2, Prop 4.3 |
| Uniform Kato $`\rho`$-sectorial ($`0 \le \rho < \infty`$) | $`\mathcal{E}_{\mathrm{pencil},\rho} \asymp_\rho \delta\,(\ln\frac{1}{\delta})^{\frac{2}{\pi}\arctan\rho}`$ | Corner harmonic measure & fractional shift $`C_m(I - S_m)^\alpha`$ | Thm 5.1 |
| Unbounded sectoriality, explicit family with **normal** relaxation block ($`\delta = e^{-m}`$) | $`R_{\mathrm{phys}}\Gamma_s \ge \frac{1}{4}\delta(\ln\frac{1}{\delta} + 1)`$ | Normal block $`H = Y^{-1}`$ + Woodbury Rouché | Prop 6.2 |
| Unbounded sectoriality, **non-normal** delay-line ($`\operatorname{Re} H_m \succ 0`$) | $`(1 + o(1))\,\delta\ln\frac{1}{\delta}`$ ($`\frac{\pi}{4}`$ of $`\frac{4}{\pi}\delta L`$) | $`H_m = \frac{m}{L}(I - S_m)`$ | Thm 6.1 |
| Unrestricted finite dissipative pencils, and pencils with real normal strictly accretive relaxation block | $`\lim \mathcal{E}/(\delta L) = \frac{4}{\pi}`$ (asymptotically sharp) | All-pass $`\arctan`$-cascade + finite orthogonal dilation | Thm 6.3, Cor 6.4 |
| Unrestricted full-disc microcausality | $`\frac{4}{\pi}\delta\ln(\frac{32}{\pi\delta}\ln\frac{1}{\delta}) + o(\delta)`$ | Canonical outer phase + Clark comb & Fejér certificate | Thm 3.1 |

---

## Quick Reproduction & Verification Scope

- **Manuscript (`paper/main.pdf`):** All main analytic and operator-theoretic theorems are proved classically in Sections 2–6.
- **Python 3 verification (`scripts/verify.py`, `scripts/test_verify_negative.py`):** Runs under `python3 -B -O` (zero bare `assert`s, 49 targeted fail-closed `VerificationError` regression controls). Combines 50-digit Arb feasible strip witnesses, 50/100-digit Arb scalar Rouché & speed-deficit checks (`acb` full-circle covering for Theorem 6.3, Levy–Shalit dilation convergence for Corollary 6.4), float64 matrix consistency checks, and a sampled Kato LP diagnostic. See `THEOREM_MAP.json` for per-claim provenance.
- **Supplementary Lean 4 package (`lean/StiffSoundPhaseDiagram.lean`):** Zero-dependency `leanprover/lean4:v4.36.0` (no Mathlib, zero `sorry`, zero `native_decide`). Audits 34 supplementary algebraic/coercivity declarations (including 10 conditional integer bracket checks); the main analytic theorems are **not** formalized in Lean.

```bash
# 1. Verify supplementary zero-dependency Lean 4 package (Lean v4.36.0)
(cd lean && lake build)

# 2. Run Python 3 verification suite and 49 negative controls
python3 -m pip install -r requirements.txt
python3 -B -O scripts/verify.py
python3 -B -O scripts/test_verify_negative.py

# 3. Regenerate vector PDF figures and assets/overview.png from certs/verification_receipt.json
python3 -B -O paper/generate_figs.py
```

---

## Repository Layout & Companion Preprints

- `paper/main.tex`, `paper/main.pdf` — Self-contained 26-page manuscript
- `paper/generate_figs.py`, `paper/figures/*.pdf` — Vector PDF figures built from `certs/verification_receipt.json`
- `lean/StiffSoundPhaseDiagram.lean`, `lean/StiffSoundPhaseDiagram/AxiomAudit.lean` — Supplementary Lean 4 package (34 declarations)
- `scripts/verify.py`, `scripts/test_verify_negative.py`, `certs/verification_receipt.json` — Independent Python 3 suite & receipts
- `THEOREM_MAP.json`, `BUILD_RECEIPT.log`, `MANIFEST.json`, `SHA256SUMS.txt` — Provenance map, build log, and checksums
- **Companion Hexagon preprints:** [`hexagon:2612.03779v1`](https://hexagonmath.org/2612.03779v1), [`hexagon:2612.03775v1`](https://hexagonmath.org/2612.03775v1), [`hexagon:2612.03782v1`](https://hexagonmath.org/2612.03782v1)

## License & Provenance

Released under the [MIT License](LICENSE). Analytical derivations, manuscript drafting, the supplementary Lean 4 package, and verification scripts were produced primarily via AI-assisted mathematical research workflows under human direction and oversight; all mathematical claims rest solely on the explicit proofs in `paper/main.pdf` and the reproducible verification artifacts in this repository.
