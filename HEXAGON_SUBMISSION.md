# Hexagon Submission Metadata

- **Title:** Sharp Stiff-Fluid Sound Asymptotics and Sectorial Bounds for Causal Relaxation Systems
- **Author:** Whetstone Math
- **Date:** December 2026
- **Primary Subject:** Mathematical Physics (`math-ph`); High Energy Physics - Theory (`hep-th`); Complex Variables (`math.CV`)
- **Manuscript:** `paper/main.pdf` (26 pages, 3 figures, 3 tables)
- **Verification Artifacts:**
  - `scripts/verify.py` + `scripts/test_verify_negative.py` (50-digit Arb Taylor-model feasible witnesses; 100-digit Arb speed-deficit & scalar Rouché checks for normal pencils; 50-digit complex-Arb `acb` full-circle Rouché certification for Theorem 6.3; finite orthogonal dilation checks for Corollary 6.4; float64 matrix consistency checks; and 49 `VerificationError` negative controls under `python3 -B -O`)
  - `lean/StiffSoundPhaseDiagram.lean` + `lean/StiffSoundPhaseDiagram/AxiomAudit.lean` (supplementary Lean `v4.36.0` package, zero Mathlib, 34 declarations, 0 `sorry`, 0 `native_decide`)
  - `certs/verification_receipt.json`, `THEOREM_MAP.json`, `BUILD_RECEIPT.log`

## Abstract

Relativistic microcausality restricts any gapless hydrodynamic sound branch $\omega(k)=c_s k-\frac{i}{2}\Gamma_s k^2+O(k^3)$ that remains a physical mode on a complex-momentum disc $|k|<R_{\mathrm{phys}}$ to satisfy $\operatorname{Im}\omega(k)\le|\operatorname{Im} k|$ throughout $|k|<R_{\mathrm{phys}}$. Building on a self-contained full-disc measure reduction and strip strong duality, we prove the exact limiting strip constant $C_0(\infty)=\lim_{B\to\infty}\Delta(B)/(Be^{-\frac{\pi}{2}B})=\frac{32}{\pi e}$ via the canonical outer phase $\Phi_B'(z)=B+\frac{2}{\pi}(1-z\coth z)$, yielding the sharp three-term asymptotic law $\mathcal{E}_{\mathrm{disc}}(1-\delta)=\frac{4}{\pi}\delta\ln(\frac{32}{\pi\delta}\ln\frac{1}{\delta})+o(\delta)$ (Theorem 3.1, an asymptotic upper bound on compatible physical and operator classes). Across causal dissipative pencils $kV-iH$ ($V=V^\dagger$, $\|V\|_{\mathrm{op}}\le 1$, $\operatorname{Re} H\succeq 0$), we prove that uniform Kato $\rho$-sectoriality yields the two-sided fractional-logarithmic law $\mathcal{E}_{\mathrm{pencil},\rho}(1-\delta)\asymp_\rho \delta(\ln\frac{1}{\delta})^{\frac{2}{\pi}\arctan\rho}$ (Theorem 5.1), interpolating between linear $4\delta$ and $C_N\delta$ ($C_N=\Theta(N)$, $C_N\ge 2(N-1)$) ceilings for reversible kinetic/Stieltjes operators and fixed-degree algebraic curves (Theorems 4.1 and 4.2, Proposition 4.3) and full $\delta\ln\frac{1}{\delta}$ scaling as $\rho\to\infty$. Crucially, unbounded sectoriality is distinct from non-normality: full $\Omega(\delta\ln\frac{1}{\delta})$ scaling is realized by an explicit family with a normal relaxation block (Proposition 6.2) and by strictly coercive delay-line chains (Theorem 6.1), an accretive all-pass $\arctan$-cascade pencil attains the leading coefficient $\frac{4}{\pi}$ (Theorem 6.3), and finite orthogonal power dilation shows the same leading coefficient persists for causal pencils with a real, normal, strictly accretive nonhydrodynamic relaxation block: $\lim_{\delta\downarrow 0}\mathcal{E}_{\mathrm{normal}}(1-\delta)/(\delta\ln\frac{1}{\delta})=\lim_{\delta\downarrow 0}\mathcal{E}_{\mathrm{pencil},\infty}(1-\delta)/(\delta\ln\frac{1}{\delta})=\frac{4}{\pi}$ (Corollary 6.4).

## Companion Hexagon Works

- `hexagon:2612.03779v1` — *The Full-Disc Hydrohedron: Sharp Diffusion Bounds and Sound Attenuation Near the Light Cone*
- `hexagon:2612.03775v1` — *Two-Term Logarithmic Asymptotics of the Stiff-Fluid Sound Hydrohedron*
- `hexagon:2612.03782v1` — *Realizable Hydrodynamic Dispersion Relations: Reversible-to-RTA Collapse, Nonreversible Coercive Envelopes, and a Certified Nonreversible Separation Witness*

## AI-Provenance Disclosure

Analytical derivations, manuscript drafting, the supplementary zero-dependency Lean 4 package, and the Python 3 verification and figure-generation scripts were produced primarily via AI-assisted mathematical research workflows under human direction and oversight. Independent line-by-line human verification of every analytic step has not been performed; all claims rest solely on the self-contained proofs in `paper/main.pdf` and the reproducible verification artifacts in this archive.
