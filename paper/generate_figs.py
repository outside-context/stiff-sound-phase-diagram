#!/usr/bin/env python3
"""
Generate publication-grade vector PDF figures and GitHub overview PNG for:
  "Sharp Stiff-Fluid Sound Asymptotics and Sectorial Bounds for Causal
   Relaxation Systems"

Reads ALL numerical data strictly from `certs/verification_receipt.json`.
Zero bare `assert` statements; runs cleanly under `python3 -B -O`.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def require(cond: bool, msg: str) -> None:
    if not cond:
        print(f"FIGURE GENERATION ERROR: {msg}", file=sys.stderr)
        raise SystemExit(1)


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 10.2,
        "axes.titlesize": 10.2,
        "legend.fontsize": 7.8,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "axes.linewidth": 0.9,
        "lines.linewidth": 1.8,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "pdf.compression": 6,
    })


def asymp_legendre_envelope(L_arr: np.ndarray) -> np.ndarray:
    """Solve delta = C0*(pi*B/2 - 1)*exp(-pi*B/2) vectorized to get 2*inf_{B>=2}[B*d + C0*B*exp(-pi*B/2)]/d."""
    C0 = 32.0 / (math.pi * math.e)
    out = np.empty_like(L_arr, dtype=float)
    for idx, L in enumerate(L_arr):
        d = math.exp(-float(L))
        B = (2.0 / math.pi) * (float(L) + math.log(max(float(L), 2.0)) + math.log(C0))
        for _ in range(25):
            ex = math.exp(-0.5 * math.pi * B)
            f = C0 * (0.5 * math.pi * B - 1.0) * ex - d
            df = C0 * (0.5 * math.pi) * (2.0 - 0.5 * math.pi * B) * ex
            step = f / df
            B -= step
            if abs(step) < 1e-13:
                break
        out[idx] = 2.0 * (B * d + C0 * B * math.exp(-0.5 * math.pi * B)) / d
    return out


def make_fig1(receipt: dict, out_pdf: pathlib.Path) -> None:
    """Figure 1: Convergence of C_0(B) -> 32/(pi*e) (true log-B axis) and 50-digit Arb KKT residual."""
    C0_ex = 32.0 / (math.pi * math.e)
    c1_ex = 32.0 / (math.e ** 2)

    sd_rows = receipt["check_2_strong_duality"]
    Bs_all = np.array([r["B"] for r in sd_rows], dtype=float)
    C0_ub_all = np.array([r["C0_dual_UB"] for r in sd_rows], dtype=float)
    c1_kkt = np.array([r["c1_kkt_est"] for r in sd_rows], dtype=float)
    diffs_kkt = c1_kkt * np.exp(-0.5 * math.pi * Bs_all)

    fejer_rows = receipt["check_3_fejer_primal"]
    Bs_fej = np.array([r["B"] for r in fejer_rows], dtype=float)
    C0_fej = np.array([r["C0_lb"] for r in fejer_rows], dtype=float)
    mero_B = float(receipt["check_4_meromorphic_dual"]["B"])
    mero_ub = float(receipt["check_4_meromorphic_dual"]["C0_ub"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.9))

    # Left panel: TRUE logarithmic B-axis
    ax1.axhline(4.0, color="#8c564b", ls="--", lw=1.3, label=r"Uniform Jacobi-$\mathrm{dn}$ comb ($4$)")
    ax1.axhline(4.0 / math.pi * math.exp(1.0 / 3.0), color="#7f7f7f", ls=":", lw=1.4,
                label="Fixed-phase Fejér LB ($\\frac{4}{\\pi}e^{1/3}\\approx 1.777$)")
    ax1.axhline(C0_ex, color="#1f77b4", ls="-", lw=2.0,
                label=r"Exact limit $C_0(\infty)=\frac{32}{\pi e}\approx 3.7472$")
    ax1.semilogx(Bs_all, C0_ub_all, "o", color="#d62728", ms=5.2, zorder=5,
                 label=r"Arb dual UB $C_0^{\mathrm{UB}}(B)$ ($B=6\ldots 14$)")
    ax1.semilogx([mero_B], [mero_ub], "s", color="#2ca02c", ms=6.2, zorder=6,
                 label=f"Arb meromorphic UB ($B=12$: {mero_ub:.4f})")
    ax1.semilogx(Bs_fej, C0_fej, "^-", color="#9467bd", ms=6.2, lw=1.3, zorder=5,
                 label="Outer-phase Fejér est. ($n=4,8,16$)")
    ax1.set_xlim(4.0, 1.4e5)
    ax1.set_ylim(1.55, 4.25)
    ax1.set_xlabel(r"Legendre multiplier $B$ (log scale)")
    ax1.set_ylabel(r"Normalized strip excess $\Delta(B)/(B e^{-\pi B/2})$")
    ax1.set_title(r"(a) Collapse of $[\frac{4}{\pi}e^{1/3}, 4]$ to exact $\frac{32}{\pi e}$")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.2)
    ax1.grid(True, which="both", alpha=0.25)

    # Right panel: Log-scale decay & 50-digit Arb KKT residual inset (zero overlap!)
    ax2.semilogy(Bs_all, diffs_kkt, "o-", color="#d62728", ms=5.5,
                 label=r"$C_0^{\mathrm{KKT}}(B) - \frac{32}{\pi e}$ (50-digit Arb)")
    B_line = np.linspace(5.8, 14.4, 200)
    ax2.semilogy(B_line, c1_ex * np.exp(-0.5 * math.pi * B_line), "--", color="#1f77b4", lw=1.6,
                 label=r"Conjecture 3.2: $\frac{32}{e^2}\,e^{-\pi B/2}$")
    ax2.set_xlim(5.6, 14.5)
    ax2.set_ylim(2e-13, 3e-3)
    ax2.set_xlabel(r"Legendre multiplier $B$")
    ax2.set_ylabel(r"Excess above limit $C_0(B) - \frac{32}{\pi e}$")
    ax2.set_title(r"(b) Exponential decay & conjectured $c_1 = \frac{32}{e^2}$")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.8)
    ax2.grid(True, which="both", alpha=0.25)

    ax_in = ax2.inset_axes([0.13, 0.13, 0.44, 0.36])
    ax_in.plot(Bs_all[1:], c1_kkt[1:], "o-", color="#d62728", ms=4.0, lw=1.3)
    ax_in.axhline(c1_ex, color="#1f77b4", ls="--", lw=1.2)
    ax_in.set_title(r"KKT $(C_0-\frac{32}{\pi e})e^{\pi B/2}$", fontsize=7.4)
    ax_in.set_xticks([8, 10, 12, 14])
    ax_in.set_ylim(4.3301, 4.3309)
    ax_in.set_yticks([4.3302, 4.3305, 4.3308])
    ax_in.set_yticklabels(["4.3302", "4.3305", "4.3308"])
    ax_in.tick_params(labelsize=7.0)
    ax_in.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_pdf, metadata={"CreationDate": None, "Producer": "", "Creator": ""})
    plt.close(fig)


def make_fig2(receipt: dict, out_pdf: pathlib.Path) -> None:
    """Figure 2: Kato rho-sectorial scaling law & sampled truncated LP vs. asymptotic Legendre envelope."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.9))

    # Left panel: Exact analytic exponent alpha(rho) = (2/pi)*arctan(rho)
    rhos = np.logspace(-2, 2.5, 400)
    alphas = (2.0 / math.pi) * np.arctan(rhos)
    ax1.semilogx(rhos, alphas, color="#1f77b4", lw=2.2, label=r"Theorem 5.1: $\alpha(\rho)=\frac{2}{\pi}\arctan\rho$")
    pts_rho = [0.5, 1.0, 2.0]
    pts_al = [(2.0 / math.pi) * math.atan(r) for r in pts_rho]
    ax1.plot(pts_rho, pts_al, "o", color="#d62728", ms=5.8, zorder=5,
             label=r"Analytic $\alpha(\rho)$ at LP-sampled $\rho$")
    ax1.annotate(r"$\rho\leq 1,\;\alpha=\frac{1}{2}$" + "\n" + r"(fractional shift pencil)",
                 xy=(1.0, 0.5), xytext=(2.4, 0.30),
                 arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0), fontsize=8.0)
    ax1.axhline(0.0, color="#2ca02c", ls=":", lw=1.3, label=r"Reversible $\rho=0$: $O(\delta)$ (Thm 4.1)")
    ax1.axhline(1.0, color="#9467bd", ls="--", lw=1.3, label=r"Unbounded $\rho\to\infty$: $\delta\ln(1/\delta)$ (Thm 3.1)")
    ax1.set_ylim(-0.06, 1.08)
    ax1.set_xlabel(r"Kato sectoriality constant $\rho = \tan\phi$")
    ax1.set_ylabel(r"Logarithmic exponent $\alpha(\rho)$")
    ax1.set_title(r"(a) Sectorial exponent law $\delta(\ln\frac{1}{\delta})^{\alpha(\rho)}$")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.4)
    ax1.grid(True, which="both", alpha=0.25)

    # Right panel: Sampled truncated Kato LP vs. asymptotic Legendre envelope & 3-term asymptote
    lp_rows = receipt["check_6_kato"]["sampled_truncated_kato_lp"]
    colors = {0.5: "#2ca02c", 1.0: "#1f77b4", 2.0: "#ff7f0e", "inf": "#d62728"}
    for row in lp_rows:
        rho = row["rho"]
        Ls = np.log(1.0 / np.array(row["deltas"], dtype=float))
        lbl = r"Sampled LP $\rho=\infty$" if rho == "inf" else rf"Sampled LP $\rho={rho:g}$ ($\alpha={row['alpha']:.2f}$)"
        ax2.plot(Ls, row["RG_over_delta"], "o-", color=colors[rho], ms=4.8, label=lbl)

    L_grid = np.linspace(4.2, 12.0, 120)
    env_curve = asymp_legendre_envelope(L_grid)
    three_term = (4.0 / math.pi) * (L_grid + np.log(L_grid) + math.log(32.0 / math.pi))
    ax2.plot(L_grid, env_curve, "--", color="#222222", lw=1.5, label=r"Asymptotic Legendre envelope ($C_0$)")
    ax2.plot(L_grid, three_term, ":", color="#7f7f7f", lw=1.3, label=r"3-term asymptote (from below)")
    ax2.axhline(4.0, color="#000000", ls="-.", lw=1.1, label=r"Reversible ceiling $4\delta$ (Thm 4.1)")
    ax2.set_xlabel(r"$L = \ln(1/\delta)$")
    ax2.set_ylabel(r"Diagnostic $R\Gamma_s / \delta$")
    ax2.set_title(r"(b) Sampled truncated Kato LP vs. Legendre envelope")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.0)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_pdf, metadata={"CreationDate": None, "Producer": "", "Creator": ""})
    plt.close(fig)


def make_fig3(receipt: dict, out_pdf: pathlib.Path) -> None:
    """Figure 3: Real delay-line PDEs (50-digit Arb Rouche) vs. Legendre envelope & reversible models."""
    dl = receipt["check_7_realizations"]["delay_line"]
    Ls = np.array([r["L"] for r in dl], dtype=float)
    cert_vals = np.array([r["R_cert_Gamma_s_over_delta"] for r in dl], dtype=float)
    crit_vals = np.array([r["R_crit_Gamma_s_over_delta"] for r in dl], dtype=float)

    fp = receipt["check_6_kato"]["fractional_pencil"]
    L_fp = np.array([r["L"] for r in fp], dtype=float)
    fp_vals = np.array([r["R_cert"] * r["Gs_over_delta"] for r in fp], dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.9))

    # Left: Delay-line vs asymptotic Legendre envelope vs reversible 4*delta vs rho<=1 fractional pencil
    L_line = np.linspace(5.0, 31.0, 140)
    env_line = asymp_legendre_envelope(L_line)
    ax1.plot(L_line, env_line, "--", color="#1f77b4", lw=1.8, label=r"Asymptotic Legendre envelope (Thm 3.1)")
    ax1.plot(L_line, L_line, ":", color="#7f7f7f", lw=1.3, label=r"Delay-line asymptote $L$ ($\pi/4$ of $\frac{4}{\pi}L$)")
    ax1.plot(Ls, crit_vals, "s-", color="#ff7f0e", ms=5.2, label=r"Delay-line $R_{\mathrm{crit}}\Gamma_s/\delta$ (est.)")
    ax1.plot(Ls, cert_vals, "o-", color="#d62728", ms=5.5, label="Delay-line Arb Rouché $R_{\\mathrm{cert}}\\Gamma_s/\\delta$")
    ax1.axhline(4.0, color="#2ca02c", ls="-.", lw=1.5, label=r"Reversible ceiling $4\delta$ (Thm 4.1)")
    ax1.plot(L_fp, fp_vals, "^-", color="#9467bd", ms=5.2, label=r"$\rho\leq 1$ shift pencil ($\propto \sqrt{L}$)")
    ax1.set_xlabel(r"$L = \ln(1/\delta)$")
    ax1.set_ylabel(r"Normalized sound attenuation $R\Gamma_s / \delta$")
    ax1.set_title(r"(a) Delay-line PDEs approach $\pi/4$ ($78.5\%$) asymptotically")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.2)
    ax1.grid(alpha=0.25)

    # Right: Reversible microscopic models (1+1d Boltzmann RTA & 1-pole Stieltjes)
    rta = receipt["check_5_reversible"]["rta"]
    st = receipt["check_5_reversible"]["stieltjes_1pole"]
    ax2.loglog([r["delta"] for r in rta], [r["R_Gs_over_delta"] for r in rta],
               "o-", color="#1f77b4", ms=6.0, label=r"1+1d Boltzmann RTA (cut-edge scale $\kappa_{\mathrm{cut}}$)")
    ax2.loglog([r["delta"] for r in st], [r["R_Gs_over_delta"] for r in st],
               "s-", color="#2ca02c", ms=5.5, label=r"1-pole passive Stieltjes ($R\Gamma_s/\delta \to 2$)")
    ax2.axhline(4.0, color="#d62728", ls="--", lw=1.5, label=r"Reversible ceiling $R_{\mathrm{phys}}\Gamma_s/\delta \leq 4$ (Thm 4.1)")
    ax2.invert_xaxis()
    ax2.set_ylim(5e-3, 8.0)
    ax2.set_xlabel(r"Stiff-fluid distance $\delta = 1 - c_s$ (decreasing $\rightarrow$)")
    ax2.set_ylabel(r"$R\Gamma_s / \delta$")
    ax2.set_title(r"(b) Reversible microscopic models obey $R_{\mathrm{phys}}\Gamma_s \leq 4\delta$")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.4)
    ax2.grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_pdf, metadata={"CreationDate": None, "Producer": "", "Creator": ""})
    plt.close(fig)


def make_overview_png(receipt: dict, out_png: pathlib.Path) -> None:
    """Hero 3-panel PNG overview for README / GitHub presentation (honest labels, zero metadata)."""
    C0_ex = 32.0 / (math.pi * math.e)
    sd_rows = receipt["check_2_strong_duality"]
    fejer_rows = receipt["check_3_fejer_primal"]
    mero_ub = float(receipt["check_4_meromorphic_dual"]["C0_ub"])
    lp_rows = receipt["check_6_kato"]["sampled_truncated_kato_lp"]
    dl = receipt["check_7_realizations"]["delay_line"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.1))

    # Panel 1: Exact constant 32/(pi*e) on true log-B axis
    ax1.axhline(4.0, color="#8c564b", ls="--", lw=1.3, label="Uniform comb (4.000)")
    ax1.axhline(C0_ex, color="#1f77b4", lw=2.2, label=f"Thm 3.1: 32/(pi*e) = {C0_ex:.4f}")
    ax1.axhline(4.0 / math.pi * math.exp(1.0 / 3.0), color="#7f7f7f", ls=":", lw=1.4, label="Fixed-phase Fejér (1.777)")
    ax1.semilogx([r["B"] for r in sd_rows], [r["C0_dual_UB"] for r in sd_rows], "o", color="#d62728", ms=5.5, label="Arb dual UB (B=6..14)")
    ax1.semilogx([12.0], [mero_ub], "s", color="#2ca02c", ms=6.0, label=f"Arb mero UB ({mero_ub:.3f})")
    ax1.semilogx([r["B"] for r in fejer_rows], [r["C0_lb"] for r in fejer_rows], "^-", color="#9467bd", ms=5.5, label="Fejér est. (n=4,8,16)")
    ax1.set_title("1. Exact Constant C0 = 32/(pi*e)")
    ax1.set_xlabel("Multiplier B (log scale)")
    ax1.set_ylabel("Delta(B) / (B exp(-pi B/2))")
    ax1.set_xlim(4.0, 1.4e5)
    ax1.set_ylim(1.5, 4.25)
    ax1.legend(loc="lower right", fontsize=7.1)
    ax1.grid(True, which="both", alpha=0.25)

    # Panel 2: Sampled truncated Kato LP vs. asymptotic Legendre envelope
    colors = {0.5: "#2ca02c", 1.0: "#1f77b4", 2.0: "#ff7f0e", "inf": "#d62728"}
    for row in lp_rows:
        rho = row["rho"]
        Ls = np.log(1.0 / np.array(row["deltas"], dtype=float))
        lbl = "LP rho=inf (alpha=1)" if rho == "inf" else f"LP rho={rho:g} (alpha={row['alpha']:.2f})"
        ax2.plot(Ls, row["RG_over_delta"], "o-", color=colors[rho], ms=4.8, label=lbl)
    L_grid = np.linspace(4.2, 12.0, 80)
    ax2.plot(L_grid, asymp_legendre_envelope(L_grid), "--", color="#222222", lw=1.4, label="Asymptotic Legendre env.")
    ax2.axhline(4.0, color="#000000", ls=":", lw=1.2, label="Reversible ceiling (4)")
    ax2.set_title("2. Sampled Kato LP Scaling (Thm 5.1)")
    ax2.set_xlabel("L = ln(1/delta)")
    ax2.set_ylabel("Diagnostic R * Gamma_s / delta")
    ax2.legend(loc="upper left", fontsize=7.1)
    ax2.grid(alpha=0.25)

    # Panel 3: Delay-line realization exceeding 4*delta vs. asymptotic Legendre envelope
    Ls = np.array([r["L"] for r in dl], dtype=float)
    L_line = np.linspace(5.0, 31.0, 120)
    ax3.plot(L_line, asymp_legendre_envelope(L_line), "--", color="#1f77b4", lw=1.8, label="Asymptotic Legendre env.")
    ax3.plot(Ls, [r["R_cert_Gamma_s_over_delta"] for r in dl], "o-", color="#d62728", ms=6.0, label="Delay-line Arb Rouché (Thm 6.1)")
    ax3.axhline(4.0, color="#2ca02c", ls="-.", lw=1.6, label="Reversible ceiling (4)")
    ax3.set_title("3. Delay-Line Pencils Exceeding 4*delta")
    ax3.set_xlabel("L = ln(1/delta)")
    ax3.set_ylabel("R * Gamma_s / delta")
    ax3.legend(loc="upper left", fontsize=7.5)
    ax3.grid(alpha=0.25)

    fig.suptitle("Sharp Stiff-Fluid Sound Asymptotics & Sectorial Bounds for Causal Relaxation Systems", fontsize=11.3, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, dpi=180, metadata={"Software": None})
    plt.close(fig)


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    receipt_path = root / "certs" / "verification_receipt.json"
    require(receipt_path.exists(), f"Missing {receipt_path}; run scripts/verify.py first")
    receipt = json.loads(receipt_path.read_text())

    setup_style()
    fig_dir = root / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    make_fig1(receipt, fig_dir / "fig1_exact_constant_convergence.pdf")
    make_fig2(receipt, fig_dir / "fig2_kato_phase_diagram.pdf")
    make_fig3(receipt, fig_dir / "fig3_delay_line_breach.pdf")
    make_overview_png(receipt, root / "assets" / "overview.png")
    print("Generated 3 vector PDF figures + assets/overview.png successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
