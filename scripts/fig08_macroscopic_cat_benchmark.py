"""Fig. 8: Macroscopic Schrödinger cat decoherence benchmark (alpha = 25, <n> = 625, N_cut = 800).

Demonstrates a real, physically large cat state where Lindblad RK4 (800x800 dense density matrix)
becomes slow and memory-heavy, while MCWF (compute_rho=False, 1D state vector of length 800)
reproduces the exact parity collapse in a fraction of the runtime and memory.
"""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from colorama import Fore

from src.cat_states import cat_state, check_truncation
from src.config import load_config
from src.hamiltonian import create_H0, create_Heff
from src.lindblad import RK4_solver
from src.mcwf import mcwf_solver
from src.operators import create_operators
from src.plot_style import COLORS, set_plot_style

set_plot_style()


def macroscopic_cat_benchmark():
    cfg = load_config()
    kappa = cfg["environment"]["kappa"]
    parity = cfg["system"]["cat_parity"]
    seed = cfg["simulation"]["random_seed"]

    # Macroscopic cat state: 625 photons requires N_cut >= |alpha|^2 + 4|alpha| + 15 = 740
    alpha = 25.0
    N_cut = 800
    N_traj = 150
    tau_dec = 1.0 / (2.0 * kappa * alpha**2)  # 8.0e-4 in units of 1/kappa
    n_steps = 61
    times = np.linspace(0.0, 3.0 * tau_dec, n_steps)  # dt = 4e-5 -> delta_p = 0.025 << 1
    t_over_tau = times / tau_dec

    psi0_q = cat_state(alpha, N_cut, parity=parity)
    assert check_truncation(psi0_q), f"Increase N_cut for alpha={alpha}"
    psi0 = psi0_q.full().ravel()
    rho0 = np.outer(psi0, psi0.conj())

    a, _, n_op, parity_op = create_operators(N_cut)
    parity_diag = np.diag(parity_op).real
    loss_op = np.sqrt(kappa) * a
    H0 = create_H0(N_cut, omega=0.0)
    Heff = create_Heff(H0, [loss_op])

    print(
        f"Running macroscopic cat benchmark: alpha={alpha} (<n>={alpha**2:.0f}), "
        f"N_cut={N_cut}, steps={n_steps}..."
    )

    # 1. MCWF (compute_rho=False: O(N_cut) state memory, linear observables directly from |psi>)
    t0 = time.perf_counter()
    _, parity_mcwf = mcwf_solver(
        Heff=Heff,
        jump_ops=[loss_op],
        psi0=psi0,
        times=times,
        observables=[n_op, parity_op],
        N_traj=N_traj,
        seed=seed,
        compute_rho=False,
    )
    t_mcwf = time.perf_counter() - t0
    print(f"  MCWF (N_traj={N_traj}, compute_rho=False): {t_mcwf:.2f} s")

    # 2. Lindblad RK4 (800 x 800 dense density matrix)
    t0 = time.perf_counter()
    rho_lind = RK4_solver(H0, [loss_op], rho0, times)
    t_lind = time.perf_counter() - t0
    parity_lind = np.einsum("tii->t", rho_lind * parity_diag[None, :, None]).real
    print(f"  Lindblad RK4 ({N_cut}x{N_cut} rho):          {t_lind:.2f} s")

    speedup = t_lind / t_mcwf
    mem_state_lind_mb = rho0.nbytes / (1024**2)          # single rho matrix in MB
    mem_state_mcwf_mb = psi0.nbytes / (1024**2)          # single psi vector in MB
    mem_hist_lind_mb = rho_lind.nbytes / (1024**2)       # full rho_history in MB
    mem_hist_mcwf_mb = (psi0.nbytes + 2 * parity_mcwf.nbytes) / (1024**2)

    print(
        f"  Speedup: {speedup:.1f}x faster | "
        f"State memory: {mem_state_lind_mb:.2f} MB vs {psi0.nbytes / 1024:.1f} KB "
        f"| Full history: {mem_hist_lind_mb:.1f} MB vs {mem_hist_mcwf_mb * 1024:.1f} KB"
    )

    # --- Build 3-panel publication figure ---
    fig, axes = plt.subplots(
        1, 3, figsize=(15.5, 4.6), dpi=180, gridspec_kw={"width_ratios": [1.55, 1.0, 1.0]}
    )
    fig.subplots_adjust(wspace=0.32, left=0.06, right=0.97, top=0.86, bottom=0.15)

    # Panel (a): Parity collapse of the 625-photon cat state
    ax1 = axes[0]
    ax1.plot(t_over_tau, np.exp(-t_over_tau), "k--", lw=1.8, label=r"Analytical $e^{-t/\tau_{\mathrm{dec}}}$")
    ax1.plot(t_over_tau, parity_lind, color=COLORS["exact"], lw=2.3, alpha=0.85,
             label=rf"Lindblad RK4 (${N_cut}\times{N_cut}$)")
    ax1.plot(t_over_tau, parity_mcwf, "o", color=COLORS["mcwf"], markersize=3.8, alpha=0.9,
             label=rf"MCWF ($N_{{\mathrm{{traj}}}}={N_traj}$, no $\rho$)")
    ax1.axvline(1.0, color=COLORS["secondary"], ls=":", lw=1.1, alpha=0.8)
    ax1.axhline(1.0 / np.e, color=COLORS["secondary"], ls=":", lw=1.1, alpha=0.8)

    ax1.set_title(rf"(a) Macroscopic Cat ($\alpha={alpha:.0f}$, $\langle\hat{{n}}\rangle={alpha**2:.0f}$, $N_{{\mathrm{{cut}}}}={N_cut}$)", pad=10)
    ax1.set_xlabel(r"Normalized time $t / \tau_{\mathrm{dec}}$", fontsize=11)
    ax1.set_ylabel(r"Parity $\langle\hat{\Pi}(t)\rangle$", fontsize=11)
    ax1.set_ylim(-0.08, 1.06)
    ax1.set_xlim(0.0, 3.0)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.5)

    # Panel (b): Wall-clock runtime comparison
    ax2 = axes[1]
    labels = ["Lindblad\n(RK4)", f"MCWF\n($N_{{traj}}={N_traj}$)"]
    runtimes = [t_lind, t_mcwf]
    bars_t = ax2.bar(labels, runtimes, color=[COLORS["exact"], COLORS["mcwf"]], width=0.52, edgecolor="#333333", lw=0.8)
    for bar, val in zip(bars_t, runtimes):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.04 * max(runtimes),
            f"{val:.2f} s",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax2.annotate(
        f"{speedup:.1f}x faster",
        xy=(1.0, t_mcwf + 0.15 * max(runtimes)),
        xytext=(0.72, 0.72 * max(runtimes)),
        ha="center",
        fontsize=10,
        color=COLORS["mcwf"],
        arrowprops=dict(arrowstyle="->", color=COLORS["mcwf"], lw=1.3),
    )
    ax2.set_title("(b) Execution Time", pad=10)
    ax2.set_ylabel("Wall-clock runtime [s]", fontsize=11)
    ax2.set_ylim(0, max(runtimes) * 1.22)
    ax2.grid(True, axis="y", alpha=0.25)

    # Panel (c): Memory footprint comparison (log scale)
    ax3 = axes[2]
    x = np.arange(2)
    width = 0.34
    bars_single = ax3.bar(
        x - width / 2,
        [mem_state_lind_mb, mem_state_mcwf_mb],
        width,
        color=[COLORS["exact"], COLORS["mcwf"]],
        alpha=0.55,
        edgecolor="#333333",
        lw=0.8,
        label="Single state",
    )
    bars_hist = ax3.bar(
        x + width / 2,
        [mem_hist_lind_mb, mem_hist_mcwf_mb],
        width,
        color=[COLORS["exact"], COLORS["mcwf"]],
        edgecolor="#333333",
        lw=0.8,
        label=f"Full history ({n_steps} steps)",
    )
    ax3.set_yscale("log")
    ax3.set_xticks(x)
    ax3.set_xticklabels(["Lindblad\n($\\rho$ matrix)", "MCWF\n($|\\psi\\rangle$ vector)"])
    ax3.set_title("(c) Memory Footprint (Log Scale)", pad=10)
    ax3.set_ylabel("Memory [MB]", fontsize=11)
    ax3.set_ylim(5e-3, mem_hist_lind_mb * 4.5)
    ax3.grid(True, axis="y", which="both", alpha=0.25)

    # Annotate bar values cleanly
    val_labels = [
        (bars_single[0], f"{mem_state_lind_mb:.1f} MB"),
        (bars_hist[0], f"{mem_hist_lind_mb:.0f} MB"),
        (bars_single[1], f"{psi0.nbytes / 1024:.1f} KB"),
        (bars_hist[1], f"{mem_hist_mcwf_mb * 1024:.1f} KB"),
    ]
    for bar, txt in val_labels:
        ax3.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() * 1.25,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.2,
        )
    legend_handles = [
        Patch(facecolor="#888888", alpha=0.5, edgecolor="#333333", lw=0.8, label="Single state"),
        Patch(facecolor="#555555", edgecolor="#333333", lw=0.8, label=f"Full history ({n_steps} steps)"),
    ]
    ax3.legend(handles=legend_handles, loc="upper right", fontsize=8)

    out = pathlib.Path(__file__).resolve().parents[1] / "results/figures/fig08_macroscopic_cat_benchmark.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"{Fore.GREEN}Saved macroscopic benchmark figure to: {out}")


if __name__ == "__main__":
    macroscopic_cat_benchmark()
