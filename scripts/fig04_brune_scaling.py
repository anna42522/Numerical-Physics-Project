"""Fig. 4: Decoherence scaling of Schrödinger cat states.

Two-panel figure:
  (a) Parity collapse dynamics <Pi(t)> vs dimensionless time kappa*t across amplitudes alpha.
  (b) Log-log scaling of the dimensionless decoherence time kappa*tau_dec vs cat amplitude |alpha|,
      benchmarking Lindblad (gamma=0 and gamma>0) and MCWF against theory:
          kappa * tau_dec = 1 / (2 |alpha|^2).
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import numpy as np
from colorama import Fore
from scipy.optimize import curve_fit

from src.cat_states import cat_state
from src.config import load_config
from src.hamiltonian import create_H0, create_Heff
from src.lindblad import RK4_solver
from src.mcwf import mcwf_solver
from src.operators import create_operators
from src.plot_style import COLORS, set_plot_style

set_plot_style()


def extract_tau_dec(times, parities, alpha, kappa=1.0):
    """
    Extract the characteristic decoherence time tau_dec from the early-time exponential
    decay of parity: <Pi(t)> ~ exp(-t / tau_dec) for kappa * t << 1.
    """
    t_cutoff = 0.5 / (2.0 * kappa * alpha**2)
    mask = times <= t_cutoff
    if np.sum(mask) < 5:
        mask = np.arange(min(len(times), 10))

    t_fit = times[mask]
    p_fit = parities[mask]

    try:
        popt, _ = curve_fit(
            lambda t, tau: np.exp(-t / tau),
            t_fit,
            p_fit,
            p0=[1.0 / (2.0 * kappa * alpha**2)],
        )
        return float(popt[0])
    except Exception:
        dt = times[1] - times[0]
        rate = -(parities[1] - parities[0]) / dt
        return float(1.0 / rate) if rate > 0 else float(np.nan)


def scaling():
    cfg = load_config()
    kappa = cfg["environment"]["kappa"]
    gamma = cfg["environment"]["gamma"]
    parity = cfg["system"]["cat_parity"]
    omega = cfg["system"].get("omega", 0.0)
    N_traj = cfg["simulation"]["n_trajectories"]
    seeds = cfg["simulation"]["seed_list"]
    alphas = np.array(cfg["system"]["alphas_sweep"], dtype=float)
    alphas_mc = np.array(cfg["system"]["alphas_mcwf_sweep"], dtype=float)

    tau_loss_list = []
    tau_both_list = []
    decay_curves = []

    print(f"Sweeping {len(alphas)} cat amplitudes: {alphas}...")

    for alpha in alphas:
        Ncut = int(max(36, alpha**2 + 4 * alpha + 16))
        psi0 = cat_state(alpha, Ncut, parity=parity).full().ravel()
        rho0 = np.outer(psi0, psi0.conj())

        a, _, n_op, parity_op = create_operators(Ncut)
        loss_op = np.sqrt(kappa) * a
        deph_op = np.sqrt(gamma) * n_op
        H0 = create_H0(Ncut, omega=omega)


        ''' if we want to plot it for longer times to see the <Π> going up again, we just increase t_max and we increase the xlim'''
        # Scale time window to capture the full decoherence collapse
        #t_max = min(1.0, max(0.2, 4.0 / (2.0 * kappa * alpha**2)))
        t_max=0.5/kappa
        times = np.linspace(0.0, t_max, 501)

        # 1. Pure photon loss (gamma = 0)
        rho_hist_loss = RK4_solver(H0, [loss_op], rho0, times)
        parities_loss = np.array([np.trace(r @ parity_op).real for r in rho_hist_loss])
        tau_loss = extract_tau_dec(times, parities_loss, alpha, kappa)
        tau_loss_list.append(tau_loss)

        # 2. Photon loss + pure dephasing (gamma > 0)
        rho_hist_both = RK4_solver(H0, [loss_op, deph_op], rho0, times)
        parities_both = np.array([np.trace(r @ parity_op).real for r in rho_hist_both])
        tau_both = extract_tau_dec(times, parities_both, alpha, kappa)
        tau_both_list.append(tau_both)

        decay_curves.append((alpha, kappa * times, parities_loss))
        print(
            f"  alpha={alpha:.2f} -> kappa*tau_dec (loss) = {kappa * tau_loss:.4f}, "
            f"(loss+deph) = {kappa * tau_both:.4f}"
        )

    ktau_loss = kappa * np.array(tau_loss_list)
    ktau_both = kappa * np.array(tau_both_list)

    # --- Run MCWF stochastic solver across independent seeds for representative cat sizes ---
    ktau_mc_mean = []
    ktau_mc_std = []
    mcwf_curves = {}
    print(
        f"\nRunning MCWF ensemble solver for alpha in {alphas_mc} "
        f"(N_traj={N_traj} x {len(seeds)} seeds)..."
    )

    for i, alpha in enumerate(alphas_mc):
        Ncut = int(max(36, alpha**2 + 4 * alpha + 16))
        psi0 = cat_state(alpha, Ncut, parity=parity).full().ravel()
        a, _, n_op, parity_op = create_operators(Ncut)
        loss_op = np.sqrt(kappa) * a
        H0 = create_H0(Ncut, omega=omega)
        Heff = create_Heff(H0, [loss_op])

        t_max = min(1.0, max(0.2, 4.0 / (2.0 * kappa * alpha**2)))
        times_mc = np.linspace(0.0, t_max, 251)

        taus_for_alpha = []
        parities_accum = np.zeros_like(times_mc)
        for j, base_seed in enumerate(seeds):
            # Independent seed per amplitude so identical dimensionless dt*kappa*|alpha|^2
            # never clones the same random sequence across different alphas
            seed_ij = int(base_seed) + 100 * i + j
            _, parities_mc = mcwf_solver(
                Heff=Heff,
                jump_ops=[loss_op],
                psi0=psi0,
                times=times_mc,
                observables=[n_op, parity_op],
                N_traj=N_traj,
                seed=seed_ij,
                compute_rho=False,
            )
            taus_for_alpha.append(extract_tau_dec(times_mc, parities_mc, alpha, kappa))
            parities_accum += parities_mc

        ktaus_alpha = kappa * np.array(taus_for_alpha)
        ktau_mc_mean.append(float(np.mean(ktaus_alpha)))
        ktau_mc_std.append(float(np.std(ktaus_alpha, ddof=1)))
        mcwf_curves[alpha] = (kappa * times_mc, parities_accum / len(seeds))
        print(
            f"  MCWF alpha={alpha:.2f} -> kappa*tau_dec = {ktau_mc_mean[-1]:.4f} "
            f"+/- {ktau_mc_std[-1]:.4f}"
        )

    ktau_mc_mean = np.array(ktau_mc_mean)
    ktau_mc_std = np.array(ktau_mc_std)


    # --- Build clean 2-panel publication figure ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=180)
    fig.subplots_adjust(wspace=0.26, left=0.07, right=0.97, top=0.88, bottom=0.14)

    # Panel (a): Parity collapse dynamics
    colors = plt.cm.viridis(np.linspace(0.08, 0.92, len(alphas)))
    for (alpha, dim_times, parities), c in zip(decay_curves, colors):
        ax1.plot(dim_times, parities, label=rf"$\alpha = {alpha:.2f}$", color=c, lw=1.9)

    if 2.0 in mcwf_curves:
        t_mc, p_mc = mcwf_curves[2.0]
        ax1.plot(
            t_mc[::8],
            p_mc[::8],
            "^",
            color=COLORS["exact"],
            markersize=4.5,
            label=r"MCWF ($\alpha=2.0$)",
        )

    ax1.axhline(1.0 / np.e, color=COLORS["secondary"], ls="--", lw=1.1, alpha=0.75, label=r"$1/e$ threshold")
    ax1.set_xlabel(r"Dimensionless time $\kappa t$", fontsize=11)
    ax1.set_ylabel(r"Parity $\langle\hat{\Pi}(t)\rangle$", fontsize=11)
    ax1.set_title(r"(a) Parity Collapse Dynamics", fontsize=12, pad=10)
    ax1.set_ylim(-0.04, 1.05)
    
    ax1.set_xlim(0.0, 0.5)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.5, ncol=2)

    # Panel (b): Dimensionless decoherence time kappa * tau_dec vs |alpha|
    alpha_fine = np.linspace(alphas[0], alphas[-1], 200)
    ax2.loglog(
        alpha_fine,
        1.0 / (2.0 * alpha_fine**2),
        "k--",
        lw=2.0,
        label=r"Theory: $\kappa\tau_{\mathrm{dec}} = \frac{1}{2|\alpha|^2}$",
    )
    ax2.loglog(
        alphas,
        ktau_loss,
        "o",
        color=COLORS["trajectory"],
        markersize=7,
        label=r"Lindblad ($\gamma = 0$)",
    )
    ax2.loglog(
        alphas,
        ktau_both,
        "s",
        color=COLORS["exact"],
        markersize=7,
        fillstyle="none",
        markeredgewidth=1.5,
        label=rf"Lindblad ($\gamma = {gamma}\kappa$)",
    )
    ax2.loglog(
        alphas_mc,
        ktau_mc_mean,
        "D",
        color=COLORS["mcwf"],
        markersize=6.0,
        label=rf"MCWF ($N_{{\mathrm{{traj}}}}={N_traj}$, {len(seeds)} seeds)",
    )


    ax2.set_xlabel(r"Cat amplitude $|\alpha|$", fontsize=11)
    ax2.set_ylabel(r"Dimensionless decoherence time $\kappa\tau_{\mathrm{dec}}$", fontsize=11)
    ax2.set_title(r"(b) Decoherence Time Scaling", fontsize=12, pad=10)
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="lower left", fontsize=8.5)

    out_path = pathlib.Path(__file__).resolve().parents[1] / "results/figures/fig04_brune_scaling.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"{Fore.GREEN}Figure successfully generated and saved to {out_path}!")


if __name__ == "__main__":
    scaling()
