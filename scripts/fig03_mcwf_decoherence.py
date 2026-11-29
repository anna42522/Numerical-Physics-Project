"""Fig. 3: Mcwf decoherence of an even Schrödinger cat state."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import qutip as qt

from src.cat_states import cat_state, check_truncation
from src.config import load_config, get_time_grid
from src.mcwf import mcwf_solver
from src.operators import create_operators
from src.plotting import plot_wigner
from src.hamiltonian import create_Heff
from src.operators import get_jump_ops
from src.plot_style import set_plot_style
from colorama import Fore

set_plot_style()

def mcwf_stats():
    cfg = load_config()
    N_CUT = cfg["system"]["N_cut"]
    alpha = cfg["system"]["alpha"]
    parity = cfg["system"]["cat_parity"]
    hbar = cfg["system"].get("hbar", 1.0)
    kappa = cfg["environment"]["kappa"]
    gamma = cfg["environment"]["gamma"]
    N_traj = cfg["simulation"]["n_trajectories"]
    seed = cfg["simulation"]["random_seed"]
    times = get_time_grid(cfg)
    dimensionless_times=kappa*times
    wigner_lim = cfg["visualization"]["wigner_lim"]
    wigner_pts = cfg["visualization"]["wigner_points"]
    snap_times = cfg["visualization"]["snap_times"]

    psi0 = cat_state(alpha, N_CUT, parity=parity)
    assert check_truncation(psi0), "Increase N_CUT for chosen alpha"

    a, _, n_op, parity_op = create_operators(N_CUT)
    H = np.zeros((N_CUT, N_CUT), dtype=complex)  # rotating frame: H_0 = 0
    observables = [n_op, parity_op]
    loss_op, deph_op = get_jump_ops(kappa, gamma, a, n_op)

    # Run 1: pure photon loss (gamma = 0)
    Heff_loss = create_Heff(H, [loss_op], hbar=hbar)
    rho_loss, purity_loss, n_loss, parity_loss = mcwf_solver(
        Heff=Heff_loss, jump_ops=[loss_op], psi0=psi0, times=times, observables=observables, N_traj=N_traj, seed=seed
    )

    # Run 2: photon loss + pure dephasing (gamma > 0)
    Heff_both = create_Heff(H, [loss_op, deph_op], hbar=hbar)
    rho_both, purity_both, n_both, parity_both = mcwf_solver(
        Heff=Heff_both, jump_ops=[loss_op, deph_op], psi0=psi0, times=times, observables=observables, N_traj=N_traj, seed=seed
    )

    # Run 3: only dephasing to inspect what it does
    Heff_deph = create_Heff(H, [deph_op], hbar=hbar)
    rho_deph, purity_deph, n_deph, parity_deph = mcwf_solver(
        Heff=Heff_deph, jump_ops=[deph_op], psi0=psi0, times=times, observables=observables, N_traj=N_traj, seed=seed
    ) 

    # Validate our mcwf solver against QuTiP mesolve (pure photon loss)
    res_qt = qt.mesolve(
        qt.qzero(N_CUT),
        psi0,
        times,
        [qt.Qobj(loss_op)],
        e_ops=[qt.Qobj(n_op), qt.Qobj(parity_op)],
    )
    max_n_err = np.max(np.abs(n_loss - res_qt.expect[0]))
    max_p_err = np.max(np.abs(parity_loss - res_qt.expect[1]))
    print(f"Max discrepancy vs QuTiP mesolve -> <n>: {max_n_err:.2e}, <Pi>: {max_p_err:.2e}")

    tau_dec = 1.0 / (2.0 * kappa * abs(alpha) ** 2) #decoherence
    tau_diss = 1.0 / kappa #dissipation

    # Build figure with independent subgrids for top curves and bottom Wigner snapshots
    fig = plt.figure(figsize=(16, 8.6))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.05], hspace=0.15)
    gs_top = outer[0].subgridspec(1, 3, wspace=0.28)
    gs_bot = outer[1].subgridspec(1, 4, wspace=0.38)

    ax_pur = fig.add_subplot(gs_top[0, 0])
    ax_num = fig.add_subplot(gs_top[0, 1])
    ax_par = fig.add_subplot(gs_top[0, 2])

    # (a) Purity
    ax_pur.plot(dimensionless_times, purity_loss, color="crimson", lw=2.2, label=r"Photon loss ($\gamma=0$)")
    ax_pur.plot(dimensionless_times, purity_both, color="darkorange", lw=1.8, ls="--", label=rf"Loss + dephasing ($\gamma={gamma}\kappa$)")
    ax_pur.plot(dimensionless_times, purity_deph, color="green", lw=1.8, ls=":", label=rf"Dephasing")

    ax_pur.axhline(0.5, color="gray", ls=":", lw=1.1, label="50/50 classical mix (0.5)")
    ax_pur.axvline(kappa*tau_dec, color="navy", ls="--", lw=1.1, alpha=0.75, label=rf"$\kappa\tau_{{\mathrm{{dec}}}} = {kappa*tau_dec:.3f}$")
    ax_pur.axvline(kappa*tau_diss, color="teal", ls="-.", lw=1.1, alpha=0.75, label=rf"$\kappa\tau_{{\mathrm{{diss}}}} = {kappa*tau_diss:.1f}$")
    ax_pur.set_title(r"Purity $\mathcal{P}(t) = \mathrm{Tr}(\rho^2)$")
    ax_pur.set_xlabel(r"Dimensionless time $\kappa t$")
    ax_pur.set_ylabel(r"Purity $\mathcal{P}(t)$")
    ax_pur.set_ylim(0.0, 1.06)
    ax_pur.grid(True, alpha=0.25)
    ax_pur.legend(fontsize=8, loc="upper right")

    # (b) Mean photon number
    ax_num.plot(dimensionless_times, n_loss, color="royalblue", lw=2.2, label="MCWF (pure loss)")
    ax_num.plot(dimensionless_times, n_both, color="darkorange", lw=1.8, ls="--", label="MCWF (loss + dephasing)")
    ax_num.plot(dimensionless_times, n_deph, color="green", lw=1.8, ls=":", label=rf"Dephasing")

    ax_num.plot(dimensionless_times, n_loss[0] * np.exp(-dimensionless_times), color="black", ls=":", lw=1.5, label=r"Analytical $\langle\hat{n}_0\rangle e^{-\kappa t}$")
    ax_num.axvline(kappa*tau_dec, color="navy", ls="--", lw=1.1, alpha=0.75, label=rf"$\kappa\tau_{{\mathrm{{dec}}}} = {kappa*tau_dec:.3f}$")
    ax_num.axvline(kappa*tau_diss, color="teal", ls="-.", lw=1.1, alpha=0.75,label=rf"$\kappa\tau_{{\mathrm{{diss}}}} = {kappa*tau_diss:.1f}$")
    ax_num.set_title(r"Energy Relaxation $\langle \hat{n}(t) \rangle$")
    ax_num.set_xlabel(r"Dimensionless time $\kappa t$")
    ax_num.set_ylabel(r"Mean photon number $\langle \hat{n} \rangle$")
    ax_num.grid(True, alpha=0.25)
    ax_num.legend(fontsize=8, loc="upper right")

    # (c) Parity
    ax_par.plot(dimensionless_times, parity_loss, color="purple", lw=2.2, label=r"Photon loss ($\gamma=0$)")
    ax_par.plot(dimensionless_times, parity_both, color="darkorange", lw=1.8, ls="--", label=rf"Loss + dephasing ($\gamma={gamma}\kappa$)")
    ax_par.plot(dimensionless_times, parity_deph, color="green", lw=1.8, ls=":", label=rf"Dephasing")

    ax_par.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax_par.axvline(kappa*tau_dec, color="navy", ls="--", lw=1.1, alpha=0.75, label=rf"$\kappa\tau_{{\mathrm{{dec}}}} = {kappa*tau_dec:.3f}$")
    ax_par.axvline(kappa*tau_diss, color="teal", ls="-.", lw=1.1, alpha=0.75, label=rf"$\kappa\tau_{{\mathrm{{diss}}}} = {kappa*tau_diss:.1f}$")
    ax_par.set_title(r"Quantum Coherence via Parity $\langle \hat{\Pi}(t) \rangle$")
    ax_par.set_xlabel(r"Dimensionless time $\kappa t$")
    ax_par.set_ylabel(r"Parity $\langle \hat{\Pi} \rangle$")
    ax_par.set_ylim(-0.2, 1.08)
    ax_par.grid(True, alpha=0.25)
    ax_par.legend(fontsize=8, loc="upper center")

    # Bottom row: Wigner snapshots at key physical times
    snap_labels = [
        r"$t = 0$ (Pure Cat)",
        rf"$\kappa t = {kappa*snap_times[1]:.2f} \approx\kappa \tau_{{\mathrm{{dec}}}}$",
        rf"$\kappa t = {kappa*snap_times[2]:.2f}$ (Classical Mix)",
        rf"$\kappa t = {kappa*snap_times[3]:.2f}$ (Damping $\to |0\rangle$)",
    ]
    wigner_axes = []
    for idx_panel, (t_target, label) in enumerate(zip(snap_times, snap_labels)):
        ax_w = fig.add_subplot(gs_bot[0, idx_panel])
        wigner_axes.append(ax_w)
        idx_t = int(np.argmin(np.abs(times - t_target)))
        im = plot_wigner(qt.Qobj(rho_both[idx_t]), ax=ax_w, lim=wigner_lim, n=wigner_pts, title=label,vmax=1/np.pi)
        ax_w.set_xlabel(r"$x$ quadrature")
        if idx_panel == 0:
            ax_w.set_ylabel(r"$p$ quadrature")
        else:
            ax_w.set_ylabel("")

    cbar = fig.colorbar(im, ax=wigner_axes, fraction=0.025, pad=0.02)
    cbar.ax.tick_params(labelsize=8)

    fig.suptitle(
        rf"MCWF Decoherence of Even Cat State ($\alpha = {alpha}$, $N_{{\mathrm{{cut}}}} = {N_CUT}$, $N_{{\mathrm{{traj}}}} = {N_traj}$ )",
        fontsize=14,
        y=0.96,
    )

    out = pathlib.Path(__file__).resolve().parents[1] / "results/figures/fig03_mcwf_decoherence.png"
 #  out = pathlib.Path(__file__).resolve().parents[1] / "results/figures/fig03_mcwf_oeach_noise_separate.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print(f"{Fore.GREEN}Saved figure for mcwf stats to: {out}")


if __name__ == "__main__":
    mcwf_stats()




