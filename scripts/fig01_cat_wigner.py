"""Fig. 1: initial cat state and evolution under photon loss (mesolve)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import qutip as qt
import matplotlib.pyplot as plt
from src.cat_states import cat_state, loss_op, dephasing_op,check_truncation, coherent_state
from src.config import load_config
from src.plotting import plot_wigner
from src.plot_style import set_plot_style

_CFG = load_config()
N_CUT = _CFG["system"]["N_cut"]
DEFAULT_ALPHA = _CFG["system"]["alpha"]
DEFAULT_PARITY = _CFG["system"]["cat_parity"]
DEFAULT_LIM = _CFG["visualization"]["wigner_lim"]
DEFAULT_PTS = _CFG["visualization"]["wigner_points"]

# alpha, kappa = 3.0, 1.0
# psi0 = cat_state(alpha, "even")
# assert check_truncation(psi0), "Increase N_CUT"

# H = qt.qzero(N_CUT)                      # rotating frame, H0 = 0
# times = np.array([0.0, 0.02, 0.05, 0.2])  # in units of 1/kappa
# res = qt.mesolve(H, psi0, times, [loss_op(kappa)])

# fig, axes = plt.subplots(1, len(times), figsize=(14, 3.6))
# for ax, t, st in zip(axes, times, res.states):
#     plot_wigner(st, ax=ax, title=f"κt = {t:.2f}")
# fig.tight_layout()
# out = pathlib.Path(__file__).resolve().parents[1] / "results/figures/fig01_cat_wigner.png"
# fig.savefig(out, dpi=150)
# print("Saved:", out)

set_plot_style()
alpha = DEFAULT_ALPHA
kappa = _CFG["environment"]["kappa"]
gamma = _CFG["environment"]["gamma"]
psi0 = cat_state(alpha, N_CUT, parity=DEFAULT_PARITY)
deph_op = dephasing_op(gamma, N_CUT)

H = qt.qzero(N_CUT)
times = np.array([0.0, 0.2, 1.0, 3.0, 6.0])
res = qt.mesolve(H, psi0, times, [loss_op(kappa, N_CUT)])
res_deph = qt.mesolve(H, psi0, times, [deph_op])

fig = plt.figure(figsize=(22, 8.5), constrained_layout=True)
subfigs = fig.subfigures(2, 1, hspace=0.05)

labels = ["Photon loss", "Pure dephasing"]
all_res = [res, res_deph]

for r, (sf, lab, rr) in enumerate(zip(subfigs, labels, all_res)):
    axs = sf.subplots(1, len(times), sharex=True, sharey=True)
    sf.suptitle(lab, fontsize=16, fontweight="bold")

    for ax, t, state in zip(axs, times, rr.states):
        plot_wigner(
            state, ax=ax, lim=DEFAULT_LIM, n=DEFAULT_PTS,
            title=rf"$\kappa t = {kappa * t:.2f}$", vmax=1 / np.pi,
        )
        if r == 1:
            ax.set_xlabel(r"$x$ quadrature", fontsize=13)
    axs[0].set_ylabel(r"$p$ quadrature", fontsize=13)

fig.suptitle(
    rf"Wigner evolution of an {DEFAULT_PARITY} cat state "
    rf"($\alpha={alpha:.2f}$, $\kappa={kappa:g}$, $\gamma={gamma:g}$)",
    fontsize=20,
)

out = pathlib.Path(__file__).resolve().parents[1] / "results/figures/fig01_cat_wigner.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=200, bbox_inches="tight")

def plot_coherent_wigner(alpha=DEFAULT_ALPHA, lim=np.sqrt(2) * abs(alpha) + 3, n_pts=300):
    coh = coherent_state(alpha, N_CUT)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = plot_wigner(coh, ax=ax, lim=lim, n=n_pts, title=rf"Wigner Function of Coherent State $|\alpha={alpha}\rangle$")
    ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
    ax.axvline(0, color="gray", linestyle="--", alpha=0.5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"$W(x, p)$", rotation=270, labelpad=12)
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parents[1] / "results/figures/coherent_state.png"
    fig.savefig(out, dpi=200)
    print("Saved detailed coherent Wigner function to:", out)



def plot_coherent_vs_cat_detailed(alpha=DEFAULT_ALPHA, N=N_CUT, lim=5.0, n_pts=300, parity=DEFAULT_PARITY):
    """
    Plots a high-resolution, side-by-side comparison of:
    1. A single coherent state |alpha>
    2. A Schrödinger cat state 
    3. A 1D cut along the axis p=0 showing the negative interference dip.
    """
    xvec = np.linspace(-lim, lim, n_pts)
    pvec = np.linspace(-lim, lim, n_pts)
    
    # 1. Generate states
    coh = qt.coherent(N, alpha).unit()
    cat = cat_state(alpha, N, parity=parity)
    
    # 2. Compute high-resolution Wigner functions
    W_coh = qt.wigner(coh, xvec, pvec)
    W_cat = qt.wigner(cat, xvec, pvec)
    
    # Symmetric color limits so white is EXACTLY zero
    vmax = max(np.abs(W_coh).max(), np.abs(W_cat).max())
    
    # 3. Create a 3-panel figure
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    
    # --- PANEL 1: Coherent State ---
    im1 = axes[0].contourf(xvec, pvec, W_coh, 120, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    axes[0].set_title(r"Coherent State $|\alpha\rangle$ ($\alpha=" + f"{alpha}" + r"$)", fontsize=12)
    axes[0].set_xlabel(r"$\mathrm{Re}(\alpha)$ (Position $x$)")
    axes[0].set_ylabel(r"$\mathrm{Im}(\alpha)$ (Momentum $p$)")
    axes[0].set_aspect("equal")
    axes[0].axhline(0, color="gray", linestyle="--", alpha=0.4)
    axes[0].axvline(0, color="gray", linestyle="--", alpha=0.4)
    plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
    
    # --- PANEL 2: Cat State ---
    im2 = axes[1].contourf(xvec, pvec, W_cat, 120, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    axes[1].set_title(rf"Cat State with {parity} parity", fontsize=12)
    axes[1].set_xlabel(r"$\mathrm{Re}(\alpha)$ (Position $x$)")
    axes[1].set_ylabel(r"$\mathrm{Im}(\alpha)$ (Momentum $p$)")
    axes[1].set_aspect("equal")
    axes[1].axhline(0, color="gray", linestyle="--", alpha=0.4)
    axes[1].axvline(0, color="gray", linestyle="--", alpha=0.4)
    plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    
    # --- PANEL 3: 1D Cross-Section at p = 0 ---
    # Slice through the horizontal midline (p = 0)
    p_zero_idx = np.argmin(np.abs(pvec))
    slice_coh = W_coh[p_zero_idx, :]
    slice_cat = W_cat[p_zero_idx, :]
    
    axes[2].plot(xvec, slice_coh, label=r"Coherent $|\alpha\rangle$", color="royalblue", lw=2)
    axes[2].plot(xvec,slice_cat,label=rf"Cat State ({parity} parity)",color="crimson",lw=2)
    axes[2].axhline(0, color="black", linestyle="--", alpha=0.7)
    axes[2].set_title(rf"1D Slice of {parity} Cat State along $p = 0$", fontsize=12)
    axes[2].set_xlabel(r"$\mathrm{Re}(\alpha)$")
    axes[2].set_ylabel(r"$W(x, p=0)$")
    axes[2].legend(frameon=True)
    axes[2].grid(True, alpha=0.3)
    
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parents[1] / "results/figures/detailed_coherent_vs_cat.png"
    fig.savefig(out, dpi=200)


def plot_wigner_3d_wave(alpha=DEFAULT_ALPHA, parity=DEFAULT_PARITY, N=N_CUT, lim=5.0, n_pts=DEFAULT_PTS, elev=28, azim=-75, ax=None, show_cbar=True):
    """
    Plots the Wigner function as a 3D landscape/wave, with a transparent
    horizontal reference plane at W = 0.
    
    If ax is None, a new figure is created and saved automatically.
    If ax is provided, it draws directly onto that subplot!
    """
    xvec = np.linspace(-lim, lim, n_pts)
    pvec = np.linspace(-lim, lim, n_pts)
    X, P = np.meshgrid(xvec, pvec)
    
    cat = cat_state(alpha, Ncut=N, parity=parity)
    W = qt.wigner(cat, xvec, pvec)
    vmax = np.abs(W).max()
    
    standalone = (ax is None)
    if standalone:
        fig = plt.figure(figsize=(11, 7.5))
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig = ax.figure
    
    # 1. Plot the Wigner function as a 3D undulating wave surface
    surf = ax.plot_surface(
        X, P, W,
        cmap="RdBu_r",
        vmin=-vmax, vmax=vmax,
        linewidth=0.1,
        edgecolor="none",
        antialiased=True,
        rstride=2, cstride=2,
        alpha=1
    )

    z_floor = -0.35

    ax.contourf(
        X, P, W,
        zdir="z",
        offset=z_floor,
        levels=20,
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
    )

    ax.set_zlim(z_floor, 0.35)
    
    # 2. Reference plane at W = 0 (semi-transparent gray plane)
    # zero_plane = np.zeros_like(X)
    # ax.plot_surface(
    #     X, P, zero_plane,
    #     color="#52606D",
    #     alpha=0.25,
    #     linewidth=0,
    #     shade=False
    # )
    
    # Customize viewing angle and labels
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel(r"x", labelpad=8, fontsize=13)
    ax.set_ylabel(r"p", labelpad=8, fontsize=13)
    ax.set_zlabel(r"$W(x, p)$", labelpad=8, fontsize=13)
    
    if standalone:
        # ax.set_title(rf"3D Wigner Wave of {parity.capitalize()} Cat State ($\alpha$ = {alpha})"
        #              "\n"
        #              r"[Left: $-\alpha$ Peak, Right: $+\alpha$ Peak, Center: Quantum Ripples below $W=0$ plane]",
        #              fontsize=12, pad=15)
        ax.set_title(rf"Wigner function of an {parity} cat state ($\alpha={alpha}$)", fontsize=20, y=1.05)
        if show_cbar:
            cbar = fig.colorbar(surf, ax=ax, shrink=0.55, aspect=14, pad=0.08)
            cbar.set_label(r"$W(x, p)$", rotation=270, labelpad=15)
        fig.tight_layout()
        out = pathlib.Path(__file__).resolve().parents[1] / "results/figures/wigner_3d_wave.png"
        fig.savefig(out, dpi=200)
        print(f"Saved 3D Wigner wave plot to: {out}")
        return fig, ax
    
    return surf


def plot_wigner_3d_alphas(azim=-75, parity=DEFAULT_PARITY):
    """
    Plots a 2x2 grid of 3D Wigner functions for different alpha values,
    showing how the mountains separate and the ripples multiply as alpha increases.
    """
    alphas = [1.0, 2.0, 3.0, 4.0]
    fig = plt.figure(figsize=(12, 9))
    
    for i, alpha in enumerate(alphas):
        ax = fig.add_subplot(2, 2, i + 1, projection="3d")
        plot_wigner_3d_wave(
            alpha=alpha,
            parity=parity,
            N=N_CUT,
            lim=5.5,
            n_pts=160,
            elev=28,
            azim=-60,
            ax=ax,
            show_cbar=False
        )
        ax.set_title(rf"$\alpha$ = {alpha:.1f} (d = {2*alpha:.1f})", fontsize=18, pad=2)
    
    fig.suptitle(rf"Wigner function of an {parity} Cat State for different values of $\alpha$", fontsize=23, y=0.97)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = pathlib.Path(__file__).resolve().parents[1] / "results/figures/wigner_3d_alphas.png"
    fig.savefig(out, dpi=200)
    print(f"Saved series of 3D Wigner plots for different alphas to: {out}")

def plot_coherent_wigner_3d(alpha=DEFAULT_ALPHA, lim=None, n_pts=200):
    if lim is None:
        lim = np.sqrt(2) * abs(alpha) + 3

    xvec = np.linspace(-lim, lim, n_pts)
    pvec = np.linspace(-lim, lim, n_pts)
    X, P = np.meshgrid(xvec, pvec)

    coh = coherent_state(alpha, N_CUT)
    W = qt.wigner(coh, xvec, pvec)
    vmax = np.abs(W).max()

    fig = plt.figure(figsize=(11, 7.5))
    ax = fig.add_subplot(111, projection="3d")

    surf = ax.plot_surface(
        X, P, W,
        cmap="RdBu_r",
        vmin=-vmax, vmax=vmax,
        linewidth=0.1,
        edgecolor="none",
        antialiased=True,
        rstride=2, cstride=2,
        alpha=1,
    )

    z_floor = -0.35
    ax.contourf(
        X, P, W,
        zdir="z",
        offset=z_floor,
        levels=20,
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
    )

    ax.set_zlim(z_floor, 0.35)
    ax.view_init(elev=28, azim=-60)
    ax.set_xlabel(r"$x$", labelpad=8, fontsize=20)
    ax.set_ylabel(r"$p$", labelpad=8, fontsize=20)
    ax.set_zlabel(r"$W(x,p)$", labelpad=8, fontsize=20)
    ax.set_title(
        rf"Coherent state Wigner function ($\alpha={alpha}$)",
        fontsize=23,
        y=1.05,
    )

    cbar = fig.colorbar(surf, ax=ax, shrink=0.55, aspect=14, pad=0.08)
    cbar.set_label(r"$W(x,p)$", rotation=270, labelpad=15)
    fig.tight_layout()

    out = pathlib.Path(__file__).resolve().parents[1] / "results/figures/coherent_state_3d.png"
    fig.savefig(out, dpi=200)
    print("Saved 3D coherent-state Wigner plot to:", out)


if __name__=="__main__":
   # plot_wigner_3d_alphas()
    plot_wigner_3d_wave(alpha=1.25, parity=DEFAULT_PARITY, N=N_CUT, lim=5.0, n_pts=200, elev=28, azim=-60)
  #  plot_coherent_wigner()
   # plot_coherent_wigner_3d()
