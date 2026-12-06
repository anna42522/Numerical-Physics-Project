import matplotlib.pyplot as plt

COLORS = {
    "exact": "#D55E00",       # reddish orange
    "mcwf": "#0072B2",         # blue
    "trajectory": "#009E73",   # bluish green
    "reference": "#CC79A7",    # magenta
    "secondary": "#4D4D4D",    # dark gray
}


def set_plot_style():
    plt.rcParams.update({
        # Typography; MathText does not require a LaTeX installation
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "cm",

        # Shared axes appearance
        "axes.edgecolor": "#555555",
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,

        # Grid disabled by default
        "axes.grid": False,

        # Shared line and legend styles
        "lines.linewidth": 1.8,
        "legend.frameon": False,

        #Size of title
        "axes.titlesize": 16,
        "figure.titlesize": 14,
    })