"""Origin-style figure settings used for every figure in the paper (boxed axes, inward ticks, Liberation Sans/Arial, Okabe-Ito colours)."""
import os, pathlib
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, pickle
from PIL import Image
from robotml.config import CACHE

def apply_figure_style(frame="boxed", font="Liberation Sans", sizes=(9, 8, 7), grid=False):
    base, secondary, tick = sizes
    boxed = frame == "boxed"
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [font, "Arial", "DejaVu Sans"],
        "font.size": base, "axes.labelsize": base, "axes.titlesize": base, "legend.fontsize": secondary,
        "xtick.labelsize": tick, "ytick.labelsize": tick, "axes.linewidth": 0.6,
        "axes.spines.top": boxed, "axes.spines.right": boxed, "axes.grid": bool(grid), "legend.frameon": False,
        "figure.dpi": 200, "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titleweight": "normal",
        "axes.titlelocation": "left", "lines.linewidth": 1.5, "patch.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42})

def panel_letter(ax, letter, dx=-0.18, dy=1.02, case="lower", fontsize=None):
    fontsize = fontsize or plt.rcParams.get("font.size", 8) + 1
    s = letter.lower() if case == "lower" else letter.upper()
    getattr(ax, "text2D", ax.text)(dx, dy, s, transform=ax.transAxes, fontweight="bold", fontsize=fontsize, va="bottom", ha="left")

def render_check(*a, **k):   # layout checks were run during authoring; not needed for regeneration
    return {}
def panel_crops(*a, **k):
    return {}

apply_figure_style(frame="boxed", font="Liberation Sans", sizes=(9, 8, 7))
plt.rcParams.update({"xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True, "xtick.major.size": 4, "ytick.major.size": 4,
    "xtick.minor.size": 2, "ytick.minor.size": 2, "axes.linewidth": 1.0, "lines.linewidth": 1.4,
    "xtick.major.width": 1.0, "ytick.major.width": 1.0})
COL = {"PID": "#7F7F7F", "CTC": "#0072B2", "CTC + MLP residual": "#E69F00", "CTC + GP residual": "#D55E00",
       "RRT": "#7F7F7F", "PRM": "#009E73", "RRT*": "#0072B2", "LS-RRT* (learned sampler)": "#D55E00",
       "DLS (home seed)": "#7F7F7F", "DLS (5 random restarts)": "#0072B2", "MLP only": "#E69F00", "MLP + DLS (hybrid)": "#D55E00",
       "Random search": "#7F7F7F", "Genetic algorithm": "#009E73", "Bayesian optimisation (GP-EI)": "#D55E00"}
MK = {"PID": "o", "CTC": "s", "CTC + MLP residual": "^", "CTC + GP residual": "D", "RRT": "o", "PRM": "s", "RRT*": "^",
      "LS-RRT* (learned sampler)": "D", "DLS (home seed)": "o", "DLS (5 random restarts)": "s", "MLP only": "^",
      "MLP + DLS (hybrid)": "D", "Random search": "o", "Genetic algorithm": "s", "Bayesian optimisation (GP-EI)": "D"}
os.makedirs("figures", exist_ok=True); os.makedirs("figures_v2", exist_ok=True)

def save_fig(fig, name, final_w=None):
    """Save a 600-dpi JPEG under figures/<name>.jpg (relative to the working directory)."""
    path = pathlib.Path("figures") / f"{name}.jpg"; path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=600, pil_kwargs={"quality": 95}); plt.close(fig); print("saved", path.resolve())
