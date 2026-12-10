"""Shared matplotlib style for every figure in the project.

Colours follow one fixed assignment so a quantity keeps its colour across
figures: models are categorical (soft disk = blue, Gaussian = orange,
measured = dark ink), distances are an ordered blue ramp (near = light).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cycler import cycler

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Categorical slots, used in this fixed order.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
CATEGORICAL = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]

# Fixed roles.
MODEL_COLOR = {"softdisk": BLUE, "gaussian": ORANGE, "measured": INK, "none": MUTED, "reuse": AQUA}
MODEL_LABEL = {"softdisk": "Soft-edged disk", "gaussian": "Gaussian", "measured": "Measured PSF",
               "none": "No deblurring", "reuse": "Direct reuse"}

# Ordered ramp for the 7 distances (one hue, light to dark = near to far).
DISTANCE_RAMP = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def apply():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "lines.linewidth": 1.8, "lines.markersize": 5,
        "legend.frameon": False, "legend.fontsize": 8,
        "axes.prop_cycle": cycler(color=CATEGORICAL),
        "savefig.dpi": 200, "savefig.bbox": "tight", "figure.dpi": 100,
        "image.interpolation": "nearest",
    })


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
