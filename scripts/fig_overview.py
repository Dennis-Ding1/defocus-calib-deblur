"""Overview figure: the data, the edge measurement, and the distance ruler."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blurcal import config as C
from blurcal import dataset, plotstyle as ps, ruler
from blurcal.fit import RHO
from blurcal.rawio import load_normalized

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


def main():
    ps.apply()
    Z = dataset.load_zones()
    geo = dataset.load_geometry()
    dist, d = "t7", C.DISTANCES.index("t7")
    cen = np.load(C.PROC_DIR / f"dots_{dist}.npz")["centres"]
    L = C.LENS_POSITIONS

    fig = plt.figure(figsize=(12.2, 4.3), constrained_layout=True)
    gs = GridSpec(2, 12, figure=fig)

    # a: one dot-grid capture with the located dot centres
    ax = fig.add_subplot(gs[:, 0:4])
    k = 3
    ax.imshow(np.clip(load_normalized(dist, "9-dots", k), 0, 1), cmap="gray", vmin=0, vmax=1)
    c = cen[k].reshape(-1, 2)
    ax.plot(c[:, 0], c[:, 1], "+", color=ps.ORANGE, ms=5, mew=1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title(f"a  Dot-grid capture (L = {L[k]:.2f}); + marks the dots used")

    # b: the same dot at five lens positions
    i, j = 4, 6
    ks = [0, 4, 7, 9, 13]
    for n, kk in enumerate(ks):
        ax = fig.add_subplot(gs[0, 4 + n])
        cx, cy = cen[kk, i, j]
        img = load_normalized(dist, "9-dots", kk)
        h = 70
        ax.imshow(np.clip(img[int(cy) - h:int(cy) + h, int(cx) - h:int(cx) + h], 0, 1), cmap="gray", vmin=0, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(("b  " if n == 0 else "") + f"L = {L[kk]:.2f}", fontsize=9)

    # c: edge profiles of that dot's zone at the same lens positions
    ax = fig.add_subplot(gs[1, 4:9])
    ramp = ["#0d366b", "#256abf", "#5598e7", ps.INK, ps.ORANGE]
    for n, kk in enumerate(ks):
        ax.plot(RHO, Z["profile"][d, kk, 0, 0], color=ramp[n], lw=1.4, label=f"L = {L[kk]:.2f}")
    R = Z["R"][d, 9, 0, 0]
    ax.set_xlim(R - 26, R + 26)
    ax.set_xlabel("Distance from dot centre (px)")
    ax.set_ylabel("Normalised intensity")
    ax.set_title("c  Dot edge profiles (centre of frame)")
    ax.legend(fontsize=7, loc="upper right", ncol=1)

    # d: monitor pixel grid in an in-focus white frame
    ax = fig.add_subplot(gs[0, 9:12])
    near = "t10"
    kfoc = int(np.argmin(np.abs(L - geo["distances"][near]["L_star"])))
    crop = ruler.mosaic_crop(C.RAW_DIR / near / "white" / f"{3 * kfoc}.dng", n=1024)
    ax.imshow(crop[480:544, 480:544], cmap="gray", interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title("d  Monitor pixels in focus", fontsize=10)

    # e: recovered distances
    ax = fig.add_subplot(gs[1, 9:12])
    z = np.array([geo["distances"][n]["z_mm"] for n in C.DISTANCES])
    order = np.argsort(z)
    ax.plot(np.arange(7), z[order], "-o", color=ps.BLUE, ms=4)
    for n in range(6):
        ax.annotate(f"+{z[order][n + 1] - z[order][n]:.0f}", (n + 0.5, 0.5 * (z[order][n] + z[order][n + 1])),
                    xytext=(0, -11), textcoords="offset points", ha="center", fontsize=7, color=ps.INK2)
    ax.set_xticks(np.arange(7), [C.DISTANCES[i] for i in order], fontsize=7)
    ax.set_xlabel("Capture folder")
    ax.set_ylabel("Distance (mm)")
    ax.set_title("e  Distances from the pixel grid", fontsize=10)
    ps.save(fig, C.FIG_DIR / "overview.png")


if __name__ == "__main__":
    main()
