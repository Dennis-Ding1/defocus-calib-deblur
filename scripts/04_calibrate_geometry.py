"""Recover the capture geometry that the release does not document.

1. Best-focus lens position L* of every distance folder, from the V-shaped
   curve of central blur radius against lens position.
2. Object distance z of every folder, from the monitor pixel grid resolved in
   the in-focus white frames (blurcal.ruler).
3. The focus mapping 1/z_f = a + b L, by a line through the 7 (L*, 1/z) points.

Output: data/processed/geometry.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blurcal import config as C
from blurcal import ruler
from blurcal.zones import zone_masks

R_MIN = 3.0   # px; below this the disk radius and the soft edge are not separable


def central_series(dist):
    """Per lens position, over the centre-zone dots: median soft-disk radius and
    soft edge, and the local dot pitch (mean spacing of adjacent centre-zone
    dots), which measures the paraxial magnification."""
    f = np.load(C.PROC_DIR / f"fits_{dist}.npz")
    r = np.full(C.N_LENS, np.nan)
    s = np.full(C.N_LENS, np.nan)
    pitch = np.full(C.N_LENS, np.nan)
    for k in range(C.N_LENS):
        cen = f["centres"][k]
        m = zone_masks(cen)["centre"]
        r[k] = np.nanmedian(f["params"][k, :, :, 1, 0][m])
        s[k] = np.nanmedian(f["params"][k, :, :, 1, 1][m])
        d = []
        for i, j in np.argwhere(m):
            for di, dj in ((0, 1), (1, 0)):
                if i + di < C.GRID_ROWS and j + dj < C.GRID_COLS and m[i + di, j + dj]:
                    d.append(np.linalg.norm(cen[i, j] - cen[i + di, j + dj]))
        pitch[k] = np.mean(d)
    return r, s, pitch


def fit_v(L, r):
    """Fit r = slope_near * (L* - L) for L < L*, slope_far * (L - L*) for L > L*.

    Uses only points with r > R_MIN. Returns L*, slope_near, slope_far, rms.
    """
    use = r > R_MIN
    k_min = int(np.nanargmin(r))
    near = use & (np.arange(len(L)) < k_min)
    far = use & (np.arange(len(L)) > k_min)
    best = None
    for Ls in np.linspace(L[max(k_min - 1, 0)], L[min(k_min + 1, len(L) - 1)], 2001):
        res, slopes = [], []
        for side, sgn in ((near, -1.0), (far, 1.0)):
            x = sgn * (L[side] - Ls)
            sl = (x * r[side]).sum() / (x * x).sum()
            slopes.append(sl)
            res.append(r[side] - sl * x)
        cost = np.sqrt(np.mean(np.concatenate(res) ** 2))
        if best is None or cost < best[3]:
            best = (Ls, slopes[0], slopes[1], cost)
    return best


def grid_frequency(dist, k_star, pitch):
    """Monitor-grid frequency F (cycles / sensor px) tracked around focus, unfolded."""
    ks, obs = [], []
    for k in range(max(0, k_star - 3), min(C.N_LENS, k_star + 4)):
        vals = []
        for rep in range(C.N_REPEAT):
            crop = ruler.mosaic_crop(C.RAW_DIR / dist / "white" / f"{C.N_REPEAT * k + rep}.dng")
            for axis in (0, 1):
                a, cross, snr = ruler.grid_peak(crop, axis)
                # A genuine grid peak sits on the axis up to the small monitor
                # rotation; peaks with a large cross component are CFA copies.
                if snr > 40 and abs(cross) < 0.004 and a < 0.4995:
                    vals.append(a)
        if len(vals) >= 3:
            ks.append(k)
            obs.append(np.median(vals))
    ks, obs = np.array(ks), np.array(obs)
    # magnification relative to the first tracked position, from the central dot pitch
    F0, rms, rms_alt = ruler.unfold(obs, pitch[ks] / pitch[ks[0]])
    return ks, obs, F0, rms, rms_alt


def main():
    np.set_printoptions(precision=4, suppress=True, linewidth=200)
    L = C.LENS_POSITIONS
    out = {"distances": {}, "constants": {"focal_mm": ruler.FOCAL_MM, "sensor_pitch_mm": ruler.SENSOR_PITCH_MM,
                                          "monitor_pitch_mm": ruler.MONITOR_PITCH_MM}}
    for dist in C.DISTANCES:
        r, s, pitch = central_series(dist)
        Ls, sl_near, sl_far, rms = fit_v(L, r)
        k_star = int(np.argmin(np.abs(L - Ls)))
        ks, obs, F0, f_rms, f_rms_alt = grid_frequency(dist, k_star, pitch)
        # F at exactly L*: scale by the magnification ratio between the first tracked position and L*
        F_star = F0 * pitch[ks[0]] / np.interp(Ls, L, pitch)
        z = ruler.distance_mm(F_star)
        out["distances"][dist] = {
            "L_star": float(Ls), "slope_near_px_per_L": float(sl_near), "slope_far_px_per_L": float(sl_far),
            "v_fit_rms_px": float(rms), "grid_freq_at_focus": float(F_star), "z_mm": float(z),
            "tracked_lens_idx": ks.tolist(), "tracked_peak": obs.tolist(),
            "unfold_rms": float(f_rms), "unfold_rms_alternative": float(f_rms_alt),
            "central_r_px": r.tolist(), "central_s_px": s.tolist(), "central_pitch_px": pitch.tolist(),
        }
        print(f"{dist}: L*={Ls:.4f}  slopes near/far={sl_near:.2f}/{sl_far:.2f} px per unit L  (rms {rms:.3f} px)"
              f"  F*={F_star:.5f}  z={z:.1f} mm   [fold misfit {f_rms:.1e} vs {f_rms_alt:.1e}, {len(ks)} positions]")

    names = C.DISTANCES
    z = np.array([out["distances"][d]["z_mm"] for d in names])
    Ls = np.array([out["distances"][d]["L_star"] for d in names])
    dpt = 1000.0 / z
    b, a = np.polyfit(Ls, dpt, 1)
    resid = dpt - (a + b * Ls)
    out["focus_map"] = {"a_dpt": float(a), "b_dpt_per_L": float(b), "residual_dpt": resid.tolist(),
                        "rms_residual_dpt": float(np.sqrt(np.mean(resid ** 2)))}
    order = np.argsort(z)
    print("\nobject distance from lens (mm), nearest first:", np.round(z[order], 1), [names[i] for i in order])
    print("steps (mm):", np.round(np.diff(z[order]), 2), " total", round(float(z.max() - z.min()), 2))
    print(f"focus map: 1/z_f = {a:.3f} + ({b:.3f}) L  dioptres;  residuals {np.round(resid, 4)} D "
          f"(rms {out['focus_map']['rms_residual_dpt']:.4f} D)")
    (C.PROC_DIR / "geometry.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
