"""E3: how few calibration captures are enough?

A lens model is calibrated from k dot-grid captures and used to predict the
PSF at settings it has not seen. In every trial three of the seven distances
are held out completely; calibration captures come from the other four, so
the errors measure transfer to new depths as well as new focus settings.

Every parameter, including the focus map (a, b), is fitted to the k captures.
Nothing fitted on the held-out distances is used, neither in the fit nor in
choosing which captures to take.

Capture-selection strategies use only what each capture shows by itself, its
measured disk radius r (in pixels):
  random    any k captures
  near      captures close to focus (r < 4 px)
  far       captures far from focus (r > 8 px)
  spread    one capture from each of k equal-count bins of r
  twodist   the nearest and the farthest available distance, each at the same
            k/2 lens positions spread over the lens travel (a designed set)

Outputs results/e3.json (figure: e3_plot.py) and results/e3_trials.json, every
soft-disk trial as [k, strategy, trial, radius error (px), A]
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")        # one BLAS thread per worker process

import json
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blurcal import config as C
from blurcal import dataset
from blurcal.lensmodel import LensModel, fit_model, predict_profile

N_TRIALS = 60
K_LIST = [3, 4, 5, 6, 8, 12, 16]
K_TWODIST = [4, 6, 8, 12]
NEAR_PX, FAR_PX = 4.0, 8.0
NOMINAL_A = C.NOMINAL_A0      # thin lens focused at infinity, nominal optics: px per dioptre
METRICS = ["profile_rms_percent", "radius_err_mean_px", "radius_err_max_px", "psf_rel_l2"]

_G = {}


def _init():
    from blurcal.nonparam import RadialPSF
    Z = dataset.load_zones()
    _G["caps"] = dataset.captures(Z, "centre")
    _G["full"] = LensModel(**json.loads((C.RESULTS_DIR / "model_full.json").read_text()))
    _G["r_meas"] = np.load(C.PROC_DIR / "e1_radius.npz")["r_meas"]
    _G["np_h"] = Z["np_h"][:, :, 0, 0]
    _G["est"] = RadialPSF()


def select(pool, k, strategy, rng):
    """Indices into pool for one calibration set (None if the strategy cannot supply k captures)."""
    r = np.array([_G["r_meas"][c.tag] for c in pool])
    if strategy == "random":
        return rng.choice(len(pool), k, replace=False)
    if strategy in ("near", "far"):
        cand = np.nonzero(r < NEAR_PX if strategy == "near" else r > FAR_PX)[0]
        return rng.choice(cand, k, replace=False) if len(cand) >= k else None
    if strategy == "twodist":
        zs = sorted({c.z_mm for c in pool})
        lens = set(np.rint(np.linspace(0, C.N_LENS - 1, k // 2)).astype(int).tolist())
        return np.array([i for i, c in enumerate(pool) if c.z_mm in (zs[0], zs[-1]) and c.tag[1] in lens])
    bins = np.array_split(np.argsort(r), k)            # spread over measured radius
    return np.array([rng.choice(b) for b in bins])


def evaluate(model, test):
    from blurcal.nonparam import psf_distance
    est = _G["est"]
    rms, r_err, psf = [], [], []
    for c in test:
        rms.append(predict_profile(model, c)[1])
        params = model.psf_params(c.z_mm, c.L, 0.0, c.pm)
        if model.kind == "softdisk":
            r_err.append(abs(params[0] - _G["r_meas"][c.tag]))
        psf.append(psf_distance(est.model_values(model.kind, params), _G["np_h"][c.tag], est.nodes))
    return (100 * float(np.median(rms)), float(np.mean(r_err)) if r_err else np.nan,
            float(np.max(r_err)) if r_err else np.nan, float(np.median(psf)))


def split(trial):
    """Held-out distances of one trial; identical for every model and strategy."""
    test_d = set(np.random.default_rng(1000 + trial).choice(7, 3, replace=False).tolist())
    caps = _G["caps"]
    return [c for c in caps if c.tag[0] not in test_d], [c for c in caps if c.tag[0] in test_d]


def calibrate(kind, cal):
    """Fit every parameter, focus map included, to the calibration captures.

    The focus map only provides the starting points of the fit: (a, b) are
    initialised from the captures' own distances over a grid of slopes."""
    full = _G["full"]
    A0 = NOMINAL_A if kind == "softdisk" else 0.57 * NOMINAL_A
    base = LensModel(kind=kind, A=A0, a=11.0, b=-14.0, s0=0.5, c=0.0, kt=full.kt)
    free = ("A", "a", "b", "s0") if (kind == "gaussian" or len(cal) < 4) else ("A", "a", "b", "s0", "c")
    zmid = np.mean([1000.0 / c.z_mm for c in cal])
    starts = [{"b": b, "a": zmid - b * Ls} for b in (-10.0, -14.0, -20.0) for Ls in (0.4, 0.5, 0.6)]
    return fit_model(cal, kind, free, base, starts=starts)[0]


def run_trial(task):
    kind, k, strategy, trial = task
    rng = np.random.default_rng(zlib.crc32(f"{kind}|{k}|{strategy}|{trial}".encode()))      # reproducible
    pool, test = split(trial)
    if strategy == "all":          # reference: all 60 captures of the four calibration distances
        model = calibrate(kind, pool)
        return task, evaluate(model, test), (model.A, model.a, model.b, model.s0, model.c)
    idx = select(pool, k, strategy, rng)
    if idx is None:
        return task, None, None
    model = calibrate(kind, [pool[i] for i in idx])
    return task, evaluate(model, test), (model.A, model.a, model.b, model.s0, model.c)


def summarise(results):
    table, out = {}, {}
    for task, res, params in results:
        if res is not None:
            table.setdefault(task[:3], []).append(res + params)
    for key, rows in table.items():
        arr = np.array(rows)
        entry = {"n_trials": len(rows)}
        for i, name in enumerate(METRICS):
            v = arr[:, i]
            if np.all(np.isnan(v)):
                continue
            entry[name] = {"median": float(np.nanmedian(v)), "mean": float(np.nanmean(v)), "q25": float(np.nanpercentile(v, 25)),
                           "q75": float(np.nanpercentile(v, 75)), "q90": float(np.nanpercentile(v, 90))}
        entry["A_median"] = float(np.median(arr[:, 4]))
        entry["A_rel_spread"] = float(np.std(arr[:, 4]) / np.median(arr[:, 4]))
        out["|".join(str(x) for x in key)] = entry
    return out


def main():
    t0 = time.time()
    tasks = []
    for k in K_LIST:
        for strat in ("random", "spread", "near", "far"):
            tasks += [("softdisk", k, strat, t) for t in range(N_TRIALS)]
        tasks += [("gaussian", k, "random", t) for t in range(N_TRIALS)]
    for kind in ("softdisk", "gaussian"):
        for k in K_TWODIST:
            tasks += [(kind, k, "twodist", t) for t in range(N_TRIALS)]
    for kind in ("softdisk", "gaussian"):
        tasks += [(kind, 60, "all", t) for t in range(N_TRIALS)]
    tasks.sort(key=lambda t: -t[1])        # the slow fits first, so the workers finish together
    print(f"{len(tasks)} trials", flush=True)
    results = []
    # worker processes: E3_WORKERS if set, else up to 12; results do not depend on it,
    # because every trial seeds its own random generator
    workers = int(os.environ.get("E3_WORKERS", min(12, os.cpu_count() or 1)))
    with Pool(workers, initializer=_init) as pool:
        for n, res in enumerate(pool.imap_unordered(run_trial, tasks, chunksize=2), 1):
            results.append(res)
            if n % 100 == 0:
                print(f"{n}/{len(tasks)} trials  {(time.time() - t0) / 60:.1f} min", flush=True)
    trials = [[t[1], t[2], t[3], res[METRICS.index("radius_err_mean_px")], float(par[0])]
              for t, res, par in results if res is not None and t[0] == "softdisk"]
    (C.RESULTS_DIR / "e3_trials.json").write_text(json.dumps(sorted(trials, key=lambda x: (x[1], x[0], x[2]))))
    ref = {kind: [res for t, res, _ in results if t[0] == kind and t[2] == "all"] for kind in ("softdisk", "gaussian")}
    results = [x for x in results if x[0][2] != "all"]
    summary = {"n_trials": N_TRIALS, "nominal_A": NOMINAL_A, "near_px": NEAR_PX, "far_px": FAR_PX,
               "configs": summarise(results),
               "full_budget": {kind: {name: float(np.nanmedian(np.array(v)[:, i])) for i, name in enumerate(METRICS)}
                               for kind, v in ref.items()}}
    (C.RESULTS_DIR / "e3.json").write_text(json.dumps(summary, indent=1))
    print(f"done in {(time.time() - t0) / 60:.1f} min")

    def med(kind, k, strat, metric="radius_err_mean_px", q="median"):
        e = summary["configs"].get(f"{kind}|{k}|{strat}")
        return e[metric][q] if e and metric in e else np.nan

    print("\nsoft disk, radius error on held-out distances (px), median over trials")
    print(" k    random  spread    near     far | twodist (q90)")
    for k in K_LIST:
        print(f"{k:3d}   {med('softdisk', k, 'random'):6.3f}  {med('softdisk', k, 'spread'):6.3f}  {med('softdisk', k, 'near'):6.3f}"
              f"  {med('softdisk', k, 'far'):6.3f} | {med('softdisk', k, 'twodist'):6.3f} ({med('softdisk', k, 'twodist', q='q90'):.3f})")
    print("\nPSF relative L2, random selection: k, soft disk, Gaussian")
    for k in K_LIST:
        print(f"{k:3d}   {med('softdisk', k, 'random', 'psf_rel_l2'):.3f}  {med('gaussian', k, 'random', 'psf_rel_l2'):.3f}")
    print("full budget:", summary["full_budget"])


if __name__ == "__main__":
    main()
