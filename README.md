# Physically Grounded Defocus Calibration: Smartphone Deblurring and Depth Estimation

Course project for CSC2529 (Computational Imaging), University of Toronto.
The report is [`docs/report.pdf`](docs/report.pdf); this repository holds the code and the
saved results behind every figure, table and number in it.

Deblurring a defocused phone photo, or estimating depth from defocus, needs the point spread
function (PSF) at every object distance `z` and focus setting `L`. Using the public raw iPhone 12 Pro
captures of Lin et al. (*Learning Lens Blur Fields*, TPAMI 2025), the project measures this PSF from
photographs of a dot grid, models it with five physical parameters, and tests how few photographs
calibrate the model and whether it is good enough for deblurring and depth estimation. No neural
network is trained.

Main results (report Sec. 5):

- **Blur size follows the thin lens law.** The defocus disk radius is `r = A(L) |1/z - 1/z_f(L)|`
  with a focus map `1/z_f = a + bL`. One fit to all 105 settings leaves 0.16 px RMS over radii of
  0 to 17 px. The fitted blur scale `A = 1.98` px per dioptre (95% interval 1.87 to 2.14) matches
  the 1.97 predicted from the focal length and f-number in the image metadata.
- **The blur is a soft-edged disk**, not a Gaussian: median edge-profile error 0.16% against 0.60%.
- **Six photographs are enough.** Two distances by three lens positions calibrate all five parameters
  and predict the blur at held-out distances to 0.18 px, against 0.15 px with all 60 photographs.
- **Deblurring.** On real defocused captures with TV-regularised ADMM, the model calibrated from six
  photographs restores as well as the PSF measured at each setting (18.86 against 18.70 dB) and
  0.83 dB better than a Gaussian model calibrated the same way.
- **Depth from defocus.** From two captures the model estimates distance to 4.3% on average over all
  105 pairs of lens positions (Gaussian: 21%), and deblurring at the estimated distance gains as much
  as at the true distance.

All sizes are in pixels of the half-resolution green channel (2.8 um pitch); `px` always means these
pixels.

## Repository layout

```
blurcal/            library: raw decoding, dot measurement, PSF models, lens model, deconvolution
scripts/            pipeline steps (01-05), experiments (e1-e6), figures and report numbers
data/manifest.json  Google Drive ids of the raw captures (used by download_data.py)
data/processed/     intermediate results of the pipeline (58 MB, included)
data/raw/, data/cache/   raw captures and decoded cache (17 GB + 3 GB, not included, downloaded/built)
results/            experiment outputs (JSON, NPZ) used by the report
results/figures/    quick-look figure of each experiment
results/figures/report/  Figures 2-8 of the report (PDF as printed, PNG for this page)
docs/report.pdf     the final report
```

## Installation

Python 3.10 or newer (tested with 3.11). With conda:

```
git clone https://github.com/Dennis-Ding1/defocus-calib-deblur.git
cd defocus-calib-deblur
conda create -n defocus python=3.11
conda activate defocus
pip install -r requirements.txt
```

`requirements.txt` installs PyTorch from PyPI. A GPU is optional: deconvolution (E4, E6) and depth
from defocus (E5) run on the CPU as well, more slowly. For a CUDA build on Windows, install PyTorch
first with the command from [pytorch.org](https://pytorch.org/get-started/locally/), then the
requirements. On Windows, run the scripts from the activated environment: PyTorch finds its CUDA
libraries through the environment's `PATH`.

Tested on Windows 11 with an RTX 4060 laptop GPU: Python 3.11.16, numpy 2.4.6, scipy 1.17.1,
rawpy 0.27.1, scikit-image 0.26.0, opencv-python 5.0.0, matplotlib 3.11.1, torch 2.14.0.

## Data

The raw captures are the `iphone12pro0-wide-6d` set released with
[Lin et al.](https://github.com/estherlin/learning-lens-blur-fields): a 32-inch 4K monitor showing a
dot grid, black and white frames and random noise patterns, photographed by the iPhone 12 Pro wide
camera at 7 distances (folders `t4` to `t10`) and 15 lens positions, three frames each.
`scripts/download_data.py` fetches the five patterns used here (17 GB) from the authors' public
[Google Drive folder](https://drive.google.com/drive/folders/1zf2p2Bj_Jxhq4-smq1AsnEwlRfKJH0qC);
`data/manifest.json` lists the file ids.

The release does not record the distances. They are recovered from the monitor's pixel grid
(`blurcal/ruler.py`, report Sec. 4.2):

| Folder | t10 | t9 | t8 | t7 | t6 | t5 | t4 |
|---|---|---|---|---|---|---|---|
| Distance (cm) | 19.9 | 21.9 | 23.9 | 25.9 | 27.9 | 28.9 | 29.8 |
| Role | calibration | test | direct reuse (E4) | test | validation (E4) | test | calibration |

E3 holds out three random distances in every trial; E5 tests on the five distances between the
two calibration distances.

## Running

All commands run from the repository root.

### 1. Check every number in the report (about 1 minute, no download)

```
python scripts/report_numbers.py
```

This prints every number quoted in the report, section by section, next to the value written in
the report, recomputed from `results/` and `data/processed/`. One value differs after rounding:
see [Notes](#notes).

### 2. Re-run the experiments that need no download

`data/processed/` holds the per-dot measurements, the recovered distances and the zone-averaged
profiles, so the steps `fit`, `zones`, `e1`, `e2`, `e3`, `e3plot`, `e4syn`, `e4plot`, `ci`, `figures`
and `numbers` (see the table below) run right after cloning. They overwrite the files in
`data/processed/` and `results/` with the same values. For example, in about 25 minutes with a GPU:

```
python scripts/run_all.py --only e1 e2 e4syn e4plot ci figures numbers
```

E3 takes about 90 minutes with 12 processes (set `E3_WORKERS` to change the number), and `fit`
about 35 minutes. Without the cached captures, `figures` skips Figs. 2 and 8, which
read them.

### 3. Full reproduction from the raw captures

```
python scripts/run_all.py
```

downloads 17 GB, builds a 3 GB cache and runs every step below (`--from <step>` resumes at a step).
Approximate times on an 8-core laptop with an RTX 4060 GPU:

| Step | Script | Time | Output |
|---|---|---|---|
| download | `download_data.py` | network bound | `data/raw/` |
| cache | `01_build_cache.py`: average bursts, half-res green | ~10 min | `data/cache/` |
| dots | `02_extract_dots.py`: find dots, radial edge profiles | ~15 min | `data/processed/dots_*.npz` |
| fit | `03_fit_dots.py`: Gaussian and soft-disk fit per dot | ~35 min | `data/processed/fits_*.npz` |
| geometry | `04_calibrate_geometry.py`: distances, focus map | ~2 min | `data/processed/geometry.json` |
| zones | `05_zone_profiles.py`: zone-averaged profiles, measured PSFs | ~3 min | `data/processed/zones.npz` |
| e1 | `e1_blur_vs_distance.py` | ~1 min | `results/e1.json`, `model_full.json` |
| e2 | `e2_blur_shape.py` | ~2 min | `results/e2.json` |
| e3 | `e3_calibration_budget.py`, `e3_plot.py` | ~90 min | `results/e3.json`, `e3_trials.json` |
| e4syn, e4real | `e4_synthetic.py`, `e4_real.py`, `e4_plot.py` | ~15 min, 20-60 min | `results/e4_*.json` |
| ci | `stats_ci.py`: bootstrap intervals | seconds | `results/ci.json` |
| drift | `check_focus_drift.py` | ~2 min | `results/focus_drift.json` |
| e5, e5pairs | `e5_depth_from_defocus.py`, `e5_all_pairs.py` | ~5 min, ~25 min | `results/e5_dfd.json`, `e5_all_pairs.npz` |
| e6 | `e6_blind_distance.py` | ~5 min | `results/e6_blind_distance.json` |
| overview, figures | `fig_overview.py`, `paper_figures.py` | ~1 min | `results/figures/` |
| numbers | `report_numbers.py` | ~1 min | printed |

## Where each result in the report comes from

| Report | Computed by | Saved in | Drawn / printed by |
|---|---|---|---|
| Fig. 1 (method sketch) | drawn by hand (TikZ) | | |
| Sec. 4.1-4.2, Fig. 2: data, distances | `01`-`02`, `04_calibrate_geometry.py` | `data/processed/geometry.json` | `paper_figures.py overview` |
| Sec. 3.3: measured PSF, zone profiles | `03_fit_dots.py`, `05_zone_profiles.py` | `data/processed/zones.npz` | |
| Table 1: model parameters | `e1_blur_vs_distance.py` (105 captures), `e4_real.py` (6 captures) | `results/model_full.json`, `results/e4_real.json` | `report_numbers.py` |
| Sec. 5.1, Fig. 3: E1 | `e1_blur_vs_distance.py`, `stats_ci.py` (interval of A) | `results/e1.json`, `results/ci.json` | `paper_figures.py e1` |
| Sec. 5.2, Fig. 4: E2 | `e2_blur_shape.py` | `results/e2.json` | `paper_figures.py e2` |
| Sec. 5.3, Fig. 5, Table 2: E3 | `e3_calibration_budget.py` | `results/e3.json`, `results/e3_trials.json` | `paper_figures.py e3`, `report_numbers.py` |
| Sec. 5.4, Figs. 6-7, Table 3: E4 | `e4_synthetic.py`, `e4_real.py`, `stats_ci.py` | `results/e4_*.json`, `results/ci.json` | `paper_figures.py e4 e4_examples` |
| Sec. 5.5, Fig. 8a-c: E5 | `e5_depth_from_defocus.py` (calibration, breathing), `e5_all_pairs.py`, `check_focus_drift.py` | `results/e5_dfd.json`, `results/e5_all_pairs.npz`, `results/focus_drift.json` | `paper_figures.py e5`, `report_numbers.py` |
| Sec. 5.6, Fig. 8d: E6 | `e6_blind_distance.py` | `results/e6_blind_distance.json` | `paper_figures.py e5` |
| Constant-A comparison (Sec. 5.1), calibration run time (Sec. 2) | `report_numbers.py` | | `report_numbers.py` |

## Code overview

| Module | Purpose |
|---|---|
| `config.py` | Paths and dataset constants: lens positions, focal length, f-number, pixel pitch |
| `rawio.py` | DNG decoding, burst averaging, half-res green cache, black/white normalisation |
| `dots.py` | Dot detection, indexing across the focal stack, sub-pixel centres, radial edge profiles |
| `zones.py` | Field zones; averaging the normalised dot profiles of a zone |
| `psfmodel.py` | Gaussian and soft-edged disk PSFs; profile of a blurred dot by Hankel transform; kernels |
| `fit.py` | Least-squares fit of one profile (gain and offset in closed form) |
| `nonparam.py` | Non-parametric radial PSF by non-negative least squares (the "measured PSF") |
| `lensmodel.py` | Lens model `h(z, L)`: thin-lens blur scale `A(L)`, focus map, edge law; calibration fit |
| `ruler.py` | Object distance from the frequency of the monitor's pixel grid |
| `dataset.py` | Loaders for the processed data; captures as calibration observations |
| `psfs.py` | All PSFs of E4-E6: measured, model and relative kernels; the six-capture calibration |
| `deconv.py` | Wiener filtering and TV-regularised ADMM in PyTorch (GPU if available); PSNR |
| `align.py` | Registration of captures at different lens positions (focus breathing) |
| `plotstyle.py` | Shared figure style |

Each script starts with a docstring that states what it computes, how, and what it writes.

## Results

Figures 2-8 of the report, redrawn by `scripts/paper_figures.py` from the saved results.

**Fig. 2, data and measurement.** A dot-grid capture, one dot at five lens positions, its edge
profiles, the monitor's pixel grid resolved in focus, and the distances recovered from it.

![Fig. 2](results/figures/report/overview.png)

**Fig. 3, E1.** Disk radius against lens position (a) and, scaled by `A/A(L)`, against defocus (b);
residuals from the thin-lens line (c); distances implied by the blur alone against the pixel-grid
distances (d).

![Fig. 3](results/figures/report/e1.png)

**Fig. 4, E2.** Residuals of Gaussian and soft-edged disk fits to one dot edge (a); measured PSFs are
flat-topped (b); distance of each fit to the measured PSF (c); edge width of the lens (d).

![Fig. 4](results/figures/report/e2.png)

**Fig. 5, E3.** Disk radius error on held-out distances against the number of calibration captures
(a), by which captures are taken (b), and PSF error of the two models (c); means and interquartile
ranges over 60 trials.

![Fig. 5](results/figures/report/e3.png)

**Figs. 6-7, E4.** Deblurring with ADMM-TV at the three test distances, synthetic (a) and real (b),
and the PSNR lost relative to the measured PSF (c); example restorations.

![Fig. 6](results/figures/report/e4.png)
![Fig. 7](results/figures/report/e4_examples.png)

**Fig. 8, E5 and E6.** Depth-from-defocus cost of nine patches (a), estimated against true distance
over the 105 pairs of lens positions (b), error of each pair (c), and PSNR gain when deblurring at
the estimated distance (d).

![Fig. 8](results/figures/report/e5.png)

## Notes

- `report_numbers.py` finds one difference from the report. Sec. 5.1 says that with a constant blur
  scale the radius residual at `L = 0` is about +0.45 px; recomputed it is +0.37 px on average over
  the seven distances (+0.25 to +0.48 px). The comparison it supports (+0.15 px with `A(L)`) holds.
- `data/processed/geometry.json` comes from a later run of step 04 than `zones.npz`, which holds the
  distances used for all results; the two differ by at most 0.06 mm. Rebuilding `zones.npz` therefore
  changes results only beyond the precision of the report (for example `A` = 1.9775 instead of 1.9771).
- Results are deterministic: E3 seeds each trial from its configuration, and the bootstrap intervals
  use fixed seeds. Deconvolution runs in float32, so a run on the CPU instead of the GPU can change
  PSNR values in the last digit.
- `e5_depth_from_defocus.py` also reports a one-point offset correction for four lens pairs; the
  report uses only the uncorrected estimates over all 105 pairs (`e5_all_pairs.py`).
- The quick-look figures in `results/figures/` are drawn by the experiment scripts for a screen;
  the report's figures are in `results/figures/report/`.

## References

The data and the comparison point come from E. Y. H. Lin, Z. Wang, R. Lin, D. Miau, F. Kainz,
J. Chen, X. C. Zhang, D. B. Lindell, K. N. Kutulakos, "Learning Lens Blur Fields," IEEE TPAMI, 2025
([arXiv:2310.11535](https://arxiv.org/abs/2310.11535)). The full bibliography is in the report.
