"""Run the whole pipeline in order, from the raw download to every number in the report.

    python scripts/run_all.py                    everything (about 17 GB download, several hours)
    python scripts/run_all.py --from e1          start at a later step
    python scripts/run_all.py --only e1 e2 ci    run only the named steps

Steps that only read data/processed and results/ (marked "no raw" below) run
without the download, because those folders are part of the repository.
Download and cache steps skip files that already exist, so the script can be
re-run after an interruption.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = ["9-dots", "black", "white", "train-20", "train-50"]

# (name, script and arguments)   approximate time on an 8-core laptop with an RTX 4060 GPU
STEPS = [
    ("list", ["list_drive.py"]),                                      # only if data/manifest.json is missing
    ("download", ["download_data.py", "--patterns", *PATTERNS]),      # 17 GB, network bound
    ("cache", ["01_build_cache.py", "--patterns", *PATTERNS]),        # ~20 min, writes 3 GB
    ("dots", ["02_extract_dots.py"]),                                 # ~15 min
    ("fit", ["03_fit_dots.py"]),                                      # ~35 min, no raw
    ("geometry", ["04_calibrate_geometry.py"]),                       # ~1 min, reads raw white frames
    ("zones", ["05_zone_profiles.py"]),                               # ~3 min, no raw
    ("e1", ["e1_blur_vs_distance.py"]),                               # ~1 min, no raw
    ("e2", ["e2_blur_shape.py"]),                                     # ~2 min, no raw
    ("e3", ["e3_calibration_budget.py"]),                             # ~90 min (12 processes), no raw
    ("e3plot", ["e3_plot.py"]),                                       # seconds, no raw
    ("e4syn", ["e4_synthetic.py"]),                                   # ~15 min on GPU, no raw
    ("e4real", ["e4_real.py"]),                                       # 20-60 min on GPU
    ("e4plot", ["e4_plot.py"]),                                       # seconds, no raw
    ("ci", ["stats_ci.py"]),                                          # seconds, no raw
    ("drift", ["check_focus_drift.py"]),                              # ~2 min
    ("e5", ["e5_depth_from_defocus.py"]),                             # ~5 min on GPU
    ("e5pairs", ["e5_all_pairs.py"]),                                 # ~30 min on GPU
    ("e6", ["e6_blind_distance.py"]),                                 # ~5 min on GPU
    ("overview", ["fig_overview.py"]),                                # seconds
    ("figures", ["paper_figures.py"]),                                # ~1 min; overview and e5 need the cache
    ("numbers", ["report_numbers.py"]),                               # ~1 min, no raw
]


def main():
    names = [n for n, _ in STEPS]
    args = sys.argv[1:]
    selected = names
    if "--from" in args:
        selected = names[names.index(args[args.index("--from") + 1]):]
    if "--only" in args:
        selected = args[args.index("--only") + 1:]
        unknown = [n for n in selected if n not in names]
        if unknown:
            sys.exit(f"unknown step(s) {unknown}; choose from {names}")
    for name, cmd in STEPS:
        if name not in selected:
            continue
        if name == "list" and (ROOT / "data" / "manifest.json").exists():
            continue
        print(f"\n=== {name}: {' '.join(cmd)} ===", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / cmd[0]), *cmd[1:]], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
