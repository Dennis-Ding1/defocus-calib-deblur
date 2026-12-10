"""Decode raw DNGs into burst-averaged half-res green stacks (data/cache).

Usage:
    python scripts/01_build_cache.py --patterns 9-dots black white
    python scripts/01_build_cache.py --patterns train-50 --distances t4 t7
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blurcal import config as C
from blurcal.rawio import build_cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patterns", nargs="+", required=True)
    ap.add_argument("--distances", nargs="+", default=C.DISTANCES)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    for dist in args.distances:
        for pat in args.patterns:
            t0 = time.time()
            try:
                out = build_cache(dist, pat, overwrite=args.overwrite)
            except FileNotFoundError as e:
                print(f"SKIP {dist}/{pat}: {e}", flush=True)
                continue
            print(f"{dist}/{pat} -> {out.relative_to(C.ROOT)} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
