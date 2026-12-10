"""Download a subset of the raw captures listed in data/manifest.json.

Usage:
    python scripts/download_data.py --patterns 9-dots black white
    python scripts/download_data.py --patterns train-50 --distances t4 t7

Files that already exist with non-zero size are skipped, so the script can be
re-run to resume. Run scripts/list_drive.py first to create the manifest.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]


URL = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"


def _valid(path):
    """A real payload is a TIFF/DNG or JSON; a quota/error page is HTML."""
    with open(path, "rb") as f:
        head = f.read(16)
    if path.name.endswith(".dng.part"):
        return head[:4] in (b"II*\x00", b"MM\x00*")
    return not head.lstrip().lower().startswith((b"<!doctype", b"<html"))


def fetch(row, out_root, retries=4):
    """Download one file through the direct-content endpoint.

    gdown's own flow goes through an HTML landing page that Google throttles
    after a few hundred anonymous requests; the usercontent endpoint is not
    affected, so it is used directly.
    """
    out = out_root / row["path"]
    if out.exists() and out.stat().st_size > 0:
        return "skip", row["path"]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    err = "unknown"
    for attempt in range(retries):
        try:
            with requests.get(URL.format(id=row["id"]), stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            if tmp.stat().st_size > 0 and _valid(tmp):
                tmp.replace(out)
                return "ok", row["path"]
            err = "not a valid payload (quota page?)"
        except Exception as e:  # network hiccups
            err = repr(e)[:200]
        time.sleep(3 * (attempt + 1))
    if tmp.exists():
        tmp.unlink()
    return "fail", f"{row['path']}: {err}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "data" / "manifest.json"))
    ap.add_argument("--out", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--patterns", nargs="+", required=True)
    ap.add_argument("--distances", nargs="+", default=None)
    ap.add_argument("--frames", nargs="+", type=int, default=None,
                    help="only these frame indices (N.dng); project.json is always fetched")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    rows = json.loads(Path(args.manifest).read_text())
    sel = []
    for r in rows:
        dist, pat, name = r["path"].split("/")
        if pat not in args.patterns:
            continue
        if args.distances and dist not in args.distances:
            continue
        if args.frames is not None and name.endswith(".dng") and int(name[:-4]) not in args.frames:
            continue
        sel.append(r)
    print(f"{len(sel)} files selected", flush=True)

    out_root = Path(args.out)
    counts = {"ok": 0, "skip": 0, "fail": 0}
    fails = []
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(fetch, r, out_root) for r in sel]
        for i, fut in enumerate(as_completed(futs), 1):
            status, msg = fut.result()
            counts[status] += 1
            if status == "fail":
                fails.append(msg)
                print("FAIL", msg, flush=True)
            if i % 50 == 0 or i == len(futs):
                print(f"[{i}/{len(futs)}] {counts}", flush=True)
    if fails:
        sys.exit(f"{len(fails)} downloads failed")


if __name__ == "__main__":
    main()
