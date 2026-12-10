"""Enumerate the public Google Drive folder of raw captures and write a manifest.

Usage: python scripts/list_drive.py [FOLDER_ID] [OUT_JSON]

The manifest maps every remote file to its Drive id and relative path so that
download_data.py can fetch only the subsets a given experiment needs.
"""
import json
import sys
from pathlib import Path

import gdown

FOLDER_ID = sys.argv[1] if len(sys.argv) > 1 else "1MesRNsCIz0RJYBOAwrsDKP4NA94UdPmj"  # iphone12pro0-wide-6d
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "data/manifest.json")


def main():
    files = gdown.download_folder(id=FOLDER_ID, skip_download=True, quiet=True, use_cookies=False)
    if files is None:
        sys.exit("failed to list folder")
    rows = []
    for f in files:
        # gdown returns objects with .id, .path (relative), .local_path
        rel = f.path.replace("\\", "/")
        if rel.endswith(".DS_Store"):
            continue
        rows.append({"id": f.id, "path": rel})
    rows.sort(key=lambda r: r["path"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=0))
    dirs = {}
    for r in rows:
        d = r["path"].rsplit("/", 1)[0]
        dirs[d] = dirs.get(d, 0) + 1
    for d in sorted(dirs):
        print(f"{d}: {dirs[d]} files")
    print(f"total {len(rows)} files -> {OUT}")


if __name__ == "__main__":
    main()
