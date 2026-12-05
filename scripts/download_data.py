#!/usr/bin/env python
"""Download the DPR dev sets and verify sha256 checksums.

Checksums are pinned in ``data/checksums.json``. The first time a file is downloaded without a
pinned checksum, its hash is recorded (trust-on-first-use) and the file is verified against it on
every later run -- commit ``data/checksums.json`` so the whole team shares the same pins.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CHECKSUMS = ROOT / "data" / "checksums.json"
BASE = "https://dl.fbaipublicfiles.com/dpr/data/retriever"
FILES = {  # task -> remote gz name
    "nq": "biencoder-nq-dev.json.gz",
    "trivia": "biencoder-trivia-dev.json.gz",
    "squad1": "biencoder-squad1-dev.json.gz",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=[*FILES, "all"], default="nq")
    args = ap.parse_args()
    pins = json.loads(CHECKSUMS.read_text()) if CHECKSUMS.exists() else {}
    RAW.mkdir(parents=True, exist_ok=True)
    for task in FILES if args.task == "all" else [args.task]:
        gz = RAW / FILES[task]
        out = RAW / FILES[task].removesuffix(".gz")
        if not out.exists():
            print(f"downloading {FILES[task]} ...")
            urllib.request.urlretrieve(f"{BASE}/{FILES[task]}", gz)
            with gzip.open(gz, "rb") as fi, open(out, "wb") as fo:
                shutil.copyfileobj(fi, fo)
            gz.unlink()
        digest = sha256(out)
        if out.name in pins and pins[out.name] != digest:
            print(
                f"CHECKSUM MISMATCH for {out.name}: {digest} != {pins[out.name]}", file=sys.stderr
            )
            return 1
        if out.name not in pins:
            pins[out.name] = digest
            print(f"pinned {out.name} = {digest}")
        else:
            print(f"ok {out.name}")
    CHECKSUMS.parent.mkdir(parents=True, exist_ok=True)
    CHECKSUMS.write_text(json.dumps(pins, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
