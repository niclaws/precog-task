"""Shared CLI plumbing for the task scripts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# rule strings use logic symbols; Windows consoles default to cp1252
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")


def parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument(
        "--data-dir",
        default=str(ROOT / "data"),
        help="folder with train.txt / test.txt",
    )
    ap.add_argument("--out", default=str(ROOT / "outputs"), help="output root folder")
    ap.add_argument("--seed", type=int, default=42)
    return ap


def out_dir(root: str, task: str) -> Path:
    p = Path(root) / task
    p.mkdir(parents=True, exist_ok=True)
    return p


def dump_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")
