from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd


REQUIRED = [
    "README.md",
    "pyproject.toml",
    "configs/demo.yaml",
    "src/msf_net/model.py",
    "src/msf_net/train.py",
    "data/demo/demo_multisource_daily.csv",
]


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    missing = [path for path in REQUIRED if not (root / path).exists()]
    if missing:
        raise SystemExit(f"Missing required files: {missing}")

    data_file = root / "data/demo/demo_multisource_daily.csv"
    frame = pd.read_csv(data_file)
    if len(frame) != 13140 or frame["sku_id"].nunique() != 12:
        raise SystemExit("Demo data shape is not the expected 13,140 rows × 12 SKUs.")

    checksum_file = root / "data/demo/checksums.sha256"
    expected = {}
    for line in checksum_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, relative = line.split("  ", 1)
            expected[relative] = digest
    for relative, digest in expected.items():
        actual = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        if actual != digest:
            raise SystemExit(f"Checksum mismatch: {relative}")
    print("package validation passed")


if __name__ == "__main__":
    main()
