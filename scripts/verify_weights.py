"""Verify every published best.pt file against weights/SHA256SUMS.csv."""

import csv
from hashlib import sha256
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"


def checksum(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    with (WEIGHTS / "SHA256SUMS.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    failures = []
    for row in rows:
        path = WEIGHTS / row["relative_path"]
        if not path.is_file() or path.stat().st_size != int(row["bytes"]) or checksum(path) != row["sha256"]:
            failures.append(row["relative_path"])
    if failures:
        raise SystemExit(f"Failed verification ({len(failures)}): {failures[:10]}")
    print(f"Verified {len(rows)} checkpoints")


if __name__ == "__main__":
    main()
