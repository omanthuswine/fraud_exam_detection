from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Iterable


def read_half_split(path: Path | str) -> dict[str, str]:
    result: dict[str, str] = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mssv = row["mssv"].strip()
            nua = row["nua"].strip()
            if mssv:
                result[mssv] = nua
    return result


def make_fold4_split(mssvs: Iterable[str]) -> dict[str, int]:
    unique_mssvs = list(dict.fromkeys(m.strip() for m in mssvs if m.strip()))
    ordered = sorted(
        unique_mssvs,
        key=lambda m: hashlib.md5(m.encode("utf-8")).hexdigest(),
    )
    return {m: idx % 4 for idx, m in enumerate(ordered)}


def write_fold4_csv(fold_map: dict[str, int], path: Path | str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["mssv", "nhom"])
        for mssv in sorted(fold_map):
            writer.writerow([mssv, fold_map[mssv]])


def read_fold4_split(path: Path | str) -> dict[str, int]:
    result: dict[str, int] = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mssv = row["mssv"].strip()
            if mssv:
                result[mssv] = int(row["nhom"].strip())
    return result
