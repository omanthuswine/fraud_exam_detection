from __future__ import annotations

from pathlib import Path

import numpy as np

from thiho.config import Config
from thiho.data.class_folder import scan_class
from thiho.preprocess.exam import load_exams


def collect_class_training_pages(
    class_dir: Path | str,
    learned_mssvs: set[str],
    cfg: Config,
    exam_cache_dir: Path | str | None = ".cache/exams",
) -> list[tuple[str, np.ndarray]]:
    refs = [r for r in scan_class(class_dir) if r.mssv in learned_mssvs]
    exams = load_exams(refs, cfg, exam_cache_dir=exam_cache_dir)
    pages_out: list[tuple[str, np.ndarray]] = []
    for exam in exams:
        label = f"lop_{exam.ref.mssv}"
        for bw in exam.pages:
            pages_out.append((label, bw))
    return pages_out
