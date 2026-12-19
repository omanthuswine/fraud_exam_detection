from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import urllib.request
import zipfile

import cv2
import numpy as np

from thiho.config import Config
from thiho.data.render import read_gray_image
from thiho.preprocess.binarize import binarize_and_count_strokes

_CVL_NAME_RE = re.compile(r"^(\d{3,4})-(\d+)")
_CVL_EXTS = {".tif", ".tiff", ".png", ".jpg"}


def download_cvl_zip(url: str, zip_path: Path, retries: int = 3) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.is_file() and zip_path.stat().st_size > 100_000_000:
        return

    last_err: Exception | None = None
    tmp_path = zip_path.with_suffix(".zip.part")
    for attempt in range(1, retries + 1):
        try:
            print(f"[CVL] Tải bộ CVL (lần {attempt}/{retries}) từ {url} ...")
            urllib.request.urlretrieve(url, str(tmp_path))
            tmp_path.replace(zip_path)
            return
        except Exception as exc:
            last_err = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
    raise RuntimeError(f"Không thể tải bộ CVL sau {retries} lần thử: {last_err}")


def prepare_cvl_pages(
    cfg: Config,
    cvl_root: Path | str = ".cache/cvl",
) -> list[tuple[str, np.ndarray]]:
    root = Path(cvl_root)
    cache_npz = root / "cvl_preprocessed_200dpi.npz"
    if cache_npz.is_file():
        with np.load(cache_npz, allow_pickle=False) as data:
            labels = data["labels"]
            n_pages = int(data["n_pages"])
            return [(str(labels[i]), data[f"p_{i}"]) for i in range(n_pages)]

    extract_dir = root / "extracted"
    if not extract_dir.is_dir() or not any(extract_dir.rglob("*.tif")):
        zip_path = root / "cvl-database-cropped-1-1.zip"
        download_cvl_zip(cfg.training.cvl_url, zip_path, retries=cfg.training.cvl_retries)
        extract_dir.mkdir(parents=True, exist_ok=True)
        print("[CVL] Đang giải nén cvl-database-cropped-1-1.zip ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

    all_files = sorted(
        (p for p in extract_dir.rglob("*") if p.is_file() and p.suffix.lower() in _CVL_EXTS),
        key=lambda p: p.as_posix(),
    )

    scale = cfg.training.cvl_scale

    def _proc_one(fpath: Path) -> tuple[str, np.ndarray] | None:
        m = _CVL_NAME_RE.match(fpath.name)
        if not m:
            return None
        writer_id = m.group(1)
        label = f"cvl_{writer_id}"

        gray = read_gray_image(fpath)
        if gray is None:
            return None

        h, w = gray.shape[:2]
        resized = cv2.resize(
            gray,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA,
        )
        bw, _ = binarize_and_count_strokes(resized, cfg.binarize, is_cvl=True)
        ink_ratio = float(np.count_nonzero(bw)) / float(bw.size)
        if ink_ratio > cfg.training.cvl_min_ink:
            return (label, bw)
        return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_proc_one, all_files))
    pages_out = [r for r in results if r is not None]

    writers = {lbl for lbl, _ in pages_out}
    print(f"[CVL] Tiền xử lý xong: {len(pages_out)} trang, {len(writers)} người viết.")

    # Lưu cache nhị phân để dùng lại cho các lần train tiếp theo
    save_dict: dict[str, object] = {
        "n_pages": np.array(len(pages_out), dtype=np.int32),
        "labels": np.array([lbl for lbl, _ in pages_out]),
    }
    for i, (_, bw) in enumerate(pages_out):
        save_dict[f"p_{i}"] = bw
    root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_npz, **save_dict)

    return pages_out
