"""Tầng 1: Quét thư mục lớp, render PDF 200 DPI, căn 4 góc đen, nhận diện loại phiếu & xoá dòng kẻ."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import functools
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image

from thiho.config import BinarizeConfig, Config, PageConfig, SheetConfig

ALLOWED_EXTS = {".pdf", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
_PAGE_SUFFIX_RE = re.compile(r"[_\- ]?(trang|page)[_\- ]?(\d+)$", re.IGNORECASE)

STATUS_TESTABLE = "kiem_tra_duoc"
STATUS_ONLY_ONE = "Chỉ có 1 bài"
STATUS_LOW_TEXT = "Không đủ chữ"
UNALIGNED_NOTE = "có trang không thấy góc đen, đã dùng cả trang"


@dataclass(frozen=True)
class ExamRef:
    student: str
    mssv: str
    session: str
    files: tuple[Path, ...]
    seed: int


@dataclass
class Exam:
    ref: ExamRef
    pages: list[np.ndarray]
    strokes: int
    usable: bool
    preview: np.ndarray | None
    header: np.ndarray | None
    sheet_types: list[str]
    notes: list[str]


# ==================== 1. QUÉT THƯ MỤC LỚP ====================

def parse_session_and_page(path: Path) -> tuple[str, int | None]:
    stem = path.stem
    m = _PAGE_SUFFIX_RE.search(stem)
    if m:
        return stem[: m.start()], int(m.group(2))
    return stem, None


def scan_class(root: Path | str) -> list[ExamRef]:
    root_path = Path(root)
    if not root_path.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục lớp: {root_path}")

    student_dirs = sorted(
        p for p in root_path.iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    raw_refs: list[tuple[str, str, str, tuple[Path, ...]]] = []
    for sdir in student_dirs:
        student = sdir.name
        mssv = student.split("_", 1)[0]
        grouped: dict[str, list[tuple[int, str, Path]]] = {}
        for f in sorted(sdir.iterdir(), key=lambda p: p.name):
            if not f.is_file() or f.name.startswith(".") or f.suffix.lower() not in ALLOWED_EXTS:
                continue
            session, page_num = parse_session_and_page(f)
            order_key = (page_num if page_num is not None else 0, f.name, f)
            grouped.setdefault(session, []).append(order_key)

        for session, items in grouped.items():
            items.sort(key=lambda t: (t[0], t[1]))
            files = tuple(t[2] for t in items)
            raw_refs.append((mssv, session, student, files))

    raw_refs.sort(key=lambda t: (t[0], t[1], t[2]))
    return [
        ExamRef(student=student, mssv=mssv, session=session, files=files, seed=idx)
        for idx, (mssv, session, student, files) in enumerate(raw_refs)
    ]


# ==================== 2. ĐỌC ẢNH & RENDER PDF ====================

@functools.lru_cache(maxsize=1)
def find_pdftoppm() -> str | None:
    cmd = shutil.which("pdftoppm")
    if cmd:
        return cmd
    for base in (Path.cwd() / ".cache" / "poppler", Path(__file__).resolve().parents[2] / ".cache" / "poppler"):
        if base.is_dir():
            for exe in sorted(base.rglob("pdftoppm.exe")):
                return str(exe)
            for exe in sorted(base.rglob("pdftoppm")):
                if exe.is_file():
                    return str(exe)
    return None


def read_gray_image(path: Path) -> np.ndarray | None:
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
        if buf.size > 0:
            img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                return img
    except Exception:
        pass
    try:
        with Image.open(path) as im:
            return np.array(im.convert("L"), dtype=np.uint8)
    except Exception:
        return None


def render_pdf_gray(path: Path, dpi: int = 200, prefer_pdftoppm: bool = True) -> list[np.ndarray]:
    pdftoppm = find_pdftoppm() if prefer_pdftoppm else None
    if pdftoppm is not None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_prefix = str(Path(tmpdir) / "page")
            res = subprocess.run(
                [pdftoppm, "-gray", "-r", str(dpi), "-png", str(path), out_prefix],
                capture_output=True,
                check=False,
            )
            if res.returncode == 0:
                pngs = sorted(Path(tmpdir).glob("page*.png"))
                pages = [read_gray_image(p) for p in pngs]
                valid = [p for p in pages if p is not None]
                if valid and len(valid) == len(pngs):
                    return valid

    import pymupdf

    pages = []
    with pymupdf.open(str(path)) as doc:
        for page in doc:
            pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()
            pages.append(arr)
    return pages


def render_exam_files(
    files: tuple[Path, ...],
    dpi: int = 200,
    prefer_pdftoppm: bool = True,
) -> tuple[list[np.ndarray], list[str]]:
    pages: list[np.ndarray] = []
    notes: list[str] = []
    for f in files:
        try:
            if f.suffix.lower() == ".pdf":
                rendered = render_pdf_gray(f, dpi=dpi, prefer_pdftoppm=prefer_pdftoppm)
                if not rendered:
                    notes.append(f"file không đọc được: {f.name}")
                else:
                    pages.extend(rendered)
            else:
                img = read_gray_image(f)
                if img is None:
                    notes.append(f"file không đọc được: {f.name}")
                else:
                    pages.append(img)
        except Exception:
            notes.append(f"file không đọc được: {f.name}")
    return pages, notes


# ==================== 3. CĂN CHỈNH TRANG GIẤY (4 GÓC ĐEN) ====================

def find_corner_markers(gray: np.ndarray, cfg: PageConfig) -> dict[str, tuple[float, float]]:
    h, w = gray.shape[:2]
    s = cfg.scale
    k = max(w, h * 8.5 / 11.0) / (8.5 * cfg.render_dpi)

    w_min = cfg.corner_w_min_150 * s * k
    w_max = cfg.corner_w_max_150 * s * k
    h_min = cfg.corner_h_min_150 * s * k
    h_max = cfg.corner_h_max_150 * s * k
    top_cut_h = cfg.corner_top_cut_h_150 * s * k
    top_cut_off = cfg.corner_top_cut_offset_150 * s * k

    bw = ((gray < cfg.corner_thresh) * 255).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)

    corners: dict[str, tuple[float, float]] = {}
    for idx in range(1, num_labels):
        x = float(stats[idx, cv2.CC_STAT_LEFT])
        y = float(stats[idx, cv2.CC_STAT_TOP])
        cw = float(stats[idx, cv2.CC_STAT_WIDTH])
        ch = float(stats[idx, cv2.CC_STAT_HEIGHT])
        area = float(stats[idx, cv2.CC_STAT_AREA])

        if not (w_min <= cw <= w_max and h_min <= ch <= h_max):
            continue
        if area <= cfg.corner_solidity_min * cw * ch:
            continue

        cx = x + cw / 2.0
        if y == 0.0 and ch < top_cut_h:
            cy = y + ch - top_cut_off
        else:
            cy = y + ch / 2.0

        in_x_corner = cx < cfg.corner_x_margin * w or cx > (1.0 - cfg.corner_x_margin) * w
        in_y_corner = cy < cfg.corner_y_margin * h or cy > (1.0 - cfg.corner_y_margin) * h
        if not (in_x_corner and in_y_corner):
            continue

        quad = ("T" if cy < 0.5 * h else "B") + ("L" if cx < 0.5 * w else "R")
        # Nếu một góc có nhiều ô thì ô sau cùng thắng (mục 8.2)
        corners[quad] = (cx, cy)

    return corners


def _check_geometry(corners: dict[str, tuple[float, float]], width: int, cfg: PageConfig) -> bool:
    if len(corners) < 3:
        return False

    v_dists: list[float] = []
    for top_k, bot_k in (("TL", "BL"), ("TR", "BR")):
        if top_k in corners and bot_k in corners:
            p1, p2 = corners[top_k], corners[bot_k]
            if p2[1] <= p1[1]:
                return False
            v_dists.append(math.hypot(p2[0] - p1[0], p2[1] - p1[1]))

    h_dists: list[float] = []
    for left_k, right_k in (("TL", "TR"), ("BL", "BR")):
        if left_k in corners and right_k in corners:
            p1, p2 = corners[left_k], corners[right_k]
            if p2[0] <= p1[0]:
                return False
            h_dists.append(math.hypot(p2[0] - p1[0], p2[1] - p1[1]))

    if not v_dists or not h_dists:
        return False

    mean_v = sum(v_dists) / len(v_dists)
    mean_h = sum(h_dists) / len(h_dists)
    if mean_h <= 0:
        return False

    aspect = mean_v / mean_h
    if not (cfg.geom_aspect_min <= aspect <= cfg.geom_aspect_max):
        return False
    if mean_h < cfg.geom_min_width_ratio * width:
        return False

    return True


def align_page(gray: np.ndarray, cfg: PageConfig) -> np.ndarray | None:
    _, w = gray.shape[:2]
    corners = find_corner_markers(gray, cfg)
    if not _check_geometry(corners, w, cfg):
        return None

    pad, fw, fh = float(cfg.pad), float(cfg.fw), float(cfg.fh)
    targets = {
        "TL": (pad, pad),
        "TR": (pad + fw, pad),
        "BL": (pad, pad + fh),
        "BR": (pad + fw, pad + fh),
    }
    out_size = (cfg.aligned_width, cfg.aligned_height)
    order = [k for k in ("TL", "TR", "BL", "BR") if k in corners]

    if len(order) == 4:
        src = np.array([corners[k] for k in order], dtype=np.float32)
        dst = np.array([targets[k] for k in order], dtype=np.float32)
        mat = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(
            gray, mat, out_size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255
        )

    src3 = np.array([corners[k] for k in order[:3]], dtype=np.float32)
    dst3 = np.array([targets[k] for k in order[:3]], dtype=np.float32)
    mat3 = cv2.getAffineTransform(src3, dst3)
    return cv2.warpAffine(
        gray, mat3, out_size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255
    )


# ==================== 4. NHẬN DIỆN LOẠI PHIẾU, CẮT VÙNG & XOÁ DÒNG KẺ ====================

def _find_circles(roi: np.ndarray, cfg: SheetConfig) -> np.ndarray:
    blurred = cv2.GaussianBlur(roi, (3, 3), 0)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=cfg.hough_dp,
        minDist=cfg.hough_min_dist,
        param1=cfg.hough_param1,
        param2=cfg.hough_param2,
        minRadius=cfg.hough_min_radius,
        maxRadius=cfg.hough_max_radius,
    )
    return np.empty((0, 3), dtype=np.float32) if circles is None else circles[0]


def _find_mssv_first_row(small: np.ndarray, cfg: SheetConfig) -> float | None:
    x0, y0, x1, y1 = cfg.mssv_roi
    circles = _find_circles(small[y0:y1, x0:x1], cfg)
    if len(circles) < cfg.mssv_min_circles:
        return None

    ys = np.sort(circles[:, 1] + float(y0))
    groups: list[list[float]] = [[float(ys[0])]]
    for y in ys[1:]:
        fy = float(y)
        if fy - groups[-1][-1] > cfg.mssv_row_gap:
            groups.append([fy])
        else:
            groups[-1].append(fy)

    rows = [sum(g) / len(g) for g in groups if len(g) >= cfg.mssv_min_row_circles]
    for i, start_y in enumerate(rows):
        chain = [start_y]
        for next_y in rows[i + 1 :]:
            gap = next_y - chain[-1]
            if cfg.mssv_step_min <= gap <= cfg.mssv_step_max:
                chain.append(next_y)
            elif gap > cfg.mssv_step_max:
                break
        if len(chain) >= cfg.mssv_min_rows:
            return chain[0]
    return None


def detect_sheet_type(aligned_gray: np.ndarray, cfg: SheetConfig) -> str:
    small = cv2.resize(aligned_gray, (cfg.detect_width, cfg.detect_height), interpolation=cv2.INTER_AREA)
    mx0, my0, mx1, my1 = cfg.mcq_roi
    if len(_find_circles(small[my0:my1, mx0:mx1], cfg)) > cfg.mcq_min_circles:
        return "tracnghiem"
    r0 = _find_mssv_first_row(small, cfg)
    if r0 is not None and r0 >= cfg.gop_r0_min:
        return "gop"
    return "tuluan"


def _crop_box_150(img: np.ndarray, box_150: tuple[int, int, int, int], scale: float) -> np.ndarray:
    x0, y0, x1, y1 = box_150
    return img[round(y0 * scale) : round(y1 * scale), round(x0 * scale) : round(x1 * scale)]


def crop_aligned_regions(
    aligned_gray: np.ndarray,
    sheet_type: str,
    cfg: Config,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    scale = cfg.page.scale
    spec = cfg.sheet.region_for(sheet_type)
    header = _crop_box_150(aligned_gray, spec.header, scale) if spec.header is not None else None
    work = _crop_box_150(aligned_gray, spec.work, scale) if spec.work is not None else None
    return header, work


def _resize_to_width(gray: np.ndarray, target_w: int) -> np.ndarray:
    h, w = gray.shape[:2]
    if w == target_w:
        return gray
    target_h = max(1, round(h * target_w / w))
    interp = cv2.INTER_AREA if target_w < w else cv2.INTER_CUBIC
    return cv2.resize(gray, (target_w, target_h), interpolation=interp)


def crop_unaligned_page(gray: np.ndarray, cfg: Config) -> tuple[np.ndarray, str | None]:
    h, w = gray.shape[:2]
    if h > cfg.page.unaligned_tall_ratio * w:
        resized = _resize_to_width(gray, cfg.page.unaligned_full_width)
        drop_y = int(round(resized.shape[0] * cfg.page.unaligned_top_drop))
        return resized[drop_y:, :], UNALIGNED_NOTE
    return _resize_to_width(gray, cfg.page.crop_width), None


def binarize_and_count_strokes(
    work_gray: np.ndarray,
    cfg: BinarizeConfig,
    is_cvl: bool = False,
) -> tuple[np.ndarray, int]:
    margin = cfg.left_margin_cvl if is_cvl else cfg.left_margin_exam
    gray = work_gray[:, margin:] if (margin > 0 and work_gray.shape[1] > margin) else work_gray

    blurred = cv2.GaussianBlur(gray, (cfg.blur_ksize, cfg.blur_ksize), 0)
    bw = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, cfg.adaptive_block, cfg.adaptive_c
    )

    k_len = cfg.line_kernel_len
    lh = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k_len, 1)))
    lv = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_len)))
    lines = cv2.dilate(cv2.bitwise_or(lh, lv), np.ones((cfg.line_dilate_ksize, cfg.line_dilate_ksize), dtype=np.uint8))
    bw = cv2.subtract(bw, lines)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(bw, dtype=np.uint8), 0

    areas = stats[1:, cv2.CC_STAT_AREA]
    keep_lut = np.zeros(num_labels, dtype=np.uint8)
    keep_lut[1:] = (areas >= cfg.min_cc_area).astype(np.uint8) * 255
    cleaned = keep_lut[labels]
    strokes = int(np.sum(areas >= cfg.min_stroke_area))
    return cleaned, strokes


# ==================== 5. NẠP & LƯU ĐỆM BÀI THI ====================

def _exam_cache_path(cache_dir: Path, ref: ExamRef, cfg: Config, prefer_pdftoppm: bool) -> Path:
    h = hashlib.sha256()
    h.update(json.dumps(cfg.page.__dict__, sort_keys=True).encode("utf-8"))
    h.update(json.dumps(str(cfg.sheet), sort_keys=True).encode("utf-8"))
    h.update(json.dumps(cfg.binarize.__dict__, sort_keys=True).encode("utf-8"))
    h.update(b"pdftoppm" if prefer_pdftoppm else b"fitz")
    for p in ref.files:
        h.update(p.name.encode("utf-8"))
        if p.is_file():
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
    return cache_dir / f"{ref.mssv}_{ref.session}_{h.hexdigest()[:16]}.npz"


def _load_exam_from_cache(path: Path, ref: ExamRef) -> Exam | None:
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            n_pages = int(data["n_pages"])
            pages = [data[f"p_{i}"] for i in range(n_pages)]
            return Exam(
                ref=ref,
                pages=pages,
                strokes=int(data["strokes"]),
                usable=bool(data["usable"]),
                preview=data["preview"] if int(data["has_preview"]) == 1 else None,
                header=data["header"] if int(data["has_header"]) == 1 else None,
                sheet_types=json.loads(str(data["sheet_types_json"])),
                notes=json.loads(str(data["notes_json"])),
            )
    except Exception:
        return None


def _save_exam_to_cache(path: Path, exam: Exam) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "n_pages": np.array(len(exam.pages), dtype=np.int32),
        "strokes": np.array(exam.strokes, dtype=np.int32),
        "usable": np.array(exam.usable, dtype=np.bool_),
        "has_preview": np.array(1 if exam.preview is not None else 0, dtype=np.int32),
        "has_header": np.array(1 if exam.header is not None else 0, dtype=np.int32),
        "sheet_types_json": np.array(json.dumps(exam.sheet_types, ensure_ascii=False)),
        "notes_json": np.array(json.dumps(exam.notes, ensure_ascii=False)),
    }
    for i, bw in enumerate(exam.pages):
        payload[f"p_{i}"] = bw
    if exam.preview is not None:
        payload["preview"] = exam.preview
    if exam.header is not None:
        payload["header"] = exam.header
    np.savez_compressed(path, **payload)


def load_exam(
    ref: ExamRef,
    cfg: Config,
    prefer_pdftoppm: bool = True,
    exam_cache_dir: Path | str | None = None,
) -> Exam:
    c_path: Path | None = None
    if exam_cache_dir is not None:
        c_path = _exam_cache_path(Path(exam_cache_dir), ref, cfg, prefer_pdftoppm)
        cached = _load_exam_from_cache(c_path, ref)
        if cached is not None:
            return cached

    raw_pages, notes = render_exam_files(ref.files, dpi=cfg.page.render_dpi, prefer_pdftoppm=prefer_pdftoppm)
    bw_pages: list[np.ndarray] = []
    sheet_types: list[str] = []
    total_strokes = 0
    preview: np.ndarray | None = None
    header: np.ndarray | None = None

    for raw in raw_pages:
        aligned = align_page(raw, cfg.page)
        if aligned is not None:
            stype = detect_sheet_type(aligned, cfg.sheet)
            sheet_types.append(stype)
            header_crop, work_crop = crop_aligned_regions(aligned, stype, cfg)
            if header is None and header_crop is not None:
                header = header_crop
            if work_crop is None:
                continue
        else:
            sheet_types.append("khong_can_duoc")
            work_crop, unaligned_note = crop_unaligned_page(raw, cfg)
            if unaligned_note and unaligned_note not in notes:
                notes.append(unaligned_note)

        bw, n_strokes = binarize_and_count_strokes(work_crop, cfg.binarize, is_cvl=False)
        if n_strokes > 0:
            bw_pages.append(bw)
            total_strokes += n_strokes
            if preview is None:
                preview = work_crop

    usable = total_strokes >= cfg.binarize.min_usable_strokes
    if not usable:
        notes.append(f"{ref.session}: ít chữ ({total_strokes} nét)")

    exam = Exam(
        ref=ref,
        pages=bw_pages,
        strokes=total_strokes,
        usable=usable,
        preview=preview,
        header=header,
        sheet_types=sheet_types,
        notes=notes,
    )
    if c_path is not None:
        _save_exam_to_cache(c_path, exam)
    return exam


def load_exams(
    refs: list[ExamRef],
    cfg: Config,
    prefer_pdftoppm: bool = True,
    exam_cache_dir: Path | str | None = ".cache/exams",
    max_workers: int = 8,
) -> list[Exam]:
    if max_workers <= 1 or len(refs) <= 1:
        return [load_exam(r, cfg, prefer_pdftoppm=prefer_pdftoppm, exam_cache_dir=exam_cache_dir) for r in refs]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(
            pool.map(
                lambda r: load_exam(r, cfg, prefer_pdftoppm=prefer_pdftoppm, exam_cache_dir=exam_cache_dir),
                refs,
            )
        )


def compute_student_statuses(exams: list[Exam]) -> dict[str, str]:
    by_sv: dict[str, list[Exam]] = {}
    for ex in exams:
        by_sv.setdefault(ex.ref.mssv, []).append(ex)
    return {
        mssv: (
            STATUS_ONLY_ONE
            if len(sv_exams) == 1
            else (STATUS_LOW_TEXT if sum(1 for e in sv_exams if e.usable) < 2 else STATUS_TESTABLE)
        )
        for mssv, sv_exams in by_sv.items()
    }
