"""Đọc tự động ô tô tròn MSSV (8x10), tự xẻ xấp PDF quét chung cả lớp và nhập tệp nén ZIP / thư mục."""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass
from pathlib import Path
import re
import shutil
from typing import Callable
import unicodedata
import zipfile

import cv2
import numpy as np
import pymupdf

from thiho.config import Config, SheetConfig
from thiho.preprocess import ALLOWED_EXTS, align_page, detect_sheet_type, render_pdf_gray

_MSSV_8_RE = re.compile(r"(\d{8})")


def sanitize_slug(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text.strip())
    ascii_str = "".join(ch for ch in norm if not unicodedata.combining(ch)).replace("đ", "d").replace("Đ", "D")
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", ascii_str).strip("_")
    return cleaned or "dot_thi"


# ==================== 1. BỘ ĐỌC LƯỚI TÔ TRÒN MSSV 8x10 ====================

@dataclass
class MssvReadResult:
    mssv: str | None
    raw_digits: str
    confidence: float
    has_grid: bool
    blank_grid: bool
    needs_review: bool
    issues: list[str]
    col_confidences: list[float]


def encode_overview_strip_b64(aligned_gray: np.ndarray | None, raw_gray: np.ndarray) -> str:
    if aligned_gray is not None:
        small = cv2.resize(aligned_gray, (1080, 1580), interpolation=cv2.INTER_AREA)
        crop = small[115:525, 130:1065]
    else:
        h, w = raw_gray.shape[:2]
        nh = max(1, int(round(h * 1080.0 / float(max(w, 1)))))
        small = cv2.resize(raw_gray, (1080, nh), interpolation=cv2.INTER_AREA)
        crop = small[: min(nh, 460), :]
    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def _find_mssv_grid_quad(roi_gray: np.ndarray) -> np.ndarray | None:
    bw = cv2.adaptiveThreshold(
        cv2.GaussianBlur(roi_gray, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 10
    )
    h_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (110, 1)))
    v_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 110)))
    grid = cv2.dilate(cv2.bitwise_or(h_lines, v_lines), np.ones((3, 3), dtype=np.uint8))

    contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_cnt, best_area = None, 0.0
    for cnt in contours:
        _, _, w, h = cv2.boundingRect(cnt)
        if 195 <= w <= 310 and 165 <= h <= 275 and float(w * h) > best_area:
            best_area = float(w * h)
            best_cnt = cnt
    if best_cnt is None:
        return None

    pts = best_cnt.reshape(-1, 2).astype(np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    quad = np.array(
        [pts[int(np.argmin(s))], pts[int(np.argmin(diff))], pts[int(np.argmax(s))], pts[int(np.argmax(diff))]],
        dtype=np.float32,
    )
    top_w = float(np.linalg.norm(quad[1] - quad[0]))
    bot_w = float(np.linalg.norm(quad[2] - quad[3]))
    left_h = float(np.linalg.norm(quad[3] - quad[0]))
    right_h = float(np.linalg.norm(quad[2] - quad[1]))
    if min(top_w, bot_w) < 185 or min(left_h, right_h) < 155 or abs(top_w - bot_w) > 28 or abs(left_h - right_h) > 28:
        return None
    return quad


def read_mssv_from_aligned(aligned_gray: np.ndarray | None, cfg: SheetConfig) -> MssvReadResult:
    if aligned_gray is None:
        return MssvReadResult(None, "", 0.0, False, True, True, ["trang không căn chỉnh được 4 góc đen"], [])

    small = cv2.resize(aligned_gray, (cfg.detect_width, cfg.detect_height), interpolation=cv2.INTER_AREA)
    roi = small[195:535, 640:965]
    quad = _find_mssv_grid_quad(roi)
    if quad is None:
        return MssvReadResult(
            None, "", 0.0, False, True, True,
            ["không tìm thấy khung tô MSSV (có thể là mặt sau / trang viết thêm)"], [],
        )

    cell_w, cell_h = 40, 40
    out_w, out_h = 8 * cell_w, 10 * cell_h
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    warped = cv2.warpPerspective(roi, cv2.getPerspectiveTransform(quad, dst), (out_w, out_h), flags=cv2.INTER_LINEAR)

    yy, xx = np.ogrid[:cell_h, :cell_w]
    disk_mask = ((xx - (cell_w - 1) / 2.0) ** 2 + (yy - (cell_h - 1) / 2.0) ** 2) <= (11.5**2)

    digits: list[str] = []
    col_confs: list[float] = []
    issues: list[str] = []

    for c in range(8):
        dark = np.array(
            [255.0 - float(np.mean(warped[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w][disk_mask])) for r in range(10)],
            dtype=np.float32,
        )
        order = np.argsort(dark)[::-1]
        best_r, second_r = int(order[0]), int(order[1])
        contrast = float(dark[best_r] - float(np.median(dark)))
        gap_second = float(dark[best_r] - dark[second_r])

        if contrast < 16.0:
            digits.append("?")
            col_confs.append(0.0)
            issues.append(f"cột {c + 1} chưa tô hoặc tô quá mờ")
            continue

        rel_gap = gap_second / max(contrast, 1.0)
        conf = float(np.clip(min(contrast / 55.0, 1.0) * min(rel_gap / 0.45, 1.0), 0.0, 1.0))
        digits.append(str(best_r))
        col_confs.append(round(conf, 3))
        if gap_second < 11.0 or rel_gap < 0.25:
            issues.append(f"cột {c + 1} có dấu hiệu tô 2 ô hoặc tẩy chưa sạch ({best_r}/{second_r})")
        elif contrast < 24.0:
            issues.append(f"cột {c + 1} tô hơi nhạt ({best_r})")

    raw_digits = "".join(digits)
    num_blank = raw_digits.count("?")
    blank_grid = num_blank >= 5
    if blank_grid:
        issues = ["sinh viên bỏ trống chưa tô khung tròn MSSV"]
    valid_8 = num_blank == 0 and len(raw_digits) == 8
    overall_conf = 0.0 if blank_grid else (float(np.min(col_confs)) if col_confs else 0.0)

    return MssvReadResult(
        mssv=raw_digits if valid_8 else None,
        raw_digits="" if blank_grid else raw_digits,
        confidence=round(overall_conf, 3),
        has_grid=True,
        blank_grid=blank_grid,
        needs_review=(not valid_8) or bool(issues) or (overall_conf < 0.55),
        issues=issues,
        col_confidences=col_confs,
    )


# ==================== 2. TÁCH XẤP PDF CẢ LỚP & NHẬP ZIP / THƯ MỤC ====================

@dataclass
class BatchPageItem:
    item_id: str
    source_pdf: str
    source_name: str
    page_index: int
    sheet_type: str
    detected_mssv: str | None
    raw_digits: str
    assigned_mssv: str
    confidence: float
    has_grid: bool
    inherited_from_prev: bool
    needs_review: bool
    issues: list[str]
    preview_b64: str
    skip: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def analyze_batch_pdfs(
    pdf_paths: list[Path],
    cfg: Config,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> list[BatchPageItem]:
    page_counts = []
    for p in pdf_paths:
        with pymupdf.open(str(p)) as doc:
            page_counts.append(len(doc))
    total_pages = max(sum(page_counts), 1)

    items: list[BatchPageItem] = []
    done = 0
    for file_idx, pdf_path in enumerate(pdf_paths):
        pages_gray = render_pdf_gray(pdf_path, dpi=cfg.page.render_dpi, prefer_pdftoppm=True)
        prev_valid_mssv: str | None = None

        for p_idx, gray in enumerate(pages_gray):
            done += 1
            if progress_cb is not None:
                progress_cb(done, total_pages, f"Đang đọc trang {p_idx + 1}/{len(pages_gray)} ({pdf_path.name})")

            aligned = align_page(gray, cfg.page)
            sheet_t = detect_sheet_type(aligned, cfg.sheet) if aligned is not None else "khong_can_duoc"
            read_res = read_mssv_from_aligned(aligned, cfg.sheet)
            preview_b64 = encode_overview_strip_b64(aligned, gray)

            assigned = read_res.mssv or ""
            inherited = False
            issues = list(read_res.issues)
            needs_rev = read_res.needs_review

            if read_res.mssv:
                prev_valid_mssv = read_res.mssv
            elif read_res.blank_grid:
                if sheet_t in ("tracnghiem", "gop"):
                    prev_valid_mssv = None
                    issues = ["tờ đầu chưa tô tròn MSSV — vui lòng nhập theo số viết tay trên ảnh"]
                    needs_rev = True
                elif prev_valid_mssv:
                    assigned = prev_valid_mssv
                    inherited = True
                    needs_rev = True
                    issues = [f"tờ tự luận/trang nối tiếp bỏ trống ô tô (tự ghép theo tờ trước: {prev_valid_mssv})"]
            else:
                prev_valid_mssv = None
                if "?" in read_res.raw_digits:
                    assigned = read_res.raw_digits

            items.append(
                BatchPageItem(
                    item_id=f"f{file_idx}_p{p_idx}",
                    source_pdf=str(pdf_path.resolve()),
                    source_name=pdf_path.name,
                    page_index=p_idx,
                    sheet_type=sheet_t,
                    detected_mssv=read_res.mssv,
                    raw_digits=read_res.raw_digits,
                    assigned_mssv=assigned,
                    confidence=read_res.confidence,
                    has_grid=read_res.has_grid,
                    inherited_from_prev=inherited,
                    needs_review=needs_rev,
                    issues=issues,
                    preview_b64=preview_b64,
                    skip=False,
                )
            )
    return items


def _resolve_student_dir(class_dir: Path, mssv: str, student_name: str | None = None) -> Path:
    class_dir.mkdir(parents=True, exist_ok=True)
    for child in sorted(class_dir.iterdir()):
        if child.is_dir() and (child.name == mssv or child.name.startswith(f"{mssv}_")):
            if student_name and child.name == mssv:
                slug = sanitize_slug(student_name).replace("_", "")
                if slug and not (class_dir / f"{mssv}_{slug}").exists():
                    renamed = class_dir / f"{mssv}_{slug}"
                    child.rename(renamed)
                    return renamed
            return child

    if student_name:
        slug = sanitize_slug(student_name).replace("_", "")
        if slug:
            target = class_dir / f"{mssv}_{slug}"
            target.mkdir(parents=True, exist_ok=True)
            return target
    target = class_dir / mssv
    target.mkdir(parents=True, exist_ok=True)
    return target


def commit_batch_pages(
    class_dir: Path,
    session_name: str,
    page_mappings: list[dict],
    student_names: dict[str, str] | None = None,
) -> dict:
    session_slug = sanitize_slug(session_name)
    names_map = student_names or {}
    grouped: dict[str, list[tuple[str, int]]] = {}
    skipped = 0
    invalid: list[str] = []

    for row in page_mappings:
        if row.get("skip"):
            skipped += 1
            continue
        mssv = str(row.get("assigned_mssv", "")).strip()
        if not re.fullmatch(r"\d{8}", mssv):
            invalid.append(f"{row.get('source_name', '?')} trang {int(row.get('page_index', 0)) + 1}: '{mssv}'")
            continue
        grouped.setdefault(mssv, []).append((str(row["source_pdf"]), int(row["page_index"])))

    if invalid:
        raise ValueError(
            "Còn trang chưa có MSSV hợp lệ (đúng 8 chữ số) hoặc chưa đánh dấu Bỏ qua: " + "; ".join(invalid[:5])
        )

    opened_docs: dict[str, pymupdf.Document] = {}
    written_students, written_pages = 0, 0
    try:
        for mssv, src_pages in sorted(grouped.items()):
            sv_dir = _resolve_student_dir(class_dir, mssv, names_map.get(mssv))
            out_doc = pymupdf.open()
            for src_path, p_idx in src_pages:
                if src_path not in opened_docs:
                    opened_docs[src_path] = pymupdf.open(src_path)
                out_doc.insert_pdf(opened_docs[src_path], from_page=p_idx, to_page=p_idx)
                written_pages += 1
            out_doc.save(str(sv_dir / f"{session_slug}.pdf"))
            out_doc.close()
            written_students += 1
    finally:
        for doc in opened_docs.values():
            doc.close()

    return {
        "session": session_slug,
        "students_written": written_students,
        "pages_written": written_pages,
        "pages_skipped": skipped,
    }


def _import_tree(root_dir: Path, class_dir: Path, fallback_session: str = "dot_thi") -> dict:
    subdirs = [d for d in root_dir.iterdir() if d.is_dir() and not d.name.startswith((".", "__MACOSX"))]
    top_files = [f for f in root_dir.iterdir() if f.is_file() and f.suffix.lower() in ALLOWED_EXTS]
    if len(subdirs) == 1 and not top_files:
        sub_first = subdirs[0]
        sub_children_dirs = [d for d in sub_first.iterdir() if d.is_dir() and not d.name.startswith((".", "__MACOSX"))]
        if not _MSSV_8_RE.match(sub_first.name) and sub_children_dirs:
            root_dir = sub_first
            subdirs = sub_children_dirs
            top_files = [f for f in root_dir.iterdir() if f.is_file() and f.suffix.lower() in ALLOWED_EXTS]

    imported_files = 0
    students_touched: set[str] = set()

    if top_files:
        sess_slug = sanitize_slug(fallback_session)
        for f in sorted(top_files):
            m_file = _MSSV_8_RE.search(f.stem)
            if m_file:
                mssv = m_file.group(1)
                shutil.copy2(f, _resolve_student_dir(class_dir, mssv) / f"{sess_slug}{f.suffix.lower()}")
                imported_files += 1
                students_touched.add(mssv)

    for child in sorted(subdirs):
        m_dir = _MSSV_8_RE.match(child.name)
        if m_dir:
            mssv = m_dir.group(1)
            sv_dir = _resolve_student_dir(class_dir, mssv, child.name[8:].lstrip("_- ") or None)
            for f in sorted(child.iterdir()):
                if f.is_file() and f.suffix.lower() in ALLOWED_EXTS:
                    shutil.copy2(f, sv_dir / f.name)
                    imported_files += 1
                    students_touched.add(mssv)
        else:
            sess_slug = sanitize_slug(child.name)
            for f in sorted(child.iterdir()):
                if f.is_file() and f.suffix.lower() in ALLOWED_EXTS:
                    m_file = _MSSV_8_RE.search(f.stem)
                    if m_file:
                        mssv = m_file.group(1)
                        shutil.copy2(f, _resolve_student_dir(class_dir, mssv) / f"{sess_slug}{f.suffix.lower()}")
                        imported_files += 1
                        students_touched.add(mssv)

    return {"students_imported": len(students_touched), "files_imported": imported_files}


def import_archive_to_class(zip_path: Path, class_dir: Path, tmp_extract_dir: Path) -> dict:
    if tmp_extract_dir.exists():
        shutil.rmtree(tmp_extract_dir)
    tmp_extract_dir.mkdir(parents=True, exist_ok=True)
    root_resolved = tmp_extract_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if not str((tmp_extract_dir / member.filename).resolve()).startswith(str(root_resolved)):
                raise ValueError("File ZIP chứa đường dẫn không hợp lệ")
        zf.extractall(tmp_extract_dir)
    try:
        return _import_tree(tmp_extract_dir, class_dir, fallback_session=zip_path.stem)
    finally:
        shutil.rmtree(tmp_extract_dir, ignore_errors=True)


def import_folder_to_class(src_dir: Path, class_dir: Path) -> dict:
    if not src_dir.is_dir():
        raise ValueError(f"Không tìm thấy thư mục: {src_dir}")
    return _import_tree(src_dir, class_dir)
