"""Đọc tự động ô tô tròn & ô chữ số viết tay MSSV (8x10), lọc trang trống và xẻ xấp PDF cả lớp."""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass
import functools
from pathlib import Path
import re
import shutil
from typing import Callable
import unicodedata
import zipfile

import cv2
import numpy as np
import pymupdf
import torch
import torch.nn as nn

from thiho.config import Config, SheetConfig
from thiho.preprocess import (
    ALLOWED_EXTS,
    align_page,
    binarize_and_count_strokes,
    crop_aligned_regions,
    detect_sheet_type,
    render_pdf_gray,
)

_MSSV_8_RE = re.compile(r"(\d{8})")


def sanitize_slug(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text.strip())
    ascii_str = "".join(ch for ch in norm if not unicodedata.combining(ch)).replace("đ", "d").replace("Đ", "D")
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", ascii_str).strip("_")
    return cleaned or "dot_thi"


# ==================== 1. MÔ HÌNH NHẬN DIỆN CHỮ SỐ VIẾT TAY ====================

class DigitOCRNet(nn.Module):
    """Mạng CNN nhẹ (1x28x28 -> 10 lớp) nhận diện chữ số MSSV viết tay trong ô."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


@functools.lru_cache(maxsize=4)
def _load_digit_ocr(weights_dir_str: str) -> DigitOCRNet | None:
    ckpt_path = Path(weights_dir_str) / "digit_ocr.pth"
    if not ckpt_path.is_file():
        return None
    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    sd = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    model = DigitOCRNet()
    model.load_state_dict(sd)
    model.eval()
    return model


# ==================== 2. LỌC TRANG TRỐNG / PHIẾU KHÔNG NỘI DUNG ====================

def is_blank_page(gray: np.ndarray) -> bool:
    """Phát hiện trang trắng hoàn toàn hoặc chỉ có vệt mờ viền máy quét."""
    h, w = gray.shape[:2]
    inner = gray[int(h * 0.05) : int(h * 0.95), int(w * 0.05) : int(w * 0.95)]
    if inner.size == 0:
        return True
    dark_200 = float((inner < 200).mean())
    dark_160 = float((inner < 160).mean())
    std_val = float(inner.std())
    return dark_200 < 0.005 and dark_160 < 0.002 and std_val < 8.0


def _count_header_ink(small_gray: np.ndarray) -> int:
    hdr = small_gray[155:340, 260:615]
    if hdr.size == 0:
        return 0
    bw = cv2.adaptiveThreshold(
        cv2.GaussianBlur(hdr, (3, 3), 0),
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        25,
        12,
    )
    hl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1)))
    vl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 20)))
    clean = cv2.subtract(bw, cv2.dilate(cv2.bitwise_or(hl, vl), np.ones((3, 3), dtype=np.uint8)))
    return int((clean > 0).sum())


def is_unused_exam_sheet(
    aligned_gray: np.ndarray | None,
    sheet_type: str,
    cfg: Config,
    has_handwritten_mssv: bool,
) -> bool:
    """Kiểm tra tờ phiếu in sẵn có bị bỏ trắng hoàn toàn (không chữ, không MSSV, không đáp án) hay không."""
    if aligned_gray is None or has_handwritten_mssv:
        return False
    small = cv2.resize(aligned_gray, (cfg.sheet.detect_width, cfg.sheet.detect_height), interpolation=cv2.INTER_AREA)
    if _count_header_ink(small) >= 120:
        return False
    if sheet_type in ("tuluan", "gop"):
        _, work = crop_aligned_regions(aligned_gray, sheet_type, cfg)
        if work is None:
            return False
        _, strokes = binarize_and_count_strokes(work, cfg.binarize)
        return strokes < 12
    if sheet_type == "tracnghiem":
        mcq = small[520:1450, 90:990]
        if mcq.size == 0:
            return False
        dark = (mcq < 130).astype(np.uint8) * 255
        blobs = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        return int((blobs > 0).sum()) < 60
    return False


# ==================== 3. ĐỌC LƯỚI TÔ TRÒN MSSV 8x10 & Ô VIẾT TAY ====================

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


def _order_quad(pts: np.ndarray) -> np.ndarray:
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    return np.array(
        [
            pts[int(np.argmin(s))],
            pts[int(np.argmin(diff))],
            pts[int(np.argmax(s))],
            pts[int(np.argmax(diff))],
        ],
        dtype=np.float32,
    )


def _is_valid_grid_quad(quad: np.ndarray) -> bool:
    top_w = float(np.linalg.norm(quad[1] - quad[0]))
    bot_w = float(np.linalg.norm(quad[2] - quad[3]))
    left_h = float(np.linalg.norm(quad[3] - quad[0]))
    right_h = float(np.linalg.norm(quad[2] - quad[1]))
    mw = 0.5 * (top_w + bot_w)
    mh = 0.5 * (left_h + right_h)
    if not (185 <= mw <= 315 and 160 <= mh <= 285):
        return False
    if abs(top_w - bot_w) > 25 or abs(left_h - right_h) > 25:
        return False
    return 0.88 <= (mw / max(mh, 1.0)) <= 1.42


def _snap_axis_lines(prof: np.ndarray, num_lines: int, start_max: int, min_span: int, max_span: int) -> tuple[int, int, float]:
    ks = np.linspace(0.0, 1.0, num_lines, dtype=np.float32)
    n_len = int(prof.shape[0])
    p0s = np.arange(0, max(1, min(n_len - min_span, start_max)), 2, dtype=np.int32)
    upper_span = min(n_len, max_span)
    spans = np.arange(min_span, max(min_span + 1, upper_span), 2, dtype=np.int32)
    if p0s.size == 0 or spans.size == 0:
        return 0, max(1, n_len - 1), -1.0

    # Vectorized coarse search over all (p0, span) pairs
    p0_g = p0s[:, None]
    sp_g = spans[None, :]
    valid = (p0_g + sp_g) < n_len
    end_g = np.minimum(p0_g + sp_g, n_len - 1)
    idx_mat = np.round(p0_g[:, :, None] + sp_g[:, :, None] * ks[None, None, :]).astype(np.int32)
    idx_mat = np.clip(idx_mat, 0, n_len - 1)
    vals = prof[idx_mat]
    scores = vals.mean(axis=2) + 0.25 * np.minimum(vals[:, :, 0], vals[:, :, -1])
    scores = np.where(valid, scores, -1.0)
    flat_best = int(np.argmax(scores))
    bi, bj = divmod(flat_best, scores.shape[1])
    p0_c, p1_c = int(p0s[bi]), int(end_g[bi, bj])
    best_pair = (p0_c, p1_c)
    best_score = float(scores[bi, bj])

    # Fine 1px refinement around coarse optimum
    for p0 in range(max(0, p0_c - 3), min(n_len - min_span + 1, p0_c + 4)):
        for p1 in range(max(p0 + min_span, p1_c - 3), min(n_len, p1_c + 4)):
            idx = np.round(p0 + ks * (p1 - p0)).astype(np.int32)
            sc = float(prof[idx].mean()) + 0.25 * float(min(prof[idx[0]], prof[idx[-1]]))
            if sc > best_score:
                best_score = sc
                best_pair = (p0, p1)
    return best_pair[0], best_pair[1], best_score


def _snap_grid_geometry(
    roi_gray: np.ndarray,
    quad: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None, float] | None:
    """Căn khít 11 đường ngang & 9 đường dọc của bảng 8x10, đồng thời trích dải ô viết tay phía trên đúng tỉ lệ 1:1."""
    pad_x, pad_top, pad_bot = 24, 110, 24
    gw, gh = 256, 232
    dst = np.array(
        [[pad_x, pad_top], [pad_x + gw - 1, pad_top], [pad_x + gw - 1, pad_top + gh - 1], [pad_x, pad_top + gh - 1]],
        dtype=np.float32,
    )
    pw, ph = gw + 2 * pad_x, pad_top + gh + pad_bot
    padded = cv2.warpPerspective(roi_gray, cv2.getPerspectiveTransform(quad, dst), (pw, ph), flags=cv2.INTER_LINEAR, borderValue=255)

    band_y0 = pad_top - 6
    band = padded[band_y0:, :]
    bbw = cv2.adaptiveThreshold(
        cv2.GaussianBlur(band, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 8
    )
    bhl = cv2.morphologyEx(bbw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (35, 1)))
    bvl = cv2.morphologyEx(bbw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 35)))
    hp = cv2.GaussianBlur(bhl.mean(axis=1).astype(np.float32).reshape(-1, 1), (1, 5), 0).reshape(-1)
    vp = cv2.GaussianBlur(bvl.mean(axis=0).astype(np.float32).reshape(1, -1), (5, 1), 0).reshape(-1)

    y0, y1, ys_score = _snap_axis_lines(hp, 11, start_max=14, min_span=212, max_span=255)
    x0, x1, xs_score = _snap_axis_lines(vp, 9, start_max=pad_x + 14, min_span=220, max_span=gw + 22)
    if ys_score < 25.0 or xs_score < 25.0:
        return None

    gy0, gy1 = band_y0 + y0, band_y0 + y1
    warped_grid = cv2.resize(padded[gy0 : gy1 + 1, x0 : x1 + 1], (320, 400), interpolation=cv2.INTER_LINEAR)

    strip_raw = padded[max(0, gy0 - 68) : max(0, gy0 - 6), x0 : x1 + 1]
    box_strip: np.ndarray | None = None
    if strip_raw.size > 0 and strip_raw.shape[1] >= 40 and strip_raw.shape[0] >= 12:
        scale_s = 320.0 / float(strip_raw.shape[1])
        box_strip = cv2.resize(
            strip_raw,
            (320, max(1, int(round(strip_raw.shape[0] * scale_s)))),
            interpolation=cv2.INTER_CUBIC,
        )
    return warped_grid, box_strip, min(ys_score, xs_score)


def _collect_grid_candidates(roi_gray: np.ndarray) -> list[np.ndarray]:
    bw = cv2.adaptiveThreshold(
        cv2.GaussianBlur(roi_gray, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 9
    )
    candidates: list[np.ndarray] = []

    # Nguồn 1: contour bao kín trực tiếp (không phụ thuộc góc nghiêng tờ giấy)
    closed = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    for mode in (cv2.RETR_EXTERNAL, cv2.RETR_LIST):
        cnts, _ = cv2.findContours(closed, mode, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if not (28000 <= area <= 95000):
                continue
            rect = cv2.minAreaRect(cnt)
            rw, rh = rect[1]
            if rw < 10 or rh < 10 or (area / max(rw * rh, 1.0)) < 0.78:
                continue
            quad = _order_quad(cv2.boxPoints(rect).astype(np.float32))
            if _is_valid_grid_quad(quad):
                candidates.append(quad)

    # Nguồn 2: lọc đoạn nét dày (chịu được xoay ±3 độ)
    hl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (55, 3)))
    vl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 55)))
    grid = cv2.dilate(cv2.bitwise_or(hl, vl), np.ones((3, 3), dtype=np.uint8))
    cnts2, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in cnts2:
        area = cv2.contourArea(cnt)
        if not (28000 <= area <= 95000):
            continue
        quad = _order_quad(cv2.boxPoints(cv2.minAreaRect(cnt)).astype(np.float32))
        if _is_valid_grid_quad(quad):
            candidates.append(quad)

    # Loại ứng viên trùng tọa độ để tránh căn lặp
    unique: list[np.ndarray] = []
    for q in candidates:
        if not any(float(np.max(np.abs(q - u))) < 8.0 for u in unique):
            unique.append(q)
    return unique


def _find_mssv_grid_quad(roi_gray: np.ndarray) -> np.ndarray | None:
    best_quad: np.ndarray | None = None
    best_score = -1.0
    for quad in _collect_grid_candidates(roi_gray):
        snapped = _snap_grid_geometry(roi_gray, quad)
        if snapped is not None and snapped[2] > best_score:
            best_score = snapped[2]
            best_quad = quad
    return best_quad


def _score_bubbles(warped_grid: np.ndarray) -> MssvReadResult:
    cell_w, cell_h = 40, 40
    yy, xx = np.ogrid[:cell_h, :cell_w]
    core_disk = ((xx - (cell_w - 1) / 2.0) ** 2 + (yy - (cell_h - 1) / 2.0) ** 2) <= (9.0**2)
    paper_bg = float(np.percentile(warped_grid, 85))

    med_mat = np.zeros((10, 8), dtype=np.float32)
    q30_mat = np.zeros((10, 8), dtype=np.float32)
    fill_mat = np.zeros((10, 8), dtype=np.float32)
    for c in range(8):
        for r in range(10):
            cell = warped_grid[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w]
            vals = np.maximum(0.0, paper_bg - cell[core_disk].astype(np.float32))
            med_mat[r, c] = float(np.median(vals))
            q30_mat[r, c] = float(np.percentile(vals, 30))
            fill_mat[r, c] = float((vals > 30.0).mean())

    # Trừ nền theo từng hàng cho ô chưa bão hòa để triệt tiêu độ đậm của chữ in rỗng (8)/(9)
    raw_score = 0.55 * med_mat + 0.45 * q30_mat
    row_base = np.median(raw_score, axis=1, keepdims=True)
    score_mat = np.where(q30_mat >= 65.0, raw_score, np.maximum(0.0, raw_score - row_base))

    digits: list[str] = []
    col_confs: list[float] = []
    issues: list[str] = []
    for c in range(8):
        sc = score_mat[:, c]
        order = np.argsort(sc)[::-1]
        best_r, second_r = int(order[0]), int(order[1])
        contrast = float(sc[best_r] - float(np.median(sc)))
        gap_second = float(sc[best_r] - sc[second_r])

        if contrast < 18.0 or (fill_mat[best_r, c] < 0.45 and q30_mat[best_r, c] < 18.0):
            digits.append("?")
            col_confs.append(0.0)
            issues.append(f"cột {c + 1} chưa tô hoặc tô quá mờ")
            continue

        rel_gap = gap_second / max(contrast, 1.0)
        conf = float(np.clip(min(contrast / 34.0, 1.0) * min(rel_gap / 0.50, 1.0), 0.0, 1.0))
        digits.append(str(best_r))
        col_confs.append(round(conf, 3))
        if gap_second < 13.0 or rel_gap < 0.30:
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


def _read_roi_with_strip(roi_gray: np.ndarray) -> tuple[MssvReadResult, np.ndarray | None] | None:
    best_snap = None
    for quad in _collect_grid_candidates(roi_gray):
        snapped = _snap_grid_geometry(roi_gray, quad)
        if snapped is not None and (best_snap is None or snapped[2] > best_snap[2]):
            best_snap = snapped
    if best_snap is None:
        return None
    warped_grid, box_strip, _ = best_snap
    return _score_bubbles(warped_grid), box_strip


def _read_mssv_and_strip_from_aligned(
    aligned_gray: np.ndarray | None,
    cfg: SheetConfig,
) -> tuple[MssvReadResult, np.ndarray | None]:
    if aligned_gray is None:
        return MssvReadResult(None, "", 0.0, False, True, True, ["trang không căn chỉnh được 4 góc đen"], []), None

    small = cv2.resize(aligned_gray, (cfg.detect_width, cfg.detect_height), interpolation=cv2.INTER_AREA)
    out = _read_roi_with_strip(small[140:565, 605:990])
    if out is not None:
        return out

    return (
        MssvReadResult(
            None, "", 0.0, False, True, True,
            ["không tìm thấy khung tô MSSV (có thể là mặt sau / trang viết thêm)"], [],
        ),
        None,
    )


def read_mssv_from_aligned(aligned_gray: np.ndarray | None, cfg: SheetConfig) -> MssvReadResult:
    res, _ = _read_mssv_and_strip_from_aligned(aligned_gray, cfg)
    return res


def read_mssv_from_raw_page(
    raw_gray: np.ndarray,
    cfg: SheetConfig,
) -> tuple[MssvReadResult, np.ndarray | None]:
    """Quét trực tiếp góc trên phải khi trang bị mất dấu góc đen căn lề."""
    h, w = raw_gray.shape[:2]
    scale = cfg.detect_width / float(max(w, 1))
    small = cv2.resize(raw_gray, (cfg.detect_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    roi = small[int(sh * 0.04) : int(sh * 0.42), int(sw * 0.48) : int(sw * 0.95)]
    out = _read_roi_with_strip(roi)
    if out is not None:
        return out
    return MssvReadResult(None, "", 0.0, False, True, True, ["không tìm thấy khung tô MSSV"], []), None


def _extract_8_digit_crops(box_strip: np.ndarray | None) -> tuple[bool, list[np.ndarray]]:
    if box_strip is None or box_strip.shape[0] < 32:
        return False, []

    sh = box_strip.shape[0]
    bw = cv2.adaptiveThreshold(
        cv2.GaussianBlur(box_strip, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 9
    )
    hl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (75, 1)))
    hp = cv2.GaussianBlur(hl.mean(axis=1).astype(np.float32).reshape(-1, 1), (1, 3), 0).reshape(-1)

    best_pair = (max(0, sh - 52), sh - 8)
    best_sc = -1.0
    for y1 in range(max(30, sh - 28), sh - 1):
        for h_b in range(30, min(52, y1 + 1)):
            y0 = y1 - h_b
            sc = float(hp[y0] + hp[y1])
            if sc > best_sc:
                best_sc = sc
                best_pair = (y0, y1)

    y0, y1 = best_pair
    box_row = box_strip[y0 : y1 + 1, :]
    bh = box_row.shape[0]
    if bh < 14:
        return False, []

    rbw = cv2.adaptiveThreshold(
        cv2.GaussianBlur(box_row, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 7
    )
    rlines = cv2.bitwise_or(
        cv2.morphologyEx(rbw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (90, 1))),
        cv2.morphologyEx(rbw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(16, int(bh * 0.65))))),
    )

    crops: list[np.ndarray] = []
    non_empty = 0
    for c in range(8):
        x0, x1 = c * 40 + 2, (c + 1) * 40 - 2
        cell_bw = cv2.subtract(rbw[2 : bh - 2, x0:x1], rlines[2 : bh - 2, x0:x1])
        cell_gray = box_row[2 : bh - 2, x0:x1]
        if cell_bw.size == 0 or cell_bw.shape[0] < 8 or cell_bw.shape[1] < 8:
            crops.append(np.zeros((28, 28), dtype=np.float32))
            continue

        nlab, labels, stats, _ = cv2.connectedComponentsWithStats(cell_bw, connectivity=8)
        fg = np.zeros_like(cell_bw)
        ch_c, cw_c = cell_bw.shape
        for lid in range(1, nlab):
            lx, ly, lw, lh, area = stats[lid]
            if area < 7:
                continue
            if (ly <= 1 or ly + lh >= ch_c - 1) and lh <= 3:
                continue
            if (lx <= 1 or lx + lw >= cw_c - 1) and lw <= 3:
                continue
            fg[labels == lid] = 255

        if int((fg > 0).sum()) < 16:
            crops.append(np.zeros((28, 28), dtype=np.float32))
            continue

        non_empty += 1
        ys, xs = np.where(fg > 0)
        fg_dil = cv2.dilate(fg, np.ones((3, 3), dtype=np.uint8))
        bg_est = float(np.percentile(cell_gray, 75))
        inv = np.where(fg_dil > 0, np.clip(bg_est - cell_gray.astype(np.float32), 0.0, 255.0), 0.0)
        if inv.max() > 1e-3:
            inv = inv / inv.max() * 255.0

        tight = inv[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
        sc = 20.0 / float(max(tight.shape[0], tight.shape[1], 1))
        nw, nh = max(1, int(round(tight.shape[1] * sc))), max(1, int(round(tight.shape[0] * sc)))
        resized = cv2.resize(tight, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)

        canvas = np.zeros((28, 28), dtype=np.float32)
        ox, oy = (28 - nw) // 2, (28 - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = resized
        ms = float(canvas.sum())
        if ms > 1e-3:
            yy, xx = np.mgrid[:28, :28]
            cx = float((xx * canvas).sum() / ms)
            cy = float((yy * canvas).sum() / ms)
            shift_m = np.float32([[1.0, 0.0, round(13.5 - cx)], [0.0, 1.0, round(13.5 - cy)]])
            canvas = cv2.warpAffine(canvas, shift_m, (28, 28), flags=cv2.INTER_LINEAR, borderValue=0.0)
        crops.append(np.clip(canvas, 0, 255).astype(np.uint8).astype(np.float32) / 255.0)

    return non_empty >= 5, crops


def _predict_handwritten_boxes(
    box_strip: np.ndarray | None,
    ocr_model: DigitOCRNet | None,
) -> tuple[bool, np.ndarray | None]:
    if box_strip is None:
        return False, None
    has_hw, crops = _extract_8_digit_crops(box_strip)
    if not has_hw or ocr_model is None:
        return has_hw, None
    with torch.no_grad():
        x = torch.from_numpy(np.stack(crops)[:, None, :, :])
        log_probs = torch.log_softmax(ocr_model(x), dim=1).numpy()
    return True, log_probs


# ==================== 4. TÁCH XẤP PDF CẢ LỚP & NHẬP ZIP / THƯ MỤC ====================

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


def _match_ocr_against_roster(
    log_probs: np.ndarray,
    roster: set[str],
) -> tuple[str | None, float, bool]:
    """Khớp log-xác suất 8 chữ số với danh sách lớp đã biết, từ chối ép khớp khi lệch chữ số tự tin cao."""
    probs = np.exp(log_probs)
    ocr_str = "".join(str(int(np.argmax(probs[c]))) for c in range(8))
    if not roster:
        return None, 0.0, False

    ll_ocr = float(sum(log_probs[c, int(ocr_str[c])] for c in range(8)))
    scored = sorted(
        ((float(sum(log_probs[c, int(m[c])] for c in range(8))), m) for m in roster),
        reverse=True,
    )
    best_ll, best_m = scored[0]
    sec_ll = scored[1][0] if len(scored) > 1 else -1e9
    margin = best_ll - sec_ll
    ocr_penalty = ll_ocr - best_ll
    ham = sum(a != b for a, b in zip(ocr_str, best_m))
    min_col_p = min(float(probs[c, int(best_m[c])]) for c in range(8))
    mean_p = float(np.mean([probs[c, int(best_m[c])] for c in range(8)]))

    if ham <= 2 and margin >= 3.0 and ocr_penalty <= 4.0 and min_col_p >= 0.04 and mean_p >= 0.70:
        auto_ok = (ham == 0 and mean_p >= 0.70) or (ham <= 2 and margin >= 3.5 and mean_p >= 0.72)
        return best_m, mean_p, auto_ok
    return None, 0.0, False


def analyze_batch_pdfs(
    pdf_paths: list[Path],
    cfg: Config,
    progress_cb: Callable[[int, int, str], None] | None = None,
    known_mssvs: set[str] | list[str] | None = None,
    weights_dir: Path | str = "weights",
) -> list[BatchPageItem]:
    page_counts = []
    for p in pdf_paths:
        with pymupdf.open(str(p)) as doc:
            page_counts.append(len(doc))
    total_pages = max(sum(page_counts), 1)
    ocr_model = _load_digit_ocr(str(Path(weights_dir)))

    pass1_records: list[dict] = []
    roster: set[str] = {str(m).strip() for m in (known_mssvs or ()) if re.fullmatch(r"\d{8}", str(m).strip())}
    done = 0

    # Vòng 1: Lọc trang trắng / không phải phiếu thi / phiếu bỏ trống + đọc ô tô & ô chữ viết tay
    for file_idx, pdf_path in enumerate(pdf_paths):
        pages_gray = render_pdf_gray(pdf_path, dpi=cfg.page.render_dpi, prefer_pdftoppm=False)
        for p_idx, gray in enumerate(pages_gray):
            done += 1
            if progress_cb is not None:
                progress_cb(done, total_pages, f"Đang đọc trang {p_idx + 1}/{len(pages_gray)} ({pdf_path.name})")

            base_meta = {
                "item_id": f"f{file_idx}_p{p_idx}",
                "source_pdf": str(pdf_path.resolve()),
                "source_name": pdf_path.name,
                "page_index": p_idx,
            }

            if is_blank_page(gray):
                pass1_records.append(
                    {
                        **base_meta,
                        "sheet_type": "trang_trang",
                        "skip": True,
                        "read_res": MssvReadResult(None, "", 0.0, False, True, False, ["Trang trắng (tự động bỏ qua)"], []),
                        "log_probs": None,
                        "has_hw": False,
                        "preview_b64": encode_overview_strip_b64(None, gray),
                    }
                )
                continue

            aligned = align_page(gray, cfg.page)
            if aligned is None:
                rot_gray = cv2.rotate(gray, cv2.ROTATE_180)
                rot_aligned = align_page(rot_gray, cfg.page)
                if rot_aligned is not None:
                    gray = rot_gray
                    aligned = rot_aligned

            if aligned is not None:
                sheet_t = detect_sheet_type(aligned, cfg.sheet)
                read_res, box_strip = _read_mssv_and_strip_from_aligned(aligned, cfg.sheet)
            else:
                read_res, box_strip = read_mssv_from_raw_page(gray, cfg.sheet)
                if not read_res.has_grid:
                    pass1_records.append(
                        {
                            **base_meta,
                            "sheet_type": "khong_phai_phieu_thi",
                            "skip": True,
                            "read_res": MssvReadResult(
                                None, "", 0.0, False, True, False,
                                ["Không phải phiếu thi — đề thi / giấy nháp (tự động bỏ qua)"], [],
                            ),
                            "log_probs": None,
                            "has_hw": False,
                            "preview_b64": encode_overview_strip_b64(None, gray),
                        }
                    )
                    continue
                sheet_t = "mat_goc"

            if read_res.mssv is not None and not read_res.needs_review:
                has_hw, log_probs = False, None
            else:
                has_hw, log_probs = _predict_handwritten_boxes(box_strip, ocr_model)
            preview_b64 = encode_overview_strip_b64(aligned, gray)

            if read_res.blank_grid and is_unused_exam_sheet(aligned, sheet_t, cfg, has_hw):
                pass1_records.append(
                    {
                        **base_meta,
                        "sheet_type": "phieu_trong",
                        "skip": True,
                        "read_res": MssvReadResult(
                            None, "", 0.0, True, True, False,
                            ["Phiếu thi trống chưa viết (tự động bỏ qua)"], [],
                        ),
                        "log_probs": None,
                        "has_hw": False,
                        "preview_b64": preview_b64,
                    }
                )
                continue

            if read_res.mssv and read_res.confidence >= 0.70 and not read_res.issues:
                roster.add(read_res.mssv)

            pass1_records.append(
                {
                    **base_meta,
                    "sheet_type": sheet_t,
                    "skip": False,
                    "read_res": read_res,
                    "log_probs": log_probs,
                    "has_hw": has_hw,
                    "preview_b64": preview_b64,
                }
            )

    # Vòng 2: Đối chiếu chéo MSSV với danh sách lớp + ghép trang nối tiếp an toàn
    items: list[BatchPageItem] = []
    prev_valid_mssv: str | None = None
    prev_sheet_type: str | None = None

    for rec in pass1_records:
        read_res: MssvReadResult = rec["read_res"]
        sheet_t: str = rec["sheet_type"]
        log_probs: np.ndarray | None = rec["log_probs"]
        has_hw: bool = rec["has_hw"]

        if rec["skip"]:
            if sheet_t == "khong_phai_phieu_thi":
                prev_valid_mssv = None
                prev_sheet_type = None
            items.append(
                BatchPageItem(
                    item_id=rec["item_id"],
                    source_pdf=rec["source_pdf"],
                    source_name=rec["source_name"],
                    page_index=rec["page_index"],
                    sheet_type=sheet_t,
                    detected_mssv=None,
                    raw_digits="",
                    assigned_mssv="",
                    confidence=0.0,
                    has_grid=read_res.has_grid,
                    inherited_from_prev=False,
                    needs_review=False,
                    issues=list(read_res.issues),
                    preview_b64=rec["preview_b64"],
                    skip=True,
                )
            )
            continue

        assigned = read_res.mssv or ""
        conf = read_res.confidence
        inherited = False
        issues = list(read_res.issues)
        needs_rev = read_res.needs_review

        if read_res.mssv:
            # Trường hợp A: đã đọc đủ 8 số tô tròn; nếu có cờ nhẹ, dùng ô viết tay hoặc roster để xác minh chéo
            if needs_rev and log_probs is not None:
                probs = np.exp(log_probs)
                ocr_str = "".join(str(int(np.argmax(probs[c]))) for c in range(8))
                if ocr_str == read_res.mssv and min(probs[c, int(ocr_str[c])] for c in range(8)) >= 0.45:
                    needs_rev = False
                    conf = max(conf, 0.85)
                    issues = []
                elif read_res.mssv in roster:
                    agree = all(
                        read_res.col_confidences[c] >= 0.55 or probs[c, int(read_res.mssv[c])] >= 0.65
                        for c in range(8)
                    )
                    if agree:
                        needs_rev = False
                        conf = max(conf, 0.85)
                        issues = []
            prev_valid_mssv = read_res.mssv
            prev_sheet_type = sheet_t
        elif not read_res.blank_grid and "?" in read_res.raw_digits:
            # Trường hợp B: thiếu 1-4 cột tô tròn -> thử điền từ chữ viết tay + đối chiếu roster
            if log_probs is not None:
                probs = np.exp(log_probs)
                filled = "".join(
                    str(int(np.argmax(probs[c]))) if ch == "?" else ch
                    for c, ch in enumerate(read_res.raw_digits)
                )
                assigned = filled
                matched, m_conf, auto_ok = _match_ocr_against_roster(log_probs, roster)
                if matched and all(ch == "?" or ch == matched[c] for c, ch in enumerate(read_res.raw_digits)):
                    assigned = matched
                    conf = round(m_conf, 3)
                    if auto_ok:
                        needs_rev = False
                        issues = []
                    else:
                        needs_rev = True
                        issues = [f"Bổ sung cột tô thiếu từ chữ số viết tay ({matched}) — vui lòng lướt kiểm tra"]
                else:
                    needs_rev = True
            else:
                assigned = read_res.raw_digits
                needs_rev = True
            prev_valid_mssv = assigned if (not needs_rev and re.fullmatch(r"\d{8}", assigned)) else None
            prev_sheet_type = sheet_t if prev_valid_mssv else None
        elif read_res.blank_grid and has_hw and log_probs is not None:
            # Trường hợp C: không tô ô tròn nhưng có viết MSSV vào 8 ô phía trên
            probs = np.exp(log_probs)
            ocr_str = "".join(str(int(np.argmax(probs[c]))) for c in range(8))
            min_p = float(min(probs[c, int(np.argmax(probs[c]))] for c in range(8)))
            mean_p = float(np.mean([probs[c, int(np.argmax(probs[c]))] for c in range(8)]))

            matched, m_conf, auto_ok = _match_ocr_against_roster(log_probs, roster)
            if matched is not None:
                assigned = matched
                conf = round(m_conf, 3)
                needs_rev = not auto_ok
                issues = [] if auto_ok else [f"Đọc từ ô số viết tay (khớp danh sách lớp: {matched}) — vui lòng kiểm tra"]
            else:
                assigned = ocr_str
                conf = round(min_p, 3)
                auto_ok = (min_p >= 0.85 and mean_p >= 0.94)
                needs_rev = not auto_ok
                issues = [] if auto_ok else ["Đọc từ ô số viết tay (chưa tô ô tròn) — vui lòng kiểm tra lại"]

            if not needs_rev and re.fullmatch(r"\d{8}", assigned):
                prev_valid_mssv = assigned
                prev_sheet_type = sheet_t
            else:
                prev_valid_mssv = None
                prev_sheet_type = None
        else:
            # Trường hợp D: bỏ trống cả ô tô lẫn ô viết tay
            if sheet_t in ("tracnghiem", "gop"):
                prev_valid_mssv = None
                prev_sheet_type = None
                needs_rev = True
                issues = ["Tờ đầu bỏ trống cả ô tô lẫn ô viết tay MSSV — vui lòng nhập theo ảnh"]
            elif prev_valid_mssv:
                assigned = prev_valid_mssv
                inherited = True
                if prev_sheet_type in ("tracnghiem", "gop"):
                    conf = 0.85
                    needs_rev = False
                    issues = []
                else:
                    needs_rev = True
                    issues = [f"Tờ tự luận nối tiếp không ghi MSSV (tự ghép theo tờ trước: {prev_valid_mssv})"]
                prev_sheet_type = sheet_t
            else:
                prev_valid_mssv = None
                prev_sheet_type = None
                needs_rev = True

        items.append(
            BatchPageItem(
                item_id=rec["item_id"],
                source_pdf=rec["source_pdf"],
                source_name=rec["source_name"],
                page_index=rec["page_index"],
                sheet_type=sheet_t,
                detected_mssv=read_res.mssv,
                raw_digits=read_res.raw_digits,
                assigned_mssv=assigned,
                confidence=conf,
                has_grid=read_res.has_grid,
                inherited_from_prev=inherited,
                needs_review=needs_rev,
                issues=issues,
                preview_b64=rec["preview_b64"],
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
