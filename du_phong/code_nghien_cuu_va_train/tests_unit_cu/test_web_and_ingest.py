from __future__ import annotations

from pathlib import Path
import json
import zipfile

import cv2
import pymupdf as fitz
import numpy as np

from thiho.config import load_config
from thiho.ingest import analyze_batch_pdfs, commit_batch_pages, import_archive_to_class, read_mssv_from_aligned
from thiho.web.app import create_app
from thiho.web.workspace import WorkspaceManager


def _make_synthetic_aligned_sheet(mssv: str | None) -> np.ndarray:
    """Tạo trang đã căn phẳng (1440x2106 ở 200 dpi) có bảng 8x10 ô tô tròn MSSV."""
    cfg = load_config()
    small = np.full((cfg.sheet.detect_width, cfg.sheet.detect_height), 250, dtype=np.uint8).T.copy()
    # small shape: (1580, 1080)
    gx0, gy0 = 665, 225
    cw, ch = 30, 22
    gw, gh = 8 * cw, 10 * ch

    # Vẽ khung bảng 8 cột x 10 hàng đậm rõ
    for c in range(9):
        x = gx0 + c * cw
        cv2.line(small, (x, gy0), (x, gy0 + gh), 30, 2)
    for r in range(11):
        y = gy0 + r * ch
        cv2.line(small, (gx0, y), (gx0 + gw, y), 30, 2)

    for c in range(8):
        target_r = int(mssv[c]) if (mssv and len(mssv) == 8 and mssv[c].isdigit()) else -1
        for r in range(10):
            cx = gx0 + c * cw + cw // 2
            cy = gy0 + r * ch + ch // 2
            cv2.circle(small, (cx, cy), 7, 80, 1)
            if r == target_r:
                cv2.circle(small, (cx, cy), 7, 25, -1)

    aligned = cv2.resize(
        small,
        (cfg.page.aligned_width, cfg.page.aligned_height),
        interpolation=cv2.INTER_LINEAR,
    )
    return aligned


def _make_full_raw_page_with_corners(mssv: str | None, add_mcq_circles: bool = False) -> np.ndarray:
    """Tạo trang quét đầy đủ có 4 góc đen để align_page căn chỉnh được."""
    cfg = load_config()
    page = _make_synthetic_aligned_sheet(mssv)
    pad = int(round(cfg.page.pad))
    fw = int(round(cfg.page.fw))
    fh = int(round(cfg.page.fh))

    # Vẽ 4 ô góc đen đúng kích thước chuẩn 200 dpi (w~32, h~24)
    corners = [
        (pad, pad),
        (pad + fw, pad),
        (pad, pad + fh),
        (pad + fw, pad + fh),
    ]
    for cx, cy in corners:
        cv2.rectangle(page, (cx - 15, cy - 11), (cx + 15, cy + 11), 10, -1)

    if add_mcq_circles:
        # Vẽ >300 vòng tròn ở vùng trắc nghiệm để detect_sheet_type nhận diện 'tracnghiem'
        scale_x = cfg.page.aligned_width / float(cfg.sheet.detect_width)
        scale_y = cfg.page.aligned_height / float(cfg.sheet.detect_height)
        for row in range(22):
            for col in range(16):
                cx = int((100 + col * 50) * scale_x)
                cy = int((620 + row * 36) * scale_y)
                cv2.circle(page, (cx, cy), int(8 * scale_x), 40, 2)
    return page


def _save_pages_as_pdf(pages: list[np.ndarray], out_pdf: Path) -> None:
    doc = fitz.open()
    for pg in pages:
        ok, buf = cv2.imencode(".png", pg)
        assert ok
        img_doc = fitz.open(stream=buf.tobytes(), filetype="png")
        rect = img_doc[0].rect
        pdf_bytes = img_doc.convert_to_pdf()
        img_doc.close()
        p_pdf = fitz.open("pdf", pdf_bytes)
        page = doc.new_page(width=rect.width, height=rect.height)
        page.show_pdf_page(rect, p_pdf, 0)
        p_pdf.close()
    doc.save(str(out_pdf))
    doc.close()


def test_mssv_reader_shaded_and_blank() -> None:
    cfg = load_config()
    al_ok = _make_synthetic_aligned_sheet("24020607")
    res_ok = read_mssv_from_aligned(al_ok, cfg.sheet)
    assert res_ok.has_grid is True
    assert res_ok.blank_grid is False
    assert res_ok.mssv == "24020607"
    assert res_ok.confidence > 0.7

    al_blank = _make_synthetic_aligned_sheet(None)
    res_blank = read_mssv_from_aligned(al_blank, cfg.sheet)
    assert res_blank.has_grid is True
    assert res_blank.blank_grid is True
    assert res_blank.mssv is None


def test_batch_pdf_split_continuation_and_zip_import(tmp_path: Path) -> None:
    cfg = load_config()
    # Tạo 1 file PDF tổng gồm 4 trang:
    # - Trang 0: Trắc nghiệm của SV 24020607 (có tô MSSV)
    # - Trang 1: Tự luận nối tiếp của SV 24020607 (bỏ trống ô tô -> phải tự kế thừa 24020607!)
    # - Trang 2: Trắc nghiệm của SV mới quên tô MSSV -> KHÔNG được kế thừa 24020607!
    # - Trang 3: Tự luận của SV 24020546 (có tô MSSV)
    p0 = _make_full_raw_page_with_corners("24020607", add_mcq_circles=True)
    p1 = _make_full_raw_page_with_corners(None, add_mcq_circles=False)
    p2 = _make_full_raw_page_with_corners(None, add_mcq_circles=True)
    p3 = _make_full_raw_page_with_corners("24020546", add_mcq_circles=False)

    batch_pdf = tmp_path / "ca_lop_giuaki.pdf"
    _save_pages_as_pdf([p0, p1, p2, p3], batch_pdf)

    items = analyze_batch_pdfs([batch_pdf], cfg)
    assert len(items) == 4
    assert items[0].assigned_mssv == "24020607"
    assert items[1].assigned_mssv == "24020607" and items[1].inherited_from_prev is True
    assert items[2].assigned_mssv == "" and items[2].needs_review is True
    assert items[3].assigned_mssv == "24020546"

    # Người duyệt điền MSSV cho trang 2 quên tô rồi bấm Commit
    mappings = [it.to_dict() for it in items]
    mappings[2]["assigned_mssv"] = "23021766"

    class_exams_dir = tmp_path / "cls_exams"
    res = commit_batch_pages(
        class_dir=class_exams_dir,
        session_name="giuaki",
        page_mappings=mappings,
        student_names={"24020607": "HoangTuanPhuc"},
    )
    assert res["students_written"] == 3
    assert res["pages_written"] == 4
    with fitz.open(str(class_exams_dir / "24020607_HoangTuanPhuc" / "giuaki.pdf")) as d_607:
        assert len(d_607) == 2

    # Kiểm tra thêm nhập file ZIP cấu trúc <dot>/<MSSV>.pdf
    zip_p = tmp_path / "buoi2.zip"
    with zipfile.ZipFile(zip_p, "w") as zf:
        zf.write(batch_pdf, arcname="buoi2/24020607_scan.pdf")
    imp_res = import_archive_to_class(zip_p, class_exams_dir, tmp_path / "_ext")
    assert imp_res["students_imported"] == 1
    assert (class_exams_dir / "24020607_HoangTuanPhuc" / "buoi2.pdf").is_file()


def test_workspace_reviews_and_fastapi_routes(tmp_path: Path) -> None:
    ws = WorkspaceManager(root_dir=tmp_path / "app_data", weights_dir="weights")
    cls = ws.create_class("Lớp Kiểm thử", "AIT2004", "HK1")
    cid = cls["id"]

    # Giả lập kết quả đã chấm để kiểm thử luồng Giảng viên duyệt & xuất CSV Excel
    out_dir = ws.class_path(cid) / "outputs"
    fake_bundle = {
        "generated_at": "2026-12-02 23:00:00",
        "device": "cpu",
        "mode": "full",
        "thresholds": {},
        "students": [
            {
                "student": "24020607_HoangTuanPhuc",
                "mssv": "24020607",
                "num_exams": 3,
                "num_usable_exams": 3,
                "ket_luan": "CÓ THỂ THI HỘ",
                "muc": "Rõ",
                "so_mo_hinh_bao": 3,
                "z_M1": -2.22,
                "z_M2": -2.85,
                "z_M0": -2.47,
                "z_hoten": -4.03,
                "rank_M1": 1,
                "rank_M2": 1,
                "rank_M0": 1,
                "rank_hoten": 1,
                "deviant_M1": "buoi8",
                "deviant_M2": "buoi8",
                "deviant_hoten": "buoi8",
                "notes": ["bài lệch là buoi8"],
                "exams": [],
            }
        ],
    }
    (out_dir / "results_detail.json").write_text(json.dumps(fake_bundle, ensure_ascii=False), encoding="utf-8")

    ws.save_review(cid, "24020607", "confirmed", "Đã đối chiếu chữ ký buổi 8")
    loaded = ws.get_results(cid)
    assert loaded["students"][0]["review"]["decision"] == "confirmed"

    csv_text = ws.export_reviewed_csv_bytes(cid).decode("utf-8-sig")
    assert "Xác nhận nghi vấn" in csv_text
    assert "Đã đối chiếu chữ ký buổi 8" in csv_text

    # Kiểm tra các route chính của FastAPI và gọi trực tiếp endpoint handler (không mở socket trong sandbox)
    app = create_app(workspace_root=tmp_path / "app_data", weights_dir="weights")
    route_map = {
        (m, r.path): r
        for r in app.routes
        if hasattr(r, "endpoint") and hasattr(r, "methods")
        for m in r.methods
    }
    assert ("GET", "/") in route_map
    assert ("GET", "/api/classes") in route_map
    assert ("POST", "/api/classes/{class_id}/batches/upload") in route_map
    assert ("POST", "/api/classes/{class_id}/students/{mssv}/review") in route_map

    home_resp = route_map[("GET", "/")].endpoint()
    assert home_resp.status_code == 200
    assert "ThiHo AI" in home_resp.body.decode("utf-8")

    cls_resp = route_map[("GET", "/api/classes")].endpoint()
    assert any(c["id"] == cid for c in cls_resp["classes"])

    res_resp = route_map[("GET", "/api/classes/{class_id}/results")].endpoint(cid)
    assert res_resp["students"][0]["mssv"] == "24020607"
    assert res_resp["students"][0]["review"]["decision"] == "confirmed"

    csv_resp = route_map[("GET", "/api/classes/{class_id}/export/csv")].endpoint(cid)
    assert csv_resp.status_code == 200
    assert "24020607" in csv_resp.body.decode("utf-8-sig")
