"""Bộ kiểm thử toàn diện cho 7 module cốt lõi và ứng dụng Web của sản phẩm ThiHo."""

from __future__ import annotations

import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
import pymupdf as fitz
import pytest
import torch

from thiho.config import Config, load_config
from thiho.essay_engine import (
    LEVEL_CLEAR,
    LEVEL_REVIEW,
    VERDICT_CLEAN,
    VERDICT_FLAGGED,
    ClassDecision,
    FeatureESVM,
    LoadedWeights,
    ModelRouter,
    SetResult,
    WriterNet,
    build_cohort,
    bw_batch_to_tensor,
    combine_verdicts,
    compute_class_decision,
    encode_vlad,
    extract_windows,
    fit_vlad_centers,
    ink_cell_mask,
    make_fold4_split,
    sample_exam_tokens,
    score_set,
)
from thiho.header_engine import HeaderClassResult, HeaderSetResult, extract_header_fields, normalize_strip
from thiho.ingest import (
    analyze_batch_pdfs,
    commit_batch_pages,
    import_archive_to_class,
    is_blank_page,
    read_mssv_from_aligned,
)
from thiho.preprocess import (
    STATUS_LOW_TEXT,
    STATUS_TESTABLE,
    UNALIGNED_NOTE,
    Exam,
    ExamRef,
    align_page,
    binarize_and_count_strokes,
    crop_unaligned_page,
    find_corner_markers,
)
from thiho.web.app import create_app
from thiho.web.workspace import WorkspaceManager


# ==================== 1. KIỂM THỬ TIỀN XỬ LÝ & NHÁNH TỰ LUẬN ====================

def _make_synthetic_page(corners_to_draw: tuple[str, ...] = ("TL", "TR", "BL", "BR")) -> np.ndarray:
    cfg = Config()
    h, w = cfg.page.aligned_height, cfg.page.aligned_width
    img = np.full((h, w), 255, dtype=np.uint8)
    targets = {"TL": (53, 53), "TR": (1386, 53), "BL": (53, 2053), "BR": (1386, 2053)}
    box_w, box_h = 32, 28
    for name in corners_to_draw:
        tx, ty = targets[name]
        x0, y0 = int(round(tx + 12 - box_w / 2)), int(round(ty + 15 - box_h / 2))
        img[y0 : y0 + box_h, x0 : x0 + box_w] = 0
    return img


def test_align_four_and_three_corners_and_bad_geometry() -> None:
    cfg = Config()
    targets = {"TL": (53.0, 53.0), "TR": (1386.0, 53.0), "BL": (53.0, 2053.0), "BR": (1386.0, 2053.0)}

    aligned4 = align_page(_make_synthetic_page(("TL", "TR", "BL", "BR")), cfg.page)
    assert aligned4 is not None and aligned4.shape == (2106, 1439)
    found4 = find_corner_markers(aligned4, cfg.page)
    for k, (tx, ty) in targets.items():
        assert abs(found4[k][0] - tx) <= 2.0 and abs(found4[k][1] - ty) <= 2.0

    aligned3 = align_page(_make_synthetic_page(("TL", "TR", "BL")), cfg.page)
    assert aligned3 is not None

    bad = np.full((1000, 1400), 255, dtype=np.uint8)
    for cx, cy in ((100, 80), (1300, 80), (100, 920), (1300, 920)):
        bad[cy - 12 : cy + 12, cx - 15 : cx + 15] = 0
    assert align_page(bad, cfg.page) is None


def test_crop_unaligned_and_binarize() -> None:
    cfg = Config()
    tall = np.full((2200, 1600), 200, dtype=np.uint8)
    work_tall, note_tall = crop_unaligned_page(tall, cfg)
    assert note_tall == UNALIGNED_NOTE and work_tall.shape[1] == 1700

    img = np.full((300, 600), 240, dtype=np.uint8)
    img[100:102, 190:580] = 30
    for idx in range(3):
        x0 = 230 + idx * 50
        img[150:156, x0 : x0 + 6] = 190
    for idx in range(2):
        x0 = 230 + idx * 50
        img[210:214, x0 : x0 + 4] = 190

    bw, strokes = binarize_and_count_strokes(img, cfg.binarize, is_cvl=False)
    assert strokes == 3
    assert int(np.count_nonzero(bw[99:103, 50:350])) == 0


def test_windows_vlad_and_esvm() -> None:
    cfg = Config()
    assert len(extract_windows(np.zeros((300, 500), dtype=np.uint8), cfg.features)) == 4
    assert len(extract_windows(np.full((300, 500), 255, dtype=np.uint8), cfg.features)) == 8

    win = np.zeros((224, 224), dtype=np.uint8)
    win[0, :10] = 255
    win[0, 16:25] = 255
    assert list(ink_cell_mask(win, cfg.features)) == [0]

    wins = [np.full((224, 224), 255, dtype=np.uint8) for _ in range(20)]
    rng = np.random.default_rng(123)
    raw_tokens = rng.standard_normal((20, 196, 32)).astype(np.float32)
    tokens_list = [sample_exam_tokens(wins[:5], raw_tokens[:5], seed=i, cfg=cfg) for i in range(6)]
    centers = fit_vlad_centers(tokens_list, np.arange(6), cfg.features)
    v = encode_vlad(tokens_list[0], centers)
    assert v.shape == (32 * 32,) and abs(float(np.linalg.norm(v)) - 1.0) < 1e-5


def _dummy_exams(n_students: int = 5) -> list[Exam]:
    exams: list[Exam] = []
    seed = 0
    for s_idx in range(n_students):
        mssv = f"2402000{s_idx}"
        for sess in ("buoi2", "buoi8", "giuaki"):
            exams.append(
                Exam(
                    ref=ExamRef(f"{mssv}_SV{s_idx}", mssv, sess, (Path(f"{sess}.pdf"),), seed),
                    pages=[np.zeros((224, 224), dtype=np.uint8)],
                    strokes=120,
                    usable=True,
                    preview=None,
                    header=None,
                    sheet_types=["tuluan"],
                    notes=[],
                )
            )
            seed += 1
    return exams


def test_esvm_loo_zscore_and_routing() -> None:
    cfg = Config()
    exams = _dummy_exams(5)
    pool = np.arange(len(exams))
    sv0 = exams[0].ref.mssv
    cohort = build_cohort(exams, pool, exam_idx=0, claimed_mssv=sv0)
    assert 0 not in cohort and all(exams[k].ref.mssv != sv0 and exams[k].ref.session != exams[0].ref.session for k in cohort)

    feats = np.random.default_rng(42).standard_normal((len(exams), 64)).astype(np.float32)
    esvm = FeatureESVM(feats, exams, pool, cfg)
    assert abs(esvm.pair_score(0, 1, sv0) - esvm.pair_score(1, 0, sv0)) < 1e-12

    class _MockScorer:
        def __init__(self, exs, mat):
            self.exams, self.mat = exs, mat
        def score(self, i, j, claimed_mssv, feature_mode="vlad_emb", exclude_indices=None):
            return float(self.mat[i, j])

    mat = np.array([[0.0, -8.0, -2.0], [-8.0, 0.0, -9.0], [-2.0, -9.0, 0.0]])
    res3 = score_set(_MockScorer(_dummy_exams(1), mat), [0, 1, 2], "24020000")  # type: ignore[arg-type]
    assert abs(res3.score - (-8.5)) < 1e-9 and res3.deviant_session == "buoi8"

    vals2 = [-12.0, -6.0, -4.0, -6.0, -4.0, -5.0, -5.0, -6.0, -4.0, -5.0, -5.0]
    res_11 = {f"sv{i:02d}": SetResult(v, "buoi8", 0, ("buoi2", "buoi8"), v, []) for i, v in enumerate(vals2)}
    dec = compute_class_decision(res_11, cfg.scoring)
    assert dec.enough_students and dec.flagged == frozenset({"sv00"})

    # Định tuyến tự động không cần file split ngoài nhờ manifest trained_mssvs
    def _mock_w(name: str, model: str, lop_dict: dict, learned: set[str]) -> LoadedWeights:
        return LoadedWeights(name, model, Path(f"{name}.pth"), "0" * 64, None, torch.device("cpu"), {"du_lieu": {"lop": lop_dict}}, frozenset(learned))  # type: ignore[arg-type]

    w_dev = _mock_w("m1_hoc_dev", "M1", {"nua_da_hoc": "dev"}, {"sv_dev"})
    w_test = _mock_w("m1_hoc_test", "M1", {"nua_da_hoc": "test"}, {"sv_test"})
    router_auto = ModelRouter("M1", [w_dev, w_test], half_split=None)
    assert router_auto.select_weight("sv_dev").name == "m1_hoc_test"
    assert router_auto.select_weight("sv_test").name == "m1_hoc_dev"
    assert router_auto.select_weight("sv_new").name == "m1_hoc_dev"

    w_leaked = _mock_w("m1_hoc_test", "M1", {"nua_da_hoc": "test"}, {"sv_dev"})
    with pytest.raises(AssertionError):
        ModelRouter("M1", [w_dev, w_leaked], half_split=None).select_weight("sv_dev")

    fold_map = make_fold4_split(["23020761", "22027538", "23020896", "23020419"])
    assert len(fold_map) == 4


def test_gpu_forward_and_header_branch() -> None:
    if torch.cuda.is_available():
        cfg = Config()
        device = torch.device("cuda")
        net = WriterNet(pretrained=False).to(device)
        x = bw_batch_to_tensor(np.zeros((2, 224, 224), dtype=np.uint8), cfg.features.imagenet_mean, cfg.features.imagenet_std, device)
        emb, tok = net.forward_with_tokens(x)
        assert tok.shape == (2, 196, 384) and emb.shape == (2, 512)

    hdr = np.full((220, 600), 245, dtype=np.uint8)
    for y in (64, 106, 149, 191):
        hdr[y : y + 2, 10:590] = 40
    cv2.putText(hdr, "Nguyen Van An", (30, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 20, 2)
    cv2.putText(hdr, "12/05/2006", (30, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 20, 2)
    hdr[86:90, 25:210] = 10

    hf = extract_header_fields(hdr)
    assert "name" in hf.fields and "dob" not in hf.fields and "sig" not in hf.fields
    assert normalize_strip(hf.fields["name"]).shape == (96, 256)

    students = [("sv1_A", "sv1", 3, 3, []), ("sv2_B", "sv2", 2, 0, [])]
    statuses = {"sv1": STATUS_TESTABLE, "sv2": STATUS_LOW_TEXT}
    sr = SetResult(-5.0, "buoi2", 0, ("buoi2", "giuaki"), -5.0, [])
    dec_m1 = ClassDecision(True, -5.0, 1.0, -7.0, {"sv1": -0.5}, {"sv1": 1}, frozenset())
    h_dec = ClassDecision(True, 0.0, 1.0, -2.0, {"sv1": -2.6, "sv2": -2.4}, {"sv1": 1, "sv2": 2}, frozenset({"sv1", "sv2"}))
    h_res_obj = HeaderClassResult(
        {"sv1": HeaderSetResult(-2.6, "buoi8", ("buoi2", "buoi8"), -2.6, []), "sv2": HeaderSetResult(-2.4, "giuaki", ("buoi2", "giuaki"), -2.4, [])},
        h_dec,
        {},
    )
    verdicts = combine_verdicts(students, statuses, {"M1": dec_m1}, {"M1": {"sv1": sr}}, {"M1": {}}, header_class_res=h_res_obj)
    by_sv = {v.mssv: v for v in verdicts}
    assert by_sv["sv1"].ket_luan == VERDICT_FLAGGED and by_sv["sv1"].muc == LEVEL_REVIEW
    assert by_sv["sv2"].ket_luan == VERDICT_FLAGGED and by_sv["sv2"].z_hoten == -2.4


# ==================== 2. KIỂM THỬ TÁCH PDF THEO MSSV & ỨNG DỤNG WEB ====================

def _make_synthetic_aligned_sheet(mssv: str | None) -> np.ndarray:
    cfg = load_config()
    small = np.full((cfg.sheet.detect_width, cfg.sheet.detect_height), 250, dtype=np.uint8).T.copy()
    gx0, gy0, cw, ch = 665, 225, 30, 22
    gw, gh = 8 * cw, 10 * ch
    for c in range(9):
        cv2.line(small, (gx0 + c * cw, gy0), (gx0 + c * cw, gy0 + gh), 30, 2)
    for r in range(11):
        cv2.line(small, (gx0, gy0 + r * ch), (gx0 + gw, gy0 + r * ch), 30, 2)
    for c in range(8):
        target_r = int(mssv[c]) if (mssv and len(mssv) == 8 and mssv[c].isdigit()) else -1
        for r in range(10):
            cx, cy = gx0 + c * cw + cw // 2, gy0 + r * ch + ch // 2
            cv2.circle(small, (cx, cy), 7, 80, 1)
            if r == target_r:
                cv2.circle(small, (cx, cy), 7, 25, -1)
    return cv2.resize(small, (cfg.page.aligned_width, cfg.page.aligned_height), interpolation=cv2.INTER_LINEAR)


def _make_full_raw_page_with_corners(
    mssv: str | None,
    add_mcq_circles: bool = False,
    add_handwriting: bool = True,
) -> np.ndarray:
    cfg = load_config()
    page = _make_synthetic_aligned_sheet(mssv)
    pad, fw, fh = int(round(cfg.page.pad)), int(round(cfg.page.fw)), int(round(cfg.page.fh))
    for cx, cy in ((pad, pad), (pad + fw, pad), (pad, pad + fh), (pad + fw, pad + fh)):
        cv2.rectangle(page, (cx - 15, cy - 11), (cx + 15, cy + 11), 10, -1)
    sx = cfg.page.aligned_width / float(cfg.sheet.detect_width)
    sy = cfg.page.aligned_height / float(cfg.sheet.detect_height)
    if add_mcq_circles:
        for row in range(22):
            for col in range(16):
                cx, cy = int((100 + col * 50) * sx), int((620 + row * 36) * sy)
                thick = -1 if (add_handwriting and col == 1 and row < 8) else 2
                cv2.circle(page, (cx, cy), int(8 * sx), 35, thick)
    elif add_handwriting:
        for i in range(24):
            bx = int((260 + (i % 8) * 90) * sx)
            by = int((760 + (i // 8) * 140) * sy)
            cv2.ellipse(page, (bx, by), (int(14 * sx), int(9 * sy)), 15, 0, 270, 35, 3)
    return page


def _save_pages_as_pdf(pages: list[np.ndarray], out_pdf: Path) -> None:
    doc = fitz.open()
    for pg in pages:
        ok, buf = cv2.imencode(".png", pg)
        assert ok
        img_doc = fitz.open(stream=buf.tobytes(), filetype="png")
        rect = img_doc[0].rect
        p_pdf = fitz.open("pdf", img_doc.convert_to_pdf())
        img_doc.close()
        doc.new_page(width=rect.width, height=rect.height).show_pdf_page(rect, p_pdf, 0)
        p_pdf.close()
    doc.save(str(out_pdf))
    doc.close()


def test_mssv_splitter_and_web_product(tmp_path: Path) -> None:
    cfg = load_config()
    assert read_mssv_from_aligned(_make_synthetic_aligned_sheet("24020607"), cfg.sheet).mssv == "24020607"
    assert read_mssv_from_aligned(_make_synthetic_aligned_sheet(None), cfg.sheet).blank_grid is True

    p0 = _make_full_raw_page_with_corners("24020607", add_mcq_circles=True)
    p1 = _make_full_raw_page_with_corners(None, add_mcq_circles=False)
    p2 = _make_full_raw_page_with_corners(None, add_mcq_circles=True)
    p3 = _make_full_raw_page_with_corners("24020546", add_mcq_circles=False)
    batch_pdf = tmp_path / "ca_lop_giuaki.pdf"
    _save_pages_as_pdf([p0, p1, p2, p3], batch_pdf)

    items = analyze_batch_pdfs([batch_pdf], cfg)
    assert items[0].assigned_mssv == "24020607"
    assert items[1].assigned_mssv == "24020607" and items[1].inherited_from_prev is True
    assert items[2].assigned_mssv == "" and items[2].needs_review is True
    assert items[3].assigned_mssv == "24020546"

    mappings = [it.to_dict() for it in items]
    mappings[2]["assigned_mssv"] = "23021766"
    class_exams_dir = tmp_path / "cls_exams"
    res = commit_batch_pages(class_exams_dir, "giuaki", mappings, {"24020607": "HoangTuanPhuc"})
    assert res["students_written"] == 3 and res["pages_written"] == 4

    zip_p = tmp_path / "buoi2.zip"
    with zipfile.ZipFile(zip_p, "w") as zf:
        zf.write(batch_pdf, arcname="buoi2/24020607_scan.pdf")
    assert import_archive_to_class(zip_p, class_exams_dir, tmp_path / "_ext")["students_imported"] == 1

    ws = WorkspaceManager(root_dir=tmp_path / "app_data", weights_dir="weights")
    cid = ws.create_class("Lớp Kiểm thử", "AIT2004", "HK1")["id"]
    fake_bundle = {
        "generated_at": "2026-12-03 01:00:00",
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
    (ws.class_path(cid) / "outputs" / "results_detail.json").write_text(
        json.dumps(fake_bundle, ensure_ascii=False), encoding="utf-8"
    )
    ws.save_review(cid, "24020607", "confirmed", "Đã đối chiếu chữ ký buổi 8")
    csv_text = ws.export_reviewed_csv_bytes(cid).decode("utf-8-sig")
    assert "Xác nhận vi phạm" in csv_text and "Đã đối chiếu chữ ký buổi 8" in csv_text

    app = create_app(workspace_root=tmp_path / "app_data", weights_dir="weights")
    route_map = {(m, r.path): r for r in app.routes if hasattr(r, "endpoint") and hasattr(r, "methods") for m in r.methods}
    assert route_map[("GET", "/")].endpoint().status_code == 200
    assert any(c["id"] == cid for c in route_map[("GET", "/api/classes")].endpoint()["classes"])


def test_blank_nonexam_unused_and_tilted_ocr(tmp_path: Path) -> None:
    cfg = load_config()
    blank = np.full((2200, 1700), 252, dtype=np.uint8)
    blank[2100:, :] = 120  # vệt viền máy quét ở sát mép dưới
    assert is_blank_page(blank) is True

    # Lưới tô MSSV nghiêng 2.5 độ vẫn phải đọc chính xác 8 chữ số
    sheet = _make_synthetic_aligned_sheet("23020896")
    h, w = sheet.shape[:2]
    rot_m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 2.5, 1.0)
    tilted = cv2.warpAffine(sheet, rot_m, (w, h), borderValue=250)
    assert read_mssv_from_aligned(tilted, cfg.sheet).mssv == "23020896"

    # Trang đề thi (text giả lập ở giữa trang, không có góc đen và không có khung MSSV)
    non_exam = np.full((2200, 1700), 250, dtype=np.uint8)
    for y in range(240, 1800, 110):
        cv2.putText(non_exam, f"Cau hoi trac nghiem so {y}", (180, y), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 30, 3)

    p_valid = _make_full_raw_page_with_corners("24020607", add_mcq_circles=False, add_handwriting=True)
    p_unused = _make_full_raw_page_with_corners(None, add_mcq_circles=False, add_handwriting=False)
    p_after_break = _make_full_raw_page_with_corners(None, add_mcq_circles=False, add_handwriting=True)
    pdf_p = tmp_path / "mixed_batch.pdf"
    _save_pages_as_pdf([p_valid, blank, p_unused, non_exam, p_after_break], pdf_p)

    items = analyze_batch_pdfs([pdf_p], cfg)
    assert items[0].assigned_mssv == "24020607" and not items[0].skip
    assert items[1].sheet_type == "trang_trang" and items[1].skip is True and items[1].needs_review is False
    assert items[2].sheet_type == "phieu_trong" and items[2].skip is True and items[2].needs_review is False
    assert items[3].sheet_type == "khong_phai_phieu_thi" and items[3].skip is True and items[3].needs_review is False
    # Sau trang không phải phiếu thi, không tự ghép nối tiếp từ trang trước đó
    assert items[4].inherited_from_prev is False and items[4].assigned_mssv == "" and items[4].needs_review is True
