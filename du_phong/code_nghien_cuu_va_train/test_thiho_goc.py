from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import torch

from thiho.config import Config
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


def _make_synthetic_page(corners_to_draw: tuple[str, ...] = ("TL", "TR", "BL", "BR")) -> np.ndarray:
    cfg = Config()
    # Tạo trang ở đúng kích thước chuẩn 1439x2106 rồi dịch nhẹ để kiểm tra warp
    h, w = cfg.page.aligned_height, cfg.page.aligned_width
    img = np.full((h, w), 255, dtype=np.uint8)
    targets = {
        "TL": (53, 53),
        "TR": (1386, 53),
        "BL": (53, 2053),
        "BR": (1386, 2053),
    }
    # Ô đen cỡ 32x28 (nằm gọn trong [19*S*k, 30*S*k] x [13*S*k, 30*S*k])
    box_w, box_h = 32, 28
    shift_x, shift_y = 12, 15
    for name in corners_to_draw:
        tx, ty = targets[name]
        cx, cy = tx + shift_x, ty + shift_y
        x0 = int(round(cx - box_w / 2))
        y0 = int(round(cy - box_h / 2))
        img[y0 : y0 + box_h, x0 : x0 + box_w] = 0
    return img


def test_align_four_and_three_corners_and_bad_geometry() -> None:
    cfg = Config()
    targets = {
        "TL": (53.0, 53.0),
        "TR": (1386.0, 53.0),
        "BL": (53.0, 2053.0),
        "BR": (1386.0, 2053.0),
    }

    # 4 góc
    page4 = _make_synthetic_page(("TL", "TR", "BL", "BR"))
    aligned4 = align_page(page4, cfg.page)
    assert aligned4 is not None
    assert aligned4.shape == (2106, 1439)
    found4 = find_corner_markers(aligned4, cfg.page)
    assert set(found4) == {"TL", "TR", "BL", "BR"}
    for k, (tx, ty) in targets.items():
        fx, fy = found4[k]
        assert abs(fx - tx) <= 2.0 and abs(fy - ty) <= 2.0

    # Bỏ 1 góc -> căn bằng affine
    page3 = _make_synthetic_page(("TL", "TR", "BL"))
    aligned3 = align_page(page3, cfg.page)
    assert aligned3 is not None
    found3 = find_corner_markers(aligned3, cfg.page)
    for k in ("TL", "TR", "BL"):
        fx, fy = found3[k]
        tx, ty = targets[k]
        assert abs(fx - tx) <= 2.0 and abs(fy - ty) <= 2.0

    # Ô đen giả sai hình học (ngang quá hẹp / sai tỉ lệ dọc-ngang)
    bad = np.full((1000, 1400), 255, dtype=np.uint8)
    for cx, cy in ((100, 80), (1300, 80), (100, 920), (1300, 920)):
        bad[cy - 12 : cy + 12, cx - 15 : cx + 15] = 0
    assert align_page(bad, cfg.page) is None


def test_crop_unaligned_branches() -> None:
    cfg = Config()
    # Ảnh dọc h > 1.2 * w
    tall = np.full((2200, 1600), 200, dtype=np.uint8)
    work_tall, note_tall = crop_unaligned_page(tall, cfg)
    assert note_tall == UNALIGNED_NOTE
    assert work_tall.shape[1] == 1700
    expected_full_h = round(2200 * 1700 / 1600)
    expected_work_h = expected_full_h - int(round(expected_full_h * 0.22))
    assert work_tall.shape[0] == expected_work_h

    # Ảnh ngang / cắt sẵn h <= 1.2 * w
    wide = np.full((900, 1200), 200, dtype=np.uint8)
    work_wide, note_wide = crop_unaligned_page(wide, cfg)
    assert note_wide is None
    assert work_wide.shape[1] == 1387


def test_binarize_removes_lines_and_counts_strokes() -> None:
    cfg = Config()
    img = np.full((300, 600), 240, dtype=np.uint8)
    # Dòng kẻ ngang dài trên toàn chiều ngang sau lề 190
    img[100:102, 190:580] = 30

    # 3 khối 6x6 = 36 px (>= 30 -> tính là nét), đặt sau lề trái 190
    # Dùng mức xám 190 trên nền 240 để viền mờ Gaussian 3x3 (~227.5) không bị nở qua ngưỡng (240 - 18 = 222)
    for idx in range(3):
        x0 = 230 + idx * 50
        img[150:156, x0 : x0 + 6] = 190

    # 2 khối 4x4 = 16 px (>= 12 nhưng < 30 -> giữ trên ảnh nhưng không đếm là nét)
    for idx in range(2):
        x0 = 230 + idx * 50
        img[210:214, x0 : x0 + 4] = 190

    bw, strokes = binarize_and_count_strokes(img, cfg.binarize, is_cvl=False)
    assert strokes == 3
    # Vùng dòng kẻ ngang đã bị xoá
    assert int(np.count_nonzero(bw[99:103, 50:350])) == 0


def test_windows_candidates_blank_fallback_and_cell_mask() -> None:
    cfg = Config()
    # Kiểm tra toạ độ ứng viên trên ảnh 300x500 bằng cách đánh dấu từng góc
    blank = np.zeros((300, 500), dtype=np.uint8)
    wins_blank = extract_windows(blank, cfg.features)
    assert len(wins_blank) == 4

    full_ink = np.full((300, 500), 255, dtype=np.uint8)
    wins_all = extract_windows(full_ink, cfg.features)
    # y in {0, 76}, x in {0, 112, 224, 276} -> 2 * 4 = 8 cửa sổ
    assert len(wins_all) == 8

    # Mặt nạ ô 16x16: ô (0,0) có đúng 10 điểm mực -> giữ; ô (0,1) có 9 điểm mực -> bỏ
    win = np.zeros((224, 224), dtype=np.uint8)
    win[0, :10] = 255
    win[0, 16 : 16 + 9] = 255
    kept = ink_cell_mask(win, cfg.features)
    assert list(kept) == [0]


def test_extract_token_sampling_and_vlad() -> None:
    cfg = Config()
    wins = [np.full((224, 224), 255, dtype=np.uint8) for _ in range(100)]
    rng = np.random.default_rng(123)
    raw_tokens = rng.standard_normal((100, 196, 32)).astype(np.float32)

    t1 = sample_exam_tokens(wins, raw_tokens, seed=7, cfg=cfg)
    t2 = sample_exam_tokens(wins, raw_tokens, seed=7, cfg=cfg)
    assert np.array_equal(t1, t2)
    assert len(t1) <= 2000
    norms = np.linalg.norm(t1, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)

    # VLAD: 32 * C chiều, chuẩn L2 = 1
    tokens_list = [sample_exam_tokens(wins[:5], raw_tokens[:5], seed=i, cfg=cfg) for i in range(6)]
    centers = fit_vlad_centers(tokens_list, np.arange(6), cfg.features)
    assert centers.shape == (32, 32)
    v = encode_vlad(tokens_list[0], centers)
    assert v.shape == (32 * 32,)
    assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-5


def _dummy_exams(n_students: int = 5) -> list[Exam]:
    sessions = ("buoi2", "buoi8", "giuaki")
    exams: list[Exam] = []
    seed = 0
    for s_idx in range(n_students):
        mssv = f"2402000{s_idx}"
        student = f"{mssv}_SV{s_idx}"
        for sess in sessions:
            ref = ExamRef(student=student, mssv=mssv, session=sess, files=(Path(f"{sess}.pdf"),), seed=seed)
            exams.append(
                Exam(
                    ref=ref,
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


def test_esvm_symmetry_and_cohort_exclusions() -> None:
    cfg = Config()
    exams = _dummy_exams(5)
    pool = np.arange(len(exams))

    sv0 = exams[0].ref.mssv
    cohort = build_cohort(exams, pool, exam_idx=0, claimed_mssv=sv0)
    assert 0 not in cohort
    for k in cohort:
        assert exams[k].ref.mssv != sv0
        assert exams[k].ref.session != exams[0].ref.session

    rng = np.random.default_rng(42)
    feats = rng.standard_normal((len(exams), 64)).astype(np.float32)
    esvm = FeatureESVM(feats, exams, pool, cfg)
    s_ij = esvm.pair_score(0, 1, sv0)
    s_ji = esvm.pair_score(1, 0, sv0)
    assert abs(s_ij - s_ji) < 1e-12


class _MockScorer:
    def __init__(self, exams: list[Exam], mat: np.ndarray) -> None:
        self.exams = exams
        self.mat = mat

    def score(self, i: int, j: int, claimed_mssv: str, feature_mode: str = "vlad_emb", exclude_indices=None) -> float:
        return float(self.mat[i, j])


def test_set_score_loo_and_two_exams() -> None:
    exams = _dummy_exams(1)  # 3 bài: 0=buoi2, 1=buoi8, 2=giuaki
    mat = np.array(
        [
            [0.0, -8.0, -2.0],
            [-8.0, 0.0, -9.0],
            [-2.0, -9.0, 0.0],
        ]
    )
    scorer = _MockScorer(exams, mat)  # type: ignore[arg-type]
    # LOO: bài 0 = (-8 + -2)/2 = -5.0; bài 1 = (-8 + -9)/2 = -8.5; bài 2 = (-2 + -9)/2 = -5.5
    res3 = score_set(scorer, [0, 1, 2], "24020000")  # type: ignore[arg-type]
    assert abs(res3.score - (-8.5)) < 1e-9
    assert res3.deviant_session == "buoi8"
    assert res3.lowest_pair == ("buoi8", "giuaki")

    # Bộ 2 bài: điểm bộ = điểm cặp
    res2 = score_set(scorer, [0, 2], "24020000")  # type: ignore[arg-type]
    assert abs(res2.score - (-2.0)) < 1e-9


def test_decision_z_and_small_class() -> None:
    cfg = Config()
    # Dưới 10 sinh viên -> không kết luận
    small_res = {
        f"sv{i}": SetResult(-5.0 - i, "buoi8", 0, ("buoi2", "buoi8"), -5.0, [])
        for i in range(9)
    }
    dec_small = compute_class_decision(small_res, cfg.scoring)
    assert not dec_small.enough_students
    assert dec_small.tau is None

    # 11 sinh viên tính tay: điểm [-10, -5, -4, -5, -6, -5, -4, -6, -5, -5, -5]
    vals = [-10.0, -5.0, -4.0, -5.0, -6.0, -5.0, -4.0, -6.0, -5.0, -5.0, -5.0]
    res_11 = {
        f"sv{i:02d}": SetResult(v, "buoi8", 0, ("buoi2", "buoi8"), v, [])
        for i, v in enumerate(vals)
    }
    # Thêm độ lệch nhẹ để MAD > 0: [-12, -6, -4, -6, -4, -5, -5, -6, -4, -5, -5] -> med = -5, |x-med| = [7,1,1,1,1,0,0,1,1,0,0] -> med_abs = 1.0
    vals2 = [-12.0, -6.0, -4.0, -6.0, -4.0, -5.0, -5.0, -6.0, -4.0, -5.0, -5.0]
    res_11 = {
        f"sv{i:02d}": SetResult(v, "buoi8", 0, ("buoi2", "buoi8"), v, [])
        for i, v in enumerate(vals2)
    }
    dec = compute_class_decision(res_11, cfg.scoring)
    assert dec.enough_students
    assert abs((dec.median or 0.0) - (-5.0)) < 1e-9
    assert abs((dec.mad or 0.0) - 1.4826) < 1e-9
    assert abs((dec.tau or 0.0) - (-5.0 - 2.0 * 1.4826)) < 1e-9
    assert dec.flagged == frozenset({"sv00"})


def test_consensus_rules_and_missing_m2() -> None:
    students = [
        ("sv1_A", "sv1", 3, 3, []),
        ("sv2_B", "sv2", 3, 3, []),
        ("sv3_C", "sv3", 3, 3, []),
    ]
    statuses = {s: STATUS_TESTABLE for _, s, *_ in students}
    dummy_sr = SetResult(-5.0, "buoi2", 0, ("buoi2", "giuaki"), -5.0, [])
    res_map = {"sv1": dummy_sr, "sv2": dummy_sr, "sv3": dummy_sr}

    dec_m1 = ClassDecision(
        enough_students=True,
        median=-5.0,
        mad=1.0,
        tau=-7.0,
        z_by_sv={"sv1": -2.5, "sv2": -2.5, "sv3": -1.9},
        rank_by_sv={"sv1": 1, "sv2": 2, "sv3": 3},
        flagged=frozenset({"sv1", "sv2"}),
    )
    dec_m2 = ClassDecision(
        enough_students=True,
        median=-5.0,
        mad=1.0,
        tau=-7.0,
        z_by_sv={"sv1": -2.1, "sv2": -1.0, "sv3": -1.9},
        rank_by_sv={"sv1": 1, "sv2": 3, "sv3": 2},
        flagged=frozenset({"sv1"}),
    )
    # z_M0 rất thấp (-5.0) cho sv3 cũng không được làm đổi kết luận
    dec_m0 = ClassDecision(
        enough_students=True,
        median=-5.0,
        mad=1.0,
        tau=-7.0,
        z_by_sv={"sv1": -3.0, "sv2": -1.0, "sv3": -5.0},
        rank_by_sv={"sv3": 1, "sv1": 2, "sv2": 3},
        flagged=frozenset({"sv1", "sv3"}),
    )

    verdicts = combine_verdicts(
        students=students,
        statuses=statuses,
        decisions_by_model={"M1": dec_m1, "M2": dec_m2, "M0": dec_m0},
        results_by_model={"M1": res_map, "M2": res_map, "M0": res_map},
        weights_used_by_model={"M1": {}, "M2": {}, "M0": {}},
    )
    by_sv = {v.mssv: v for v in verdicts}
    assert by_sv["sv1"].ket_luan == VERDICT_FLAGGED and by_sv["sv1"].muc == LEVEL_CLEAR
    assert by_sv["sv2"].ket_luan == VERDICT_FLAGGED and by_sv["sv2"].muc == LEVEL_REVIEW
    assert by_sv["sv3"].ket_luan == VERDICT_CLEAN and by_sv["sv3"].muc == ""

    # Thiếu M2 -> kết luận theo M1 và có ghi chú
    verdicts_m1_only = combine_verdicts(
        students=students,
        statuses=statuses,
        decisions_by_model={"M1": dec_m1},
        results_by_model={"M1": res_map},
        weights_used_by_model={"M1": {}},
    )
    v1_only = {v.mssv: v for v in verdicts_m1_only}
    assert v1_only["sv1"].ket_luan == VERDICT_FLAGGED
    assert any("thiếu mô hình M2" in n for n in v1_only["sv1"].notes)


def test_splits_matches_appendix_c() -> None:
    expected_folds = {
        0: ["23020761", "24020416", "24020426", "24020493", "24020546", "24020564", "24020607", "24020612", "24020672", "24020676", "24020682"],
        1: ["22027538", "23021845", "24020385", "24020457", "24020542", "24020555", "24020559", "24020596", "24020678", "24021896", "24021941"],
        2: ["23020896", "24020423", "24020447", "24020464", "24020483", "24020623", "24020655", "24020671", "24021828", "24021870"],
        3: ["23020419", "24020372", "24020409", "24020489", "24020494", "24020563", "24020602", "24020604", "24021266", "24021879"],
    }
    all_42 = [m for grp in expected_folds.values() for m in grp]
    fold_map = make_fold4_split(all_42)
    for g, expected in expected_folds.items():
        actual = sorted(m for m, fg in fold_map.items() if fg == g)
        assert actual == expected


def test_routing_and_leak_assertion() -> None:
    def _mock_w(name: str, model: str, lop_dict: dict, learned: set[str]) -> LoadedWeights:
        return LoadedWeights(
            name=name,
            model_name=model,
            path=Path(f"{name}.pth"),
            sha256="0" * 64,
            net=None,  # type: ignore[arg-type]
            device=torch.device("cpu"),
            manifest={"du_lieu": {"lop": lop_dict}},
            trained_mssvs=frozenset(learned),
        )

    w_dev = _mock_w("m1_hoc_dev", "M1", {"nua_da_hoc": "dev"}, {"sv_dev"})
    w_test = _mock_w("m1_hoc_test", "M1", {"nua_da_hoc": "test"}, {"sv_test"})
    r_m1 = ModelRouter("M1", [w_dev, w_test], half_split={"sv_dev": "dev", "sv_test": "test"})
    assert r_m1.select_weight("sv_dev").name == "m1_hoc_test"
    assert r_m1.select_weight("sv_test").name == "m1_hoc_dev"
    assert r_m1.select_weight("sv_ngoai").name == "m1_hoc_dev"

    w_folds = [
        _mock_w(f"m2_tru_{g}", "M2", {"nhom_cham": str(g)}, {f"sv_other_{g}"})
        for g in range(4)
    ]
    r_m2 = ModelRouter("M2", w_folds, fold4_split={"sv_g2": 2})
    assert r_m2.select_weight("sv_g2").name == "m2_tru_2"
    assert r_m2.select_weight("sv_ngoai").name == "m2_tru_0"

    # Cố tình đưa sinh viên đã học vào manifest của trọng số sẽ chọn -> assert phải nổ
    w_leaked = _mock_w("m1_hoc_test", "M1", {"nua_da_hoc": "test"}, {"sv_dev"})
    r_bad = ModelRouter("M1", [w_dev, w_leaked], half_split={"sv_dev": "dev"})
    with pytest.raises(AssertionError):
        r_bad.select_weight("sv_dev")


def test_gpu_writer_net_smoke() -> None:
    if torch.cuda.is_available():
        cfg = Config()
        device = torch.device("cuda")
        net = WriterNet(
            backbone="convnext_tiny.fb_in1k",
            emb_dim=512,
            pretrained=False,
            token_layer="stages[2]",
        ).to(device)
        batch_bw = np.zeros((2, 224, 224), dtype=np.uint8)
        x = bw_batch_to_tensor(batch_bw, cfg.features.imagenet_mean, cfg.features.imagenet_std, device)
        for _ in range(3):
            emb, tok = net.forward_with_tokens(x)
        assert tok.shape == (2, 196, 384)
        assert emb.shape == (2, 512)


def test_header_fields_strikethrough_and_independent_z_hoten() -> None:
    # Tạo hộp header giả lập 220x600 có 4 đường kẻ ngang in sẵn ở y = 64, 106, 149, 191
    hdr = np.full((220, 600), 245, dtype=np.uint8)
    for y in (64, 106, 149, 191):
        hdr[y : y + 2, 10:590] = 40

    # Dòng 0 (Họ tên): vẽ 3 khối từ bình thường
    cv2.putText(hdr, "Nguyen Van An", (30, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 20, 2)
    # Dòng 1 (Ngày sinh): bị gạch xoá ngang đặc xuyên giữa chữ -> phải bị bộ lọc loại bỏ!
    cv2.putText(hdr, "12/05/2006", (30, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 20, 2)
    hdr[86:90, 25:210] = 10
    # Dòng 3 (Chữ ký): để trống -> không xuất hiện trong fields

    hf = extract_header_fields(hdr)
    assert "name" in hf.fields
    assert "dob" not in hf.fields  # đã lọc bỏ ô bị gạch xoá
    assert "sig" not in hf.fields  # đã bỏ qua ô để trống
    canvas = normalize_strip(hf.fields["name"])
    assert canvas.shape == (96, 256)

    # Kiểm tra kết hợp độc lập z_hoten cứu sinh viên 'Không đủ chữ' và không làm loãng z_tuluan
    students = [
        ("sv1_A", "sv1", 3, 3, []),  # Tự luận sạch (-0.5) nhưng Họ tên lệch nặng (-2.6) -> vẫn bắt!
        ("sv2_B", "sv2", 2, 0, []),  # Đề 100% trắc nghiệm (0 bài tự luận đủ chữ), chấm qua z_hoten (-2.4) -> bắt!
    ]
    statuses = {"sv1": STATUS_TESTABLE, "sv2": STATUS_LOW_TEXT}
    sr = SetResult(-5.0, "buoi2", 0, ("buoi2", "giuaki"), -5.0, [])
    dec_m1 = ClassDecision(True, -5.0, 1.0, -7.0, {"sv1": -0.5}, {"sv1": 1}, frozenset())
    h_dec = ClassDecision(
        True,
        0.0,
        1.0,
        -2.0,
        {"sv1": -2.6, "sv2": -2.4},
        {"sv1": 1, "sv2": 2},
        frozenset({"sv1", "sv2"}),
    )
    h_res_obj = HeaderClassResult(
        results_by_sv={
            "sv1": HeaderSetResult(-2.6, "buoi8", ("buoi2", "buoi8"), -2.6, []),
            "sv2": HeaderSetResult(-2.4, "giuaki", ("buoi2", "giuaki"), -2.4, []),
        },
        decision=h_dec,
        notes_by_sv={},
    )
    verdicts = combine_verdicts(
        students=students,
        statuses=statuses,
        decisions_by_model={"M1": dec_m1},
        results_by_model={"M1": {"sv1": sr}},
        weights_used_by_model={"M1": {}},
        header_class_res=h_res_obj,
    )
    by_sv = {v.mssv: v for v in verdicts}
    assert by_sv["sv1"].ket_luan == VERDICT_FLAGGED and by_sv["sv1"].muc == LEVEL_REVIEW
    assert by_sv["sv2"].ket_luan == VERDICT_FLAGGED and by_sv["sv2"].z_hoten == -2.4

