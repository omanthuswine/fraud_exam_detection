from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from thiho.config import load_config
from thiho.data.class_folder import scan_class
from thiho.data.splits import make_fold4_split, read_half_split
from thiho.evaluation.trial_sets import load_standard_trial_sets, make_full_trial_sets
from thiho.preprocess.exam import (
    STATUS_LOW_TEXT,
    STATUS_ONLY_ONE,
    STATUS_TESTABLE,
    compute_student_statuses,
    load_exams,
)


@pytest.mark.data
def test_reference_12_2_a_and_b() -> None:
    class_dir = Path("data/data_thi")
    split_csv = Path("data/chia_nua.csv")
    std_json = Path("data/bo_cham_v5.json")
    if not class_dir.is_dir():
        pytest.skip("Chưa có dữ liệu thật data/data_thi")

    cfg = load_config()
    refs = scan_class(class_dir)
    exams = load_exams(refs, cfg, prefer_pdftoppm=True, exam_cache_dir=".cache/exams")

    # 12.2.A: 48 sinh viên, 131 bài, 239 trang
    students = {e.ref.mssv for e in exams}
    assert len(students) == 48
    assert len(exams) == 131

    sess_counts = Counter(e.ref.session for e in exams)
    assert dict(sess_counts) == {"buoi2": 43, "buoi8": 41, "giuaki": 47}

    total_pages = sum(len(e.sheet_types) for e in exams)
    assert total_pages == 239

    stype_counts = Counter(st for e in exams for st in e.sheet_types)
    assert stype_counts["gop"] == 43
    assert stype_counts["tracnghiem"] == 87
    assert stype_counts["tuluan"] == 107
    assert stype_counts["khong_can_duoc"] == 2

    # 152 trang có vùng bài làm chứa mực
    inked_work_pages = sum(len(e.pages) for e in exams)
    assert inked_work_pages == 152

    # Tổng nét tham chiếu 52.879 (buoi2 10.536; buoi8 10.316; giuaki 32.027)
    # Khác biệt phiên bản poppler Windows vs Linux cho phép lệch nhỏ <= 0.1% (thực tế 52.869 vs 52.879 = 0.019%)
    total_strokes = sum(e.strokes for e in exams)
    strokes_by_sess = Counter()
    for e in exams:
        strokes_by_sess[e.ref.session] += e.strokes
    assert abs(total_strokes - 52879) <= 55
    assert abs(strokes_by_sess["buoi2"] - 10536) <= 15
    assert abs(strokes_by_sess["buoi8"] - 10316) <= 15
    assert abs(strokes_by_sess["giuaki"] - 32027) <= 30

    # Đúng 8 bài ít chữ khớp tuyệt đối từng con số ở mục 2.3
    expected_low = {
        ("23020435", "giuaki"): 13,
        ("24020489", "buoi8"): 33,
        ("24020520", "buoi8"): 30,
        ("24020546", "buoi8"): 40,
        ("24020546", "giuaki"): 35,
        ("24021266", "buoi2"): 63,
        ("24021746", "giuaki"): 22,
        ("24022848", "giuaki"): 12,
    }
    actual_low = {(e.ref.mssv, e.ref.session): e.strokes for e in exams if not e.usable}
    assert actual_low == expected_low

    statuses = compute_student_statuses(exams)
    st_counts = Counter(statuses.values())
    assert st_counts[STATUS_TESTABLE] == 41
    assert st_counts[STATUS_LOW_TEXT] == 5
    assert st_counts[STATUS_ONLY_ONE] == 2

    # 12.2.B: Bộ đánh giá
    half_map = read_half_split(split_csv)
    split_mssvs = set(half_map.keys())
    full_sets = make_full_trial_sets(exams, split_mssvs=split_mssvs)
    assert sum(1 for s in full_sets if s.y == 0) == 41
    assert sum(1 for s in full_sets if s.y == 1) == 4644
    assert sum(1 for s in full_sets if s.y == 1 and s.loai == "lop") == 4410
    assert sum(1 for s in full_sets if s.y == 1 and s.loai == "ngoai") == 234

    std_sets, raw_counts = load_standard_trial_sets(exams, std_json)
    assert raw_counts == {"total": 280, "that": 42, "gia": 238, "lop": 158, "ngoai": 80}
    assert sum(1 for s in std_sets if s.y == 0) == 41
    assert sum(1 for s in std_sets if s.y == 1) == 235

    fold_map = make_fold4_split(half_map.keys())
    fold_sizes = [sum(1 for g in fold_map.values() if g == k) for k in range(4)]
    assert fold_sizes == [11, 11, 10, 10]

    # Kiểm chứng số trang lớp của 4 phần M2 khớp tuyệt đối bảng Mục 8.15 (98, 106, 107, 106 -> +1602 = 1700, 1708, 1709, 1708)
    expected_m2_cls_pages = {0: 98, 1: 106, 2: 107, 3: 106}
    for g, exp_pages in expected_m2_cls_pages.items():
        learned = {m for m, fg in fold_map.items() if fg != g}
        n_cls_pages = sum(len(e.pages) for e in exams if e.ref.mssv in learned)
        assert n_cls_pages == exp_pages
