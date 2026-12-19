from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from thiho.config import load_config
from thiho.data.splits import make_fold4_split, read_half_split, write_fold4_csv
from thiho.evaluation.bootstrap import BootstrapComparison, student_bootstrap
from thiho.evaluation.metrics import (
    ComboMetricRow,
    LeakDiagRow,
    SingleMetricRow,
    compute_combo_metrics,
    compute_leak_diagnostics,
    compute_single_metrics,
)
from thiho.evaluation.trial_sets import TrialSet, load_standard_trial_sets, make_full_trial_sets
from thiho.header.matcher import (
    evaluate_same_content_benchmark,
    score_class_headers,
    train_header_model,
)
from thiho.model.checkpoint import load_checkpoint
from thiho.pipeline import prepare
from thiho.preprocess.exam import STATUS_TESTABLE, compute_student_statuses
from thiho.report.html import write_check_html
from thiho.report.tables import (
    write_bootstrap_csv,
    write_check_csv,
    write_evaluate_csv,
    write_evaluate_summary_md,
    write_genuine_scores_csv,
    write_run_json,
)
from thiho.scoring.consensus import combine_verdicts
from thiho.scoring.decision import ClassDecision, compute_class_decision
from thiho.scoring.esvm import PairScorer
from thiho.scoring.set_score import SetResult, score_set
from thiho.training.class_pages import collect_class_training_pages
from thiho.training.cvl import prepare_cvl_pages
from thiho.training.trainer import assert_cuda_available, train_model


def _collect_weight_args(args: argparse.Namespace) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = {}
    if getattr(args, "m1", None):
        out["M1"] = [Path(p) for p in args.m1]
    if getattr(args, "m2", None):
        out["M2"] = [Path(p) for p in args.m2]
    if getattr(args, "m0", None):
        out["M0"] = [Path(args.m0)]
    if getattr(args, "r0", None):
        out["R0"] = [Path(args.r0)]
    return out


def cmd_train(args: argparse.Namespace) -> int:
    # Kiểm tra CUDA ngay đầu trước khi tải hay tiền xử lý dữ liệu (Mục 6.4 & 14.1)
    assert_cuda_available()
    cfg = load_config(args.config)
    model_upper = args.model.upper()

    cvl_pages = prepare_cvl_pages(cfg, cvl_root=args.cvl_dir)
    if model_upper == "H1":
        if not args.half or not args.class_dir or not args.split:
            raise ValueError("Dạy H1 cần truyền đủ --half (dev|test), --class-dir và --split")
        half_map = read_half_split(args.split)
        learned = sorted(m for m, h in half_map.items() if h == args.half)
        steps_h1 = args.steps if args.steps is not None else 1500
        print(f"[Train] Mô hình H1 (nhánh họ tên/chữ ký) -> {args.out}: học CVL + {len(learned)} SV ({args.half}).")
        train_header_model(
            cvl_pages=cvl_pages,
            class_dir=args.class_dir,
            learned_mssvs=learned,
            half_name=args.half,
            out_pth=args.out,
            cfg=cfg,
            steps=steps_h1,
        )
        return 0

    cvl_writers = len({lbl for lbl, _ in cvl_pages})
    cvl_info = {"so_nguoi": cvl_writers, "so_trang": len(cvl_pages)}

    all_pages = list(cvl_pages)
    lop_info: dict[str, object] | None = None

    if model_upper == "M1":
        if not args.half or not args.class_dir or not args.split:
            raise ValueError("Dạy M1 cần truyền đủ --half (dev|test), --class-dir và --split")
        half_map = read_half_split(args.split)
        learned = sorted(m for m, h in half_map.items() if h == args.half)
        cls_pages = collect_class_training_pages(args.class_dir, set(learned), cfg)
        all_pages.extend(cls_pages)
        lop_info = {
            "cach_chia": "half",
            "nua_da_hoc": args.half,
            "mssv_da_hoc": learned,
            "so_trang_lop": len(cls_pages),
        }
    elif model_upper == "M2":
        if args.fold is None or not args.class_dir or not args.split:
            raise ValueError("Dạy M2 cần truyền đủ --fold (0..3), --class-dir và --split")
        half_map = read_half_split(args.split)
        fold_map = make_fold4_split(half_map.keys())
        fold4_csv = Path(args.split).with_name("chia_4_phan.csv")
        if not fold4_csv.exists():
            write_fold4_csv(fold_map, fold4_csv)

        learned = sorted(m for m, g in fold_map.items() if g != args.fold)
        cls_pages = collect_class_training_pages(args.class_dir, set(learned), cfg)
        all_pages.extend(cls_pages)
        lop_info = {
            "cach_chia": "fold4",
            "nhom_cham": str(args.fold),
            "mssv_da_hoc": learned,
            "so_trang_lop": len(cls_pages),
        }

    total_writers = len({lbl for lbl, _ in all_pages})
    print(
        f"[Train] Mô hình {model_upper} -> {args.out}: "
        f"{total_writers} người viết, {len(all_pages)} trang."
    )

    manifest_meta = {
        "ten": Path(args.out).stem,
        "du_lieu": {"cvl": cvl_info, "lop": lop_info},
        "nguon": "dạy lại theo đặc tả",
    }
    train_model(
        model_name=model_upper,
        pages=all_pages,
        out_pth=args.out,
        manifest_meta=manifest_meta,
        cfg=cfg,
        steps_override=args.steps,
    )
    return 0


def _score_real_class(
    prep_exams: list,
    scorers_by_model: dict[str, PairScorer],
    cfg,
) -> tuple[
    list[tuple[str, str, int, int, list[str]]],
    dict[str, str],
    dict[str, dict[str, SetResult]],
    dict[str, ClassDecision],
    dict[str, dict[str, str]],
]:
    statuses = compute_student_statuses(prep_exams)
    by_sv: dict[str, list[tuple[int, object]]] = {}
    for idx, ex in enumerate(prep_exams):
        by_sv.setdefault(ex.ref.mssv, []).append((idx, ex))

    students_info: list[tuple[str, str, int, int, list[str]]] = []
    usable_idx_by_sv: dict[str, list[int]] = {}
    for mssv in sorted(by_sv):
        items = by_sv[mssv]
        student_dir = items[0][1].ref.student
        u_idx = [i for i, ex in items if ex.usable]
        usable_idx_by_sv[mssv] = u_idx
        notes: list[str] = []
        for _, ex in items:
            for nt in ex.notes:
                if nt not in notes:
                    notes.append(nt)
        students_info.append((student_dir, mssv, len(items), len(u_idx), notes))

    results_by_model: dict[str, dict[str, SetResult]] = {}
    decisions_by_model: dict[str, ClassDecision] = {}
    weights_used_by_model: dict[str, dict[str, str]] = {}

    for m_name, scorer in scorers_by_model.items():
        m_res: dict[str, SetResult] = {}
        m_weights: dict[str, str] = {}
        for mssv, st in statuses.items():
            if st != STATUS_TESTABLE:
                continue
            m_res[mssv] = score_set(scorer, usable_idx_by_sv[mssv], mssv)
            m_weights[mssv] = scorer.router.select_weight(mssv).name

        results_by_model[m_name] = m_res
        decisions_by_model[m_name] = compute_class_decision(m_res, cfg.scoring)
        weights_used_by_model[m_name] = m_weights

    return students_info, statuses, results_by_model, decisions_by_model, weights_used_by_model


def cmd_check(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    weight_paths = _collect_weight_args(args)
    h1_paths = [Path(p) for p in args.h1] if getattr(args, "h1", None) else []
    if "M1" not in weight_paths and "M2" not in weight_paths and not h1_paths:
        raise ValueError("Lệnh check cần ít nhất --m1, --m2 hoặc --h1")

    prep = prepare(
        class_dir=args.class_dir,
        model_weight_paths=weight_paths,
        pool_mode=args.pool,
        cfg=cfg,
        split_path=args.split,
        cache_dir=args.cache_dir,
    )

    students_info, statuses, results_by_model, decisions_by_model, weights_used = _score_real_class(
        prep.exams, prep.scorers_by_model, cfg
    )

    header_class_res = None
    h1_loaded = []
    if h1_paths:
        h1_loaded = [load_checkpoint(p, device=prep.device, expected_model="H1") for p in h1_paths]
        header_class_res = score_class_headers(
            exams=prep.exams,
            h1_weights=h1_loaded,
            half_split=prep.half_split,
            cfg=cfg,
        )

    verdicts = combine_verdicts(
        students=students_info,
        statuses=statuses,
        decisions_by_model=decisions_by_model,
        results_by_model=results_by_model,
        weights_used_by_model=weights_used,
        header_class_res=header_class_res,
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_check_csv(
        verdicts,
        out_dir / "ket_qua.csv",
        has_r0=("R0" in weight_paths),
        has_hoten=bool(h1_paths),
    )
    write_check_html(
        class_name=Path(args.class_dir).name,
        verdicts=verdicts,
        exams=prep.exams,
        decisions_by_model=decisions_by_model,
        out_path=out_dir / "bao_cao.html",
        header_decision=(header_class_res.decision if header_class_res else None),
    )

    weight_hashes = {
        m: {w.name: w.sha256 for w in w_list}
        for m, w_list in prep.loaded_weights_by_model.items()
    }
    if h1_loaded:
        weight_hashes["H1"] = {w.name: w.sha256 for w in h1_loaded}
    num_testable = sum(1 for st in statuses.values() if st == STATUS_TESTABLE)
    extra_meta = {}
    if header_class_res is not None:
        hd = header_class_res.decision
        extra_meta["header_threshold"] = {
            "enough_students": hd.enough_students,
            "median": hd.median,
            "mad": hd.mad,
            "tau": hd.tau,
            "num_flagged": len(hd.flagged),
        }
    write_run_json(
        out_path=out_dir / "run.json",
        cfg=cfg,
        device_str=str(prep.device),
        pool_mode=args.pool,
        num_testable=num_testable,
        weight_hashes=weight_hashes,
        decisions_by_model=decisions_by_model,
        extra=extra_meta or None,
    )
    print(f"[Check] Đã xuất ket_qua.csv, bao_cao.html, run.json vào {out_dir}")
    return 0


def _score_trial_sets(
    scorer: PairScorer,
    sets: list[TrialSet],
    feature_mode: str = "vlad_emb",
    anti_leak: bool = False,
) -> np.ndarray:
    out = np.zeros(len(sets), dtype=np.float64)
    for i, s in enumerate(sets):
        res = score_set(
            scorer,
            list(s.idx),
            s.claimed,
            feature_mode=feature_mode,
            anti_leak=anti_leak,
        )
        out[i] = res.score
    return out


def cmd_evaluate(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    weight_paths = _collect_weight_args(args)
    if not weight_paths:
        raise ValueError("Lệnh evaluate cần ít nhất một mô hình (--m1 / --m2 / --m0 / --r0)")

    prep = prepare(
        class_dir=args.class_dir,
        model_weight_paths=weight_paths,
        pool_mode=args.pool,
        cfg=cfg,
        split_path=args.split,
        cache_dir=args.cache_dir,
    )

    split_mssvs = set(prep.half_split.keys()) if prep.half_split else None
    full_sets = make_full_trial_sets(prep.exams, split_mssvs=split_mssvs)
    datasets: list[tuple[str, list[TrialSet], bool]] = [("day_du", full_sets, False)]

    if args.standard_sets:
        std_sets, _ = load_standard_trial_sets(prep.exams, args.standard_sets)
        datasets.append(("chuan", std_sets, False))

    if not args.skip_no_leak_check:
        datasets.append(("day_du_khong_ro_ri_cohort", full_sets, True))
        if args.standard_sets:
            std_sets_nl, _ = load_standard_trial_sets(prep.exams, args.standard_sets)
            datasets.append(("chuan_khong_ro_ri_cohort", std_sets_nl, True))

    single_rows: list[SingleMetricRow] = []
    combo_rows: list[ComboMetricRow] = []
    breakdown_by_ds: dict[str, dict[str, int]] = {}
    leak_rows: list[LeakDiagRow] = []
    full_scores_main: dict[str, np.ndarray] = {}

    eval_Order = [m for m in ("M1", "M2", "M0", "R0") if m in prep.scorers_by_model]

    for ds_name, ds_sets, anti_leak in datasets:
        main_scores_this_ds: dict[str, np.ndarray] = {}
        for m_name in eval_Order:
            scorer = prep.scorers_by_model[m_name]
            sc = _score_trial_sets(scorer, ds_sets, feature_mode="vlad_emb", anti_leak=anti_leak)
            main_scores_this_ds[m_name] = sc
            if ds_name == "day_du":
                full_scores_main[m_name] = sc

            single_rows.append(
                compute_single_metrics(
                    config_name=f"{m_name}, VLAD+emb, E-SVM, LOO",
                    dataset_name=ds_name,
                    sets=ds_sets,
                    scores=sc,
                    mad_scale=cfg.scoring.mad_scale,
                    z_threshold=cfg.scoring.z_threshold,
                )
            )

            # Kiểm tra nhánh chỉ VLAD cho M1, M2, M0 (Mục 10.3 & 12.2)
            if not anti_leak and m_name in ("M1", "M2", "M0"):
                sc_vlad = _score_trial_sets(scorer, ds_sets, feature_mode="vlad", anti_leak=False)
                single_rows.append(
                    compute_single_metrics(
                        config_name=f"{m_name}, chỉ VLAD, E-SVM, LOO",
                        dataset_name=ds_name,
                        sets=ds_sets,
                        scores=sc_vlad,
                        mad_scale=cfg.scoring.mad_scale,
                        z_threshold=cfg.scoring.z_threshold,
                    )
                )

            if ds_name == "day_du" and m_name in ("M1", "M2"):
                leak_rows.extend(
                    compute_leak_diagnostics(
                        model_name=m_name,
                        sets=ds_sets,
                        scores=sc,
                        router=scorer.router,
                        mad_scale=cfg.scoring.mad_scale,
                        z_threshold=cfg.scoring.z_threshold,
                    )
                )

        c_rows, bd = compute_combo_metrics(
            dataset_name=ds_name,
            sets=ds_sets,
            scores_by_model=main_scores_this_ds,
            mad_scale=cfg.scoring.mad_scale,
            z_threshold=cfg.scoring.z_threshold,
        )
        combo_rows.extend(c_rows)
        if bd:
            breakdown_by_ds[ds_name] = bd

    boot_rows: list[BootstrapComparison] = []
    if args.bootstrap > 0:
        for ma, mb in (("M1", "M2"), ("M1", "M0"), ("M2", "M0")):
            if ma in full_scores_main and mb in full_scores_main:
                boot_rows.append(
                    student_bootstrap(
                        sets=full_sets,
                        scores_a=full_scores_main[ma],
                        scores_b=full_scores_main[mb],
                        pair_name=f"{ma} - {mb}",
                        n_boot=args.bootstrap,
                        seed=0,
                    )
                )

    _, statuses, results_by_model, decisions_by_model, _ = _score_real_class(
        prep.exams, prep.scorers_by_model, cfg
    )
    testable_mssvs = sorted(sv for sv, st in statuses.items() if st == STATUS_TESTABLE)
    real_scores_by_model = {
        m: {sv: res.score for sv, res in r_map.items()}
        for m, r_map in results_by_model.items()
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_evaluate_csv(single_rows, combo_rows, out_dir / "results.csv")
    write_genuine_scores_csv(
        testable_mssvs, decisions_by_model, real_scores_by_model, out_dir / "diem_bo_that.csv"
    )
    if boot_rows:
        write_bootstrap_csv(boot_rows, out_dir / "bootstrap.csv")
    write_evaluate_summary_md(
        single_rows=single_rows,
        combo_rows=combo_rows,
        breakdown_by_dataset=breakdown_by_ds,
        leak_rows=leak_rows,
        bootstrap_rows=boot_rows,
        out_path=out_dir / "summary.md",
    )

    weight_hashes = {
        m: {w.name: w.sha256 for w in w_list}
        for m, w_list in prep.loaded_weights_by_model.items()
    }
    write_run_json(
        out_path=out_dir / "run.json",
        cfg=cfg,
        device_str=str(prep.device),
        pool_mode=args.pool,
        num_testable=len(testable_mssvs),
        weight_hashes=weight_hashes,
        decisions_by_model=decisions_by_model,
        extra={"combo_breakdown": breakdown_by_ds},
    )
    print(f"[Evaluate] Đã xuất results.csv, summary.md, diem_bo_that.csv, run.json vào {out_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="thiho",
        description="Hệ thống sàng lọc thi hộ qua chữ viết tay ở mức bài thi",
    )
    parser.add_argument("--config", type=str, default=None, help="Đường dẫn file YAML cấu hình")
    sub = parser.add_subparsers(dest="command", required=True)

    # train
    p_train = sub.add_parser("train", help="Dạy mô hình trên GPU (M0 / M1 / M2 / R0 / H1)")
    p_train.add_argument("--model", required=True, choices=["m0", "m1", "m2", "r0", "h1", "M0", "M1", "M2", "R0", "H1"])
    p_train.add_argument("--half", choices=["dev", "test"], default=None, help="Nửa lớp được học (cho M1, H1)")
    p_train.add_argument("--fold", type=int, choices=[0, 1, 2, 3], default=None, help="Nhóm để dành chấm (cho M2)")
    p_train.add_argument("--class-dir", type=str, default=None, help="Thư mục lớp (cho M1, M2, H1)")
    p_train.add_argument("--split", type=str, default=None, help="File chia_nua.csv (cho M1, M2, H1)")
    p_train.add_argument("--cvl-dir", type=str, default=".cache/cvl", help="Thư mục lưu/cache CVL")
    p_train.add_argument("--steps", type=int, default=None, help="Ghi đè số bước dạy (dùng cho test)")
    p_train.add_argument("--out", required=True, type=str, help="Đường dẫn file .pth đầu ra")
    p_train.set_defaults(func=cmd_train)

    # check
    p_check = sub.add_parser("check", help="Chạy thật sàng lọc trên một thư mục lớp")
    p_check.add_argument("class_dir", type=str, help="Thư mục lớp chứa bài thi")
    p_check.add_argument("--split", type=str, default=None, help="File chia_nua.csv (tuỳ chọn)")
    p_check.add_argument("--m1", nargs=2, default=None, help="2 file trọng số của M1 (hoc_dev hoc_test)")
    p_check.add_argument("--m2", nargs=4, default=None, help="4 file trọng số của M2 (tru_0..tru_3)")
    p_check.add_argument("--m0", type=str, default=None, help="File trọng số của M0")
    p_check.add_argument("--r0", type=str, default=None, help="File trọng số của R0 (tuỳ chọn)")
    p_check.add_argument("--h1", nargs=2, default=None, help="2 file trọng số nhánh Họ tên/Chữ ký H1 (hoc_dev hoc_test)")
    p_check.add_argument("--pool", choices=["all", "split"], default="all", help="Chế độ tập mốc")
    p_check.add_argument("--cache-dir", type=str, default=".cache/features", help="Thư mục cache đặc trưng")
    p_check.add_argument("--out", required=True, type=str, help="Thư mục ghi báo cáo đầu ra")
    p_check.set_defaults(func=cmd_check)

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Tự chấm trên bộ nhãn chéo sinh ra từ thư mục lớp")
    p_eval.add_argument("class_dir", type=str, help="Thư mục lớp chứa bài thi")
    p_eval.add_argument("--split", type=str, default=None, help="File chia_nua.csv")
    p_eval.add_argument("--m1", nargs=2, default=None, help="2 file trọng số của M1")
    p_eval.add_argument("--m2", nargs=4, default=None, help="4 file trọng số của M2")
    p_eval.add_argument("--m0", type=str, default=None, help="File trọng số của M0")
    p_eval.add_argument("--r0", type=str, default=None, help="File trọng số của R0")
    p_eval.add_argument("--standard-sets", type=str, default=None, help="File bo_cham_v5.json")
    p_eval.add_argument("--pool", choices=["all", "split"], default="split", help="Chế độ tập mốc")
    p_eval.add_argument("--bootstrap", type=int, default=300, help="Số lần bootstrap theo sinh viên")
    p_eval.add_argument("--skip-no-leak-check", action="store_true", help="Bỏ qua phép đo đối chứng không rò rỉ cohort")
    p_eval.add_argument("--cache-dir", type=str, default=".cache/features", help="Thư mục cache đặc trưng")
    p_eval.add_argument("--out", required=True, type=str, help="Thư mục ghi kết quả đánh giá")
    p_eval.set_defaults(func=cmd_evaluate)

    # serve
    p_serve = sub.add_parser("serve", help="Khởi chạy giao diện Web quản lý lớp, tách PDF và duyệt kết quả")
    p_serve.add_argument("--host", type=str, default="127.0.0.1", help="Địa chỉ lắng nghe")
    p_serve.add_argument("--port", type=int, default=8000, help="Cổng chạy máy chủ Web")
    p_serve.add_argument("--workspace", type=str, default="app_data", help="Thư mục lưu dữ liệu ứng dụng")
    p_serve.add_argument("--weights-dir", type=str, default="weights", help="Thư mục chứa các file trọng số .pth")
    p_serve.set_defaults(func=cmd_serve)

    return parser


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    from thiho.web.app import create_app

    app = create_app(workspace_root=args.workspace, weights_dir=args.weights_dir)
    print(f"\n[ThiHo Web] Đang chạy tại: http://{args.host}:{args.port}\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
