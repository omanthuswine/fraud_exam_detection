"""Giao diện dòng lệnh sản phẩm gọn nhẹ: `thiho serve` (mở Web App) và `thiho check` (chấm lớp bằng CLI)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from thiho.config import load_config
from thiho.essay_engine import (
    combine_verdicts,
    load_checkpoint,
    prepare_essay_pipeline,
    score_real_class,
)
from thiho.header_engine import score_class_headers
from thiho.preprocess import STATUS_TESTABLE
from thiho.report import write_check_csv, write_check_html, write_run_json


def cmd_check(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    weight_paths: dict[str, list[Path]] = {}
    if args.m1:
        weight_paths["M1"] = [Path(p) for p in args.m1]
    if args.m2:
        weight_paths["M2"] = [Path(p) for p in args.m2]
    if args.m0:
        weight_paths["M0"] = [Path(args.m0)]
    h1_paths = [Path(p) for p in args.h1] if args.h1 else []

    if "M1" not in weight_paths and "M2" not in weight_paths and not h1_paths:
        raise ValueError("Lệnh check cần truyền ít nhất --m1, --m2 hoặc --h1")

    prep = prepare_essay_pipeline(
        class_dir=args.class_dir,
        model_weight_paths=weight_paths,
        pool_mode=args.pool,
        cfg=cfg,
        split_path=args.split,
        cache_dir=args.cache_dir,
    )
    students_info, statuses, results_by_model, decisions_by_model, weights_used = score_real_class(
        prep.exams, prep.scorers_by_model, cfg
    )

    header_class_res = None
    h1_loaded = []
    if h1_paths:
        h1_loaded = [load_checkpoint(p, device=prep.device, expected_model="H1") for p in h1_paths]
        header_class_res = score_class_headers(prep.exams, h1_loaded, prep.half_split, cfg)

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
    write_check_csv(verdicts, out_dir / "ket_qua.csv", has_r0=False, has_hoten=bool(h1_paths))
    write_check_html(
        class_name=Path(args.class_dir).name,
        verdicts=verdicts,
        exams=prep.exams,
        decisions_by_model=decisions_by_model,
        out_path=out_dir / "bao_cao.html",
        header_decision=(header_class_res.decision if header_class_res else None),
    )

    weight_hashes = {m: {w.name: w.sha256 for w in w_list} for m, w_list in prep.loaded_weights_by_model.items()}
    if h1_loaded:
        weight_hashes["H1"] = {w.name: w.sha256 for w in h1_loaded}
    write_run_json(
        out_path=out_dir / "run.json",
        cfg=cfg,
        device_str=str(prep.device),
        pool_mode=args.pool,
        num_testable=sum(1 for st in statuses.values() if st == STATUS_TESTABLE),
        weight_hashes=weight_hashes,
        decisions_by_model=decisions_by_model,
    )
    print(f"[Check] Đã xuất ket_qua.csv, bao_cao.html, run.json vào {out_dir}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    from thiho.web.app import create_app

    app = create_app(workspace_root=args.workspace, weights_dir=args.weights_dir)
    print(f"\n[ThiHo Web] Đang chạy tại: http://{args.host}:{args.port}\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="thiho", description="Hệ thống sàng lọc thi hộ qua chữ viết tay")
    parser.add_argument("--config", type=str, default=None, help="Đường dẫn file YAML cấu hình")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Khởi chạy giao diện Web sản phẩm")
    p_serve.add_argument("--host", type=str, default="127.0.0.1", help="Địa chỉ lắng nghe")
    p_serve.add_argument("--port", type=int, default=8000, help="Cổng chạy máy chủ Web")
    p_serve.add_argument("--workspace", type=str, default="app_data", help="Thư mục lưu dữ liệu ứng dụng")
    p_serve.add_argument("--weights-dir", type=str, default="weights", help="Thư mục chứa các file trọng số .pth")
    p_serve.set_defaults(func=cmd_serve)

    p_check = sub.add_parser("check", help="Chạy sàng lọc một thư mục lớp bằng dòng lệnh")
    p_check.add_argument("class_dir", type=str, help="Thư mục lớp chứa bài thi")
    p_check.add_argument("--split", type=str, default=None, help="File chia_nua.csv (tuỳ chọn)")
    p_check.add_argument("--m1", nargs=2, default=None, help="2 file trọng số M1 (hoc_dev hoc_test)")
    p_check.add_argument("--m2", nargs=4, default=None, help="4 file trọng số M2 (tru_0..tru_3)")
    p_check.add_argument("--m0", type=str, default=None, help="File trọng số M0 (tuỳ chọn)")
    p_check.add_argument("--h1", nargs=2, default=None, help="2 file trọng số nhánh Họ tên/Chữ ký H1")
    p_check.add_argument("--pool", choices=["all", "split"], default="all", help="Chế độ tập mốc")
    p_check.add_argument("--cache-dir", type=str, default=".cache/features", help="Thư mục cache đặc trưng")
    p_check.add_argument("--out", required=True, type=str, help="Thư mục ghi báo cáo đầu ra")
    p_check.set_defaults(func=cmd_check)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
