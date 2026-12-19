from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from typing import Any

from thiho.config import Config
from thiho.evaluation.bootstrap import BootstrapComparison
from thiho.evaluation.metrics import ComboMetricRow, LeakDiagRow, SingleMetricRow
from thiho.preprocess.exam import STATUS_LOW_TEXT, STATUS_ONLY_ONE
from thiho.scoring.consensus import LEVEL_CLEAR, VERDICT_CLEAN, VERDICT_FLAGGED, Verdict
from thiho.scoring.decision import ClassDecision


def sort_verdicts_for_report(verdicts: list[Verdict]) -> list[Verdict]:
    def _sort_key(v: Verdict) -> tuple[int, int, float, str]:
        z_ref = v.z_by_model.get("M1")
        if z_ref is None:
            z_ref = v.z_by_model.get("M2")
        if z_ref is None:
            z_ref = v.z_hoten
        z_val = float(z_ref) if z_ref is not None else 0.0

        if v.ket_luan == VERDICT_FLAGGED:
            lvl_order = 0 if v.muc == LEVEL_CLEAR else 1
            return (0, lvl_order, z_val, v.mssv)
        if v.ket_luan == STATUS_LOW_TEXT:
            return (1, 0, 0.0, v.mssv)
        if v.ket_luan == STATUS_ONLY_ONE:
            return (3, 0, 0.0, v.mssv)
        # Không thi hộ / Chưa đủ cỡ lớp: z_M1 tăng dần
        return (2, 0, z_val, v.mssv)

    return sorted(verdicts, key=_sort_key)


def _fmt_float(val: float | None, digits: int = 2) -> str:
    if val is None:
        return ""
    return f"{val:.{digits}f}"


def write_check_csv(
    verdicts: list[Verdict],
    out_path: Path | str,
    has_r0: bool = False,
    has_hoten: bool = False,
) -> None:
    ordered = sort_verdicts_for_report(verdicts)
    cols = [
        "sinh_vien",
        "mssv",
        "so_bai",
        "so_bai_du_chu",
        "ket_luan",
        "muc",
        "so_mo_hinh_bao",
        "z_M1",
        "z_M2",
        "z_M0",
    ]
    if has_r0:
        cols.append("z_R0")
    if has_hoten:
        cols.append("z_hoten")
    cols.extend(["hang_M1", "hang_M2", "hang_M0"])
    if has_r0:
        cols.append("hang_R0")
    if has_hoten:
        cols.append("hang_hoten")
    cols.extend(
        [
            "bai_lech_nhat_M1",
            "bai_lech_nhat_M2",
        ]
    )
    if has_hoten:
        cols.append("bai_lech_nhat_hoten")
    cols.extend(
        [
            "cap_thap_nhat_M1",
            "diem_bo_M1",
            "diem_bo_M2",
            "diem_tung_cap_M1",
            "trong_so_dung",
            "ghi_chu",
        ]
    )

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()

        for v in ordered:
            r_m1 = v.set_results.get("M1")
            r_m2 = v.set_results.get("M2")

            cap_m1 = f"{r_m1.lowest_pair[0]}-{r_m1.lowest_pair[1]}" if r_m1 else ""
            pairs_m1 = (
                "; ".join(f"{a}-{b}: {sc:.2f}" for a, b, sc in r_m1.pairs)
                if r_m1
                else ""
            )
            weights_str = "; ".join(
                f"{ v.weights_used[m] }" for m in ("M1", "M2", "M0", "R0") if m in v.weights_used
            )

            row: dict[str, Any] = {
                "sinh_vien": v.student,
                "mssv": v.mssv,
                "so_bai": v.num_exams,
                "so_bai_du_chu": v.num_usable_exams,
                "ket_luan": v.ket_luan,
                "muc": v.muc,
                "so_mo_hinh_bao": v.so_mo_hinh_bao,
                "z_M1": _fmt_float(v.z_by_model.get("M1"), 2),
                "z_M2": _fmt_float(v.z_by_model.get("M2"), 2),
                "z_M0": _fmt_float(v.z_by_model.get("M0"), 2),
                "hang_M1": v.rank_by_model.get("M1") or "",
                "hang_M2": v.rank_by_model.get("M2") or "",
                "hang_M0": v.rank_by_model.get("M0") or "",
                "bai_lech_nhat_M1": r_m1.deviant_session if r_m1 else "",
                "bai_lech_nhat_M2": r_m2.deviant_session if r_m2 else "",
                "cap_thap_nhat_M1": cap_m1,
                "diem_bo_M1": _fmt_float(r_m1.score if r_m1 else None, 3),
                "diem_bo_M2": _fmt_float(r_m2.score if r_m2 else None, 3),
                "diem_tung_cap_M1": pairs_m1,
                "trong_so_dung": weights_str,
                "ghi_chu": "; ".join(v.notes),
            }
            if has_r0:
                row["z_R0"] = _fmt_float(v.z_by_model.get("R0"), 2)
                row["hang_R0"] = v.rank_by_model.get("R0") or ""
            if has_hoten:
                row["z_hoten"] = _fmt_float(v.z_hoten, 2)
                row["hang_hoten"] = v.rank_hoten or ""
                row["bai_lech_nhat_hoten"] = v.header_result.deviant_session if v.header_result else ""
            writer.writerow(row)


def collect_library_versions() -> dict[str, str]:
    versions = {"python": sys.version.split()[0]}
    for mod_name in ("torch", "timm", "sklearn", "cv2", "numpy", "fitz"):
        try:
            mod = __import__(mod_name)
            versions[mod_name] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            pass
    return versions


def write_run_json(
    out_path: Path | str,
    cfg: Config,
    device_str: str,
    pool_mode: str,
    num_testable: int,
    weight_hashes: dict[str, dict[str, str]],
    decisions_by_model: dict[str, ClassDecision] | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    stats_dict: dict[str, Any] = {}
    if decisions_by_model:
        for m, dec in decisions_by_model.items():
            stats_dict[m] = {
                "enough_students": dec.enough_students,
                "median": dec.median,
                "mad": dec.mad,
                "tau": dec.tau,
                "num_flagged": len(dec.flagged),
            }

    payload: dict[str, Any] = {
        "config": cfg.to_dict(),
        "versions": collect_library_versions(),
        "device": device_str,
        "pool_mode": pool_mode,
        "num_testable_students": num_testable,
        "weight_sha256": weight_hashes,
        "model_thresholds": stats_dict,
    }
    if extra:
        payload.update(extra)

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_evaluate_csv(
    single_rows: list[SingleMetricRow],
    combo_rows: list[ComboMetricRow],
    out_path: Path | str,
) -> None:
    cols = [
        "loai_dong",
        "cau_hinh",
        "tap",
        "so_bo_that",
        "so_bo_gia",
        "bat_nham_1",
        "bat_nham_1_pct",
        "bat_nham_3",
        "bat_nham_3_pct",
        "z2_nham",
        "z2_bat",
        "z2_bat_pct",
        "auroc",
        "median_that",
        "mad_that",
        "tau_z2",
    ]
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in single_rows:
            w.writerow(
                {
                    "loai_dong": "mo_hinh_don",
                    "cau_hinh": r.config_name,
                    "tap": r.dataset_name,
                    "so_bo_that": r.n_genuine,
                    "so_bo_gia": r.n_fake,
                    "bat_nham_1": r.caught_fp1,
                    "bat_nham_1_pct": f"{r.caught_fp1_pct:.2f}",
                    "bat_nham_3": r.caught_fp3,
                    "bat_nham_3_pct": f"{r.caught_fp3_pct:.2f}",
                    "z2_nham": r.z2_fp,
                    "z2_bat": r.z2_caught,
                    "z2_bat_pct": f"{r.z2_caught_pct:.2f}",
                    "auroc": f"{r.auroc:.5f}",
                    "median_that": f"{r.median_g:.4f}",
                    "mad_that": f"{r.mad_g:.4f}",
                    "tau_z2": f"{r.tau_z2:.4f}",
                }
            )
        for c in combo_rows:
            w.writerow(
                {
                    "loai_dong": "ket_hop",
                    "cau_hinh": c.rule_name,
                    "tap": c.dataset_name,
                    "so_bo_that": c.n_genuine,
                    "so_bo_gia": c.n_fake,
                    "bat_nham_1": "",
                    "bat_nham_1_pct": "",
                    "bat_nham_3": "",
                    "bat_nham_3_pct": "",
                    "z2_nham": c.fp,
                    "z2_bat": c.caught,
                    "z2_bat_pct": f"{c.caught_pct:.2f}",
                    "auroc": "",
                    "median_that": "",
                    "mad_that": "",
                    "tau_z2": "",
                }
            )


def write_genuine_scores_csv(
    mssvs: list[str],
    decisions_by_model: dict[str, ClassDecision],
    scores_by_model: dict[str, dict[str, float]],
    out_path: Path | str,
) -> None:
    models = [m for m in ("M1", "M2", "M0", "R0") if m in scores_by_model]
    cols = ["mssv"]
    for m in models:
        cols.extend([f"diem_{m}", f"z_{m}", f"hang_{m}"])

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for sv in sorted(mssvs):
            row: dict[str, Any] = {"mssv": sv}
            for m in models:
                row[f"diem_{m}"] = f"{scores_by_model[m][sv]:.4f}"
                z_val = decisions_by_model[m].z_by_sv.get(sv)
                row[f"z_{m}"] = f"{z_val:.3f}" if z_val is not None else ""
                row[f"hang_{m}"] = decisions_by_model[m].rank_by_sv.get(sv, "")
            w.writerow(row)


def write_bootstrap_csv(
    rows: list[BootstrapComparison],
    out_path: Path | str,
) -> None:
    cols = [
        "so_sanh",
        "nham_1_chenh_pct",
        "nham_1_ktc_2_5",
        "nham_1_ktc_97_5",
        "nham_3_chenh_pct",
        "nham_3_ktc_2_5",
        "nham_3_ktc_97_5",
    ]
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    "so_sanh": r.pair_name,
                    "nham_1_chenh_pct": f"{r.diff_fp1_obs:.2f}",
                    "nham_1_ktc_2_5": f"{r.ci_fp1_low:.2f}",
                    "nham_1_ktc_97_5": f"{r.ci_fp1_high:.2f}",
                    "nham_3_chenh_pct": f"{r.diff_fp3_obs:.2f}",
                    "nham_3_ktc_2_5": f"{r.ci_fp3_low:.2f}",
                    "nham_3_ktc_97_5": f"{r.ci_fp3_high:.2f}",
                }
            )


def write_evaluate_summary_md(
    single_rows: list[SingleMetricRow],
    combo_rows: list[ComboMetricRow],
    breakdown_by_dataset: dict[str, dict[str, int]],
    leak_rows: list[LeakDiagRow],
    bootstrap_rows: list[BootstrapComparison],
    out_path: Path | str,
) -> None:
    lines: list[str] = ["# Tóm tắt kết quả đánh giá (thiho evaluate)", ""]

    lines.append("## 1. Cấu hình đơn lẻ")
    lines.append("")
    lines.append("| Cấu hình | Tập | Nhầm 1 | Nhầm 3 | z < -2 (nhầm · bắt) | AUROC |")
    lines.append("|---|---|---|---|---|---|")
    for r in single_rows:
        lines.append(
            f"| {r.config_name} | {r.dataset_name} | "
            f"{r.caught_fp1}/{r.n_fake} ({r.caught_fp1_pct:.1f}%) | "
            f"{r.caught_fp3}/{r.n_fake} ({r.caught_fp3_pct:.1f}%) | "
            f"{r.z2_fp}/{r.n_genuine} · {r.z2_caught}/{r.n_fake} ({r.z2_caught_pct:.1f}%) | "
            f"{r.auroc:.5f} |"
        )
    lines.append("")

    if combo_rows:
        lines.append("## 2. Quy tắc kết hợp (ngưỡng z < -2 riêng từng mô hình)")
        lines.append("")
        lines.append("| Quy tắc | Tập | Nhầm · Bắt |")
        lines.append("|---|---|---|")
        for c in combo_rows:
            lines.append(
                f"| {c.rule_name} | {c.dataset_name} | "
                f"{c.fp}/{c.n_genuine} · {c.caught}/{c.n_fake} ({c.caught_pct:.1f}%) |"
            )
        lines.append("")

    if breakdown_by_dataset:
        lines.append("## 3. Phân rã số bộ giả bắt được giữa các mô hình")
        lines.append("")
        for ds_name, bd in breakdown_by_dataset.items():
            parts = [f"{k}: {v}" for k, v in bd.items()]
            lines.append(f"- **{ds_name}**: {', '.join(parts)}")
        lines.append("")

    if leak_rows:
        lines.append("## 4. Kiểm tra độ lệch theo việc người viết giả đã được học")
        lines.append("")
        lines.append("| Mô hình | Nhóm người viết giả | Số bộ giả | Bắt @ nhầm 1 | Bắt @ z < -2 |")
        lines.append("|---|---|---|---|---|")
        for lr in leak_rows:
            lines.append(
                f"| {lr.model_name} | {lr.group} | {lr.n_fake} | "
                f"{lr.caught_fp1} ({lr.caught_fp1_pct:.1f}%) | "
                f"{lr.z2_caught} ({lr.z2_caught_pct:.1f}%) |"
            )
        lines.append("")

    if bootstrap_rows:
        lines.append("## 5. Bootstrap theo sinh viên (KTC 95%)")
        lines.append("")
        lines.append("| So sánh | Nhầm 1: chênh / KTC 95% | Nhầm 3: chênh / KTC 95% |")
        lines.append("|---|---|---|")
        for br in bootstrap_rows:
            lines.append(
                f"| {br.pair_name} | {br.diff_fp1_obs:+.2f}% [{br.ci_fp1_low:+.2f}; {br.ci_fp1_high:+.2f}] | "
                f"{br.diff_fp3_obs:+.2f}% [{br.ci_fp3_low:+.2f}; {br.ci_fp3_high:+.2f}] |"
            )
        lines.append("")

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
