"""Xuất báo cáo sản phẩm: Bảng CSV (UTF-8 BOM cho Excel), run.json và Báo cáo HTML trực quan."""

from __future__ import annotations

import base64
import csv
from datetime import datetime
import html
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

from thiho.config import Config
from thiho.essay_engine import LEVEL_CLEAR, VERDICT_CLEAN, VERDICT_FLAGGED, ClassDecision, Verdict
from thiho.preprocess import STATUS_LOW_TEXT, STATUS_ONLY_ONE, Exam


def sort_verdicts_for_report(verdicts: list[Verdict]) -> list[Verdict]:
    def _sort_key(v: Verdict) -> tuple[int, int, float, str]:
        z_ref = v.z_by_model.get("M1")
        if z_ref is None:
            z_ref = v.z_by_model.get("M2")
        if z_ref is None:
            z_ref = v.z_hoten
        z_val = float(z_ref) if z_ref is not None else 0.0

        if v.ket_luan == VERDICT_FLAGGED:
            return (0, 0 if v.muc == LEVEL_CLEAR else 1, z_val, v.mssv)
        if v.ket_luan == STATUS_LOW_TEXT:
            return (1, 0, 0.0, v.mssv)
        if v.ket_luan == STATUS_ONLY_ONE:
            return (3, 0, 0.0, v.mssv)
        return (2, 0, z_val, v.mssv)

    return sorted(verdicts, key=_sort_key)


def _fmt_float(val: float | None, digits: int = 2) -> str:
    return "" if val is None else f"{val:.{digits}f}"


def write_check_csv(
    verdicts: list[Verdict],
    out_path: Path | str,
    has_r0: bool = False,
    has_hoten: bool = False,
) -> None:
    ordered = sort_verdicts_for_report(verdicts)
    cols = [
        "sinh_vien", "mssv", "so_bai", "so_bai_du_chu", "ket_luan", "muc", "so_mo_hinh_bao",
        "z_M1", "z_M2", "z_M0",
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
    cols.extend(["bai_lech_nhat_M1", "bai_lech_nhat_M2"])
    if has_hoten:
        cols.append("bai_lech_nhat_hoten")
    cols.extend(["cap_thap_nhat_M1", "diem_bo_M1", "diem_bo_M2", "diem_tung_cap_M1", "trong_so_dung", "ghi_chu"])

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for v in ordered:
            r_m1, r_m2 = v.set_results.get("M1"), v.set_results.get("M2")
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
                "cap_thap_nhat_M1": f"{r_m1.lowest_pair[0]}-{r_m1.lowest_pair[1]}" if r_m1 else "",
                "diem_bo_M1": _fmt_float(r_m1.score if r_m1 else None, 3),
                "diem_bo_M2": _fmt_float(r_m2.score if r_m2 else None, 3),
                "diem_tung_cap_M1": "; ".join(f"{a}-{b}: {sc:.2f}" for a, b, sc in r_m1.pairs) if r_m1 else "",
                "trong_so_dung": "; ".join(v.weights_used[m] for m in ("M1", "M2", "M0", "R0") if m in v.weights_used),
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
    versions = {"python": sys.version.split()[0]}
    for mod_name in ("torch", "timm", "sklearn", "cv2", "numpy", "pymupdf"):
        try:
            versions[mod_name] = str(getattr(__import__(mod_name), "__version__", "unknown"))
        except Exception:
            pass

    stats_dict = {
        m: {
            "enough_students": dec.enough_students,
            "median": dec.median,
            "mad": dec.mad,
            "tau": dec.tau,
            "num_flagged": len(dec.flagged),
        }
        for m, dec in (decisions_by_model or {}).items()
    }
    payload: dict[str, Any] = {
        "config": cfg.to_dict(),
        "versions": versions,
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


def _encode_img_b64(gray: np.ndarray | None, max_width: int = 560) -> str | None:
    if gray is None or gray.size == 0:
        return None
    h, w = gray.shape[:2]
    if w > max_width:
        gray = cv2.resize(gray, (max_width, max(1, round(h * max_width / w))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", gray, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else None


def _render_student_cards(target_verdicts: list[Verdict], exams_by_sv: dict[str, list[Exam]]) -> str:
    blocks: list[str] = []
    for v in target_verdicts:
        sv_exams = exams_by_sv.get(v.mssv, [])
        dev_m1 = v.set_results["M1"].deviant_session if "M1" in v.set_results else None
        dev_m2 = v.set_results["M2"].deviant_session if "M2" in v.set_results else None
        dev_ht = v.header_result.deviant_session if v.header_result is not None else None

        cards_html: list[str] = []
        for ex in sv_exams:
            sess = html.escape(ex.ref.session)
            badges: list[str] = []
            if sess == dev_m1:
                badges.append('<span class="badge badge-danger">Lệch nhất M1</span>')
            if sess == dev_m2:
                badges.append('<span class="badge badge-danger">Lệch nhất M2</span>')
            if sess == dev_ht:
                badges.append('<span class="badge badge-danger">Lệch nhất Họ tên</span>')
            badges.append(
                f'<span class="badge badge-muted">Ít chữ ({ex.strokes} nét)</span>'
                if not ex.usable
                else f'<span class="badge badge-ok">{ex.strokes} nét</span>'
            )

            hdr_b64 = _encode_img_b64(ex.header, max_width=420)
            prv_b64 = _encode_img_b64(ex.preview, max_width=560)
            hdr_tag = (
                f'<img src="data:image/jpeg;base64,{hdr_b64}" alt="Vùng tên {sess}" class="hdr-img"/>'
                if hdr_b64 else '<div class="empty-img">Không có ảnh vùng tên</div>'
            )
            prv_tag = (
                f'<img src="data:image/jpeg;base64,{prv_b64}" alt="Bài làm {sess}" class="work-img"/>'
                if prv_b64 else '<div class="empty-img">Không có vùng bài làm chứa mực</div>'
            )
            cards_html.append(
                f"""
                <div class="exam-card {'deviant' if (sess == dev_m1 or sess == dev_m2 or sess == dev_ht) else ''}">
                  <div class="exam-title"><strong>{sess}</strong> {' '.join(badges)}</div>
                  <div class="img-label">Vùng họ tên / chữ ký đầu trang:</div>
                  {hdr_tag}
                  <div class="img-label">Vùng bài làm trang đầu:</div>
                  {prv_tag}
                </div>"""
            )

        z_parts = [f"z_{m} = {v.z_by_model[m]:.2f}" for m in ("M1", "M2", "M0", "R0") if v.z_by_model.get(m) is not None]
        if v.z_hoten is not None:
            z_parts.append(f"z_hoten = {v.z_hoten:.2f}")
        note_str = html.escape("; ".join(v.notes)) if v.notes else "Không có ghi chú"
        muc_str = f" ({html.escape(v.muc)})" if v.muc else ""
        blocks.append(
            f"""
            <div class="student-panel">
              <h3>{html.escape(v.student)} — <span class="verdict-inline">{html.escape(v.ket_luan)}{muc_str}</span></h3>
              <p class="meta-line">{' · '.join(z_parts)} | Ghi chú: {note_str}</p>
              <div class="exam-grid">{''.join(cards_html)}</div>
            </div>"""
        )
    return "\n".join(blocks)


def write_check_html(
    class_name: str,
    verdicts: list[Verdict],
    exams: list[Exam],
    decisions_by_model: dict[str, ClassDecision],
    out_path: Path | str,
    header_decision: ClassDecision | None = None,
) -> None:
    ordered = sort_verdicts_for_report(verdicts)
    exams_by_sv: dict[str, list[Exam]] = {}
    for ex in exams:
        exams_by_sv.setdefault(ex.ref.mssv, []).append(ex)

    models_present = [m for m in ("M1", "M2", "M0", "R0") if m in decisions_by_model]
    has_hoten = header_decision is not None
    counts = {
        VERDICT_FLAGGED: sum(1 for v in verdicts if v.ket_luan == VERDICT_FLAGGED),
        VERDICT_CLEAN: sum(1 for v in verdicts if v.ket_luan == VERDICT_CLEAN),
        STATUS_LOW_TEXT: sum(1 for v in verdicts if v.ket_luan == STATUS_LOW_TEXT),
        STATUS_ONLY_ONE: sum(1 for v in verdicts if v.ket_luan == STATUS_ONLY_ONE),
    }

    thresh_items: list[str] = []
    for m in models_present:
        d = decisions_by_model[m]
        if d.enough_students and d.tau is not None and d.median is not None and d.mad is not None:
            thresh_items.append(f"<li><strong>{m} (Tự luận)</strong>: ngưỡng τ = {d.tau:.3f} (trung vị = {d.median:.3f}, MAD = {d.mad:.3f})</li>")
        else:
            thresh_items.append(f"<li><strong>{m}</strong>: lớp dưới 10 sinh viên kiểm tra được, không đặt ngưỡng</li>")
    if header_decision is not None and header_decision.enough_students and header_decision.tau is not None:
        thresh_items.append(
            f"<li><strong>H1 (Họ tên / Ngày sinh / Chữ ký)</strong>: ngưỡng τ = {header_decision.tau:.3f} (trung vị = {header_decision.median:.3f}, MAD = {header_decision.mad:.3f})</li>"
        )

    z_headers = "".join(f"<th>z_{m} (hạng)</th>" for m in models_present) + ("<th>z_hoten (hạng)</th>" if has_hoten else "")
    table_rows: list[str] = []
    for v in ordered:
        z_cells: list[str] = []
        alert_attr = ' class="cell-alert"'
        for m in models_present:
            z_val, rnk = v.z_by_model.get(m), v.rank_by_model.get(m)
            if z_val is None:
                z_cells.append("<td>—</td>")
            else:
                attr = alert_attr if z_val < -2.0 else ""
                z_cells.append(f"<td{attr}>{z_val:.2f} <small>(#{rnk})</small></td>")
        if has_hoten:
            if v.z_hoten is None:
                z_cells.append("<td>—</td>")
            else:
                attr = alert_attr if v.z_hoten < -2.0 else ""
                z_cells.append(f"<td{attr}>{v.z_hoten:.2f} <small>(#{v.rank_hoten})</small></td>")

        r_m1, r_m2 = v.set_results.get("M1"), v.set_results.get("M2")
        dev_items = [f"{m}: {r.deviant_session}" for m, r in (("M1", r_m1), ("M2", r_m2)) if r is not None]
        if v.header_result is not None:
            dev_items.append(f"Họ tên: {v.header_result.deviant_session}")
        pair_str = (
            f"{r_m1.lowest_pair[0]} ↔ {r_m1.lowest_pair[1]} ({r_m1.lowest_pair_score:.2f})" if r_m1
            else (f"{r_m2.lowest_pair[0]} ↔ {r_m2.lowest_pair[1]} ({r_m2.lowest_pair_score:.2f})" if r_m2 else "—")
        )
        score_str = ", ".join(f"{m}: {r.score:.2f}" for m, r in (("M1", r_m1), ("M2", r_m2)) if r is not None) or "—"
        row_cls = "row-flagged" if v.ket_luan == VERDICT_FLAGGED else ""
        muc_txt = f" ({html.escape(v.muc)})" if v.muc else ""
        table_rows.append(
            f"""<tr class="{row_cls}">
              <td>{html.escape(v.student)}</td>
              <td>{v.num_usable_exams}/{v.num_exams}</td>
              <td><strong>{html.escape(v.ket_luan)}{muc_txt}</strong></td>
              {''.join(z_cells)}
              <td>{html.escape(score_str)}</td>
              <td>{html.escape(', '.join(dev_items) or '—')}</td>
              <td>{html.escape(pair_str)}</td>
              <td>{html.escape('; '.join(v.notes))}</td>
            </tr>"""
        )

    review_targets = [v for v in ordered if v.ket_luan in (VERDICT_FLAGGED, STATUS_LOW_TEXT)]
    review_html = _render_student_cards(review_targets, exams_by_sv) or "<p>Không có sinh viên nào bị báo hoặc thiếu chữ.</p>"

    ref_model = "M1" if "M1" in decisions_by_model else (models_present[0] if models_present else "H1")
    if ref_model == "H1":
        clean_top3 = sorted([v for v in verdicts if v.z_hoten is not None], key=lambda v: float(v.z_hoten or -999.0), reverse=True)[:3]
    else:
        clean_top3 = sorted([v for v in verdicts if v.z_by_model.get(ref_model) is not None], key=lambda v: float(v.z_by_model[ref_model] or -999.0), reverse=True)[:3]
    top3_html = _render_student_cards(clean_top3, exams_by_sv)
    models_label = ", ".join([*models_present, *(["H1 (z_hoten)"] if has_hoten else [])])
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="utf-8"/>
  <title>Báo cáo sàng lọc thi hộ — {html.escape(class_name)}</title>
  <style>
    body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 24px; color: #1e293b; background: #f8fafc; line-height: 1.5; }}
    h1, h2, h3 {{ color: #0f172a; }}
    .box {{ background: #ffffff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 16px 20px; margin-bottom: 20px; }}
    .guide {{ background: #eff6ff; border-color: #93c5fd; }}
    table {{ width: 100%; border-collapse: collapse; background: #fff; font-size: 14px; }}
    th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; vertical-align: top; }}
    th {{ background: #f1f5f9; }}
    .row-flagged {{ background: #fef2f2; }}
    .cell-alert {{ background: #fecaca; color: #991b1b; font-weight: 700; }}
    .student-panel {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 16px; margin-bottom: 18px; }}
    .exam-grid {{ display: flex; gap: 16px; flex-wrap: wrap; }}
    .exam-card {{ border: 1px solid #cbd5e1; border-radius: 6px; padding: 10px; width: 320px; background: #f8fafc; }}
    .exam-card.deviant {{ border: 2px solid #dc2626; background: #fff5f5; }}
    .exam-title {{ margin-bottom: 8px; }}
    .badge {{ display: inline-block; padding: 2px 6px; border-radius: 4px; font-size: 12px; margin-left: 4px; }}
    .badge-danger {{ background: #dc2626; color: #fff; }}
    .badge-ok {{ background: #e2e8f0; color: #334155; }}
    .badge-muted {{ background: #fef3c7; color: #92400e; }}
    .img-label {{ font-size: 12px; color: #475569; margin: 6px 0 4px; }}
    .hdr-img, .work-img {{ width: 100%; height: auto; border: 1px solid #cbd5e1; background: #fff; }}
    .empty-img {{ padding: 14px; background: #f1f5f9; color: #64748b; font-size: 12px; text-align: center; }}
    .meta-line {{ color: #475569; font-size: 13px; margin-top: 4px; }}
  </style>
</head>
<body>
  <h1>Báo cáo sàng lọc chữ viết tay — Lớp {html.escape(class_name)}</h1>
  <div class="box">
    <p><strong>Thời gian xuất:</strong> {now_str} | <strong>Mô hình đã chạy:</strong> {models_label}</p>
    <p><strong>Tổng hợp ({len(verdicts)} sinh viên):</strong>
      CÓ THỂ THI HỘ: <strong>{counts[VERDICT_FLAGGED]}</strong> ·
      Không thi hộ: <strong>{counts[VERDICT_CLEAN]}</strong> ·
      Không đủ chữ: <strong>{counts[STATUS_LOW_TEXT]}</strong> ·
      Chỉ có 1 bài: <strong>{counts[STATUS_ONLY_ONE]}</strong>
    </p>
    <ul>{''.join(thresh_items)}</ul>
  </div>
  <div class="box guide">
    <h2>Cách đọc báo cáo</h2>
    <p>Chỉ số <strong>z</strong> đo mức độ lệch chữ viết giữa các đợt thi của sinh viên so với trung vị lớp; khi <strong>z &lt; −2.0</strong> mô hình gắn cờ nghi vấn.<br/>
    Mức <strong>"Rõ"</strong> nghĩa là nhiều mô hình độc lập cùng báo; mức <strong>"Cần xem"</strong> là chỉ 1 nhánh báo để người duyệt đối chiếu ảnh trực quan bên dưới.</p>
  </div>
  <h2>1. Bảng kết quả toàn lớp</h2>
  <table>
    <thead><tr><th>Sinh viên</th><th>Bài đủ chữ</th><th>Kết luận</th>{z_headers}<th>Điểm bộ</th><th>Bài lệch nhất</th><th>Cặp thấp nhất</th><th>Ghi chú</th></tr></thead>
    <tbody>{''.join(table_rows)}</tbody>
  </table>
  <h2>2. Hồ sơ cần xem lại</h2>
  {review_html}
  <h2>3. Giống nhau nhất trong lớp (mốc đối chiếu theo {ref_model})</h2>
  {top3_html}
</body>
</html>"""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc, encoding="utf-8")
