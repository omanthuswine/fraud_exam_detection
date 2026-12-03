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

    n_clear = sum(1 for v in verdicts if v.ket_luan == VERDICT_FLAGGED and v.muc == LEVEL_CLEAR)
    n_review = sum(1 for v in verdicts if v.ket_luan == VERDICT_FLAGGED and v.muc != LEVEL_CLEAR)
    n_clean = sum(1 for v in verdicts if v.ket_luan == VERDICT_CLEAN)
    n_other = len(verdicts) - n_clear - n_review - n_clean

    table_rows: list[str] = []
    for v in ordered:
        is_flagged = v.ket_luan == VERDICT_FLAGGED
        if is_flagged:
            kl_txt = "Nghi vấn rõ" if v.muc == LEVEL_CLEAR else "Cần xem thêm"
            r_m1, r_m2 = v.set_results.get("M1"), v.set_results.get("M2")
            dev = (
                r_m1.deviant_session if r_m1 else (
                    r_m2.deviant_session if r_m2 else (v.header_result.deviant_session if v.header_result else "")
                )
            )
            reasons = []
            if any((v.z_by_model.get(m) or 0.0) < -2.0 for m in ("M1", "M2")):
                reasons.append("Lệch nét tự luận")
            if v.z_hoten is not None and v.z_hoten < -2.0:
                reasons.append("Lệch họ tên/chữ ký")
            ly_do = "; ".join(reasons)
        else:
            kl_txt = "Bình thường" if v.ket_luan == VERDICT_CLEAN else v.ket_luan
            dev = "—"
            ly_do = ""

        row_cls = "row-flagged" if is_flagged else ""
        table_rows.append(
            f"""<tr class="{row_cls}">
              <td><code>{html.escape(v.mssv)}</code></td>
              <td>{html.escape(v.student)}</td>
              <td>{v.num_exams}</td>
              <td><strong>{html.escape(kl_txt)}</strong></td>
              <td>{html.escape(dev or '—')}</td>
              <td>{html.escape(ly_do)}</td>
            </tr>"""
        )

    review_targets = [v for v in ordered if v.ket_luan == VERDICT_FLAGGED]
    review_blocks: list[str] = []
    for v in review_targets:
        sv_exams = exams_by_sv.get(v.mssv, [])
        r_m1, r_m2 = v.set_results.get("M1"), v.set_results.get("M2")
        dev = (
            r_m1.deviant_session if r_m1 else (
                r_m2.deviant_session if r_m2 else (v.header_result.deviant_session if v.header_result else "")
            )
        )
        cards = []
        for ex in sv_exams:
            sess = html.escape(ex.ref.session)
            is_dev = ex.ref.session == dev
            hdr_b64 = _encode_img_b64(ex.header, max_width=420)
            prv_b64 = _encode_img_b64(ex.preview, max_width=520)
            hdr_tag = f'<img src="data:image/jpeg;base64,{hdr_b64}" class="hdr-img"/>' if hdr_b64 else '<div class="empty-img">Không có ảnh vùng tên</div>'
            prv_tag = f'<img src="data:image/jpeg;base64,{prv_b64}" class="work-img"/>' if prv_b64 else '<div class="empty-img">Không có bài tự luận</div>'
            cards.append(
                f"""<div class="exam-card {'deviant' if is_dev else ''}">
                  <div class="exam-title"><strong>{sess}</strong> {'<span class="badge-danger">Đợt nghi vấn</span>' if is_dev else ''}</div>
                  <div class="img-label">Họ tên &amp; Chữ ký</div>{hdr_tag}
                  <div class="img-label">Bài làm tự luận</div>{prv_tag}
                </div>"""
            )
        kl_txt = "Nghi vấn rõ" if v.muc == LEVEL_CLEAR else "Cần xem thêm"
        review_blocks.append(
            f"""<div class="student-panel">
              <h3>{html.escape(v.student)} — {kl_txt}</h3>
              <div class="exam-grid">{''.join(cards)}</div>
            </div>"""
        )

    review_html = "\n".join(review_blocks) or "<p>Không có hồ sơ nào cần xem lại.</p>"
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="utf-8"/>
  <title>Báo cáo đối chiếu chữ viết — {html.escape(class_name)}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif; margin: 28px auto; max-width: 1120px; padding: 0 20px; color: #18181b; background: #fafafa; line-height: 1.5; font-size: 14px; }}
    h1 {{ font-size: 20px; margin: 0 0 6px; }}
    h2 {{ font-size: 16px; margin: 26px 0 10px; }}
    h3 {{ font-size: 15px; margin: 0 0 12px; }}
    .meta {{ color: #71717a; font-size: 13px; margin-bottom: 18px; }}
    .summary {{ display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 20px; }}
    .stat {{ background: #fff; border: 1px solid #e4e4e7; border-radius: 8px; padding: 10px 16px; min-width: 130px; }}
    .stat b {{ display: block; font-size: 20px; }}
    .stat span {{ font-size: 12px; color: #71717a; }}
    table {{ width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #e4e4e7; }}
    th, td {{ border-bottom: 1px solid #e4e4e7; padding: 9px 12px; text-align: left; }}
    th {{ background: #f4f4f5; font-size: 12.5px; color: #52525b; }}
    .row-flagged {{ background: #fef2f2; }}
    .student-panel {{ background: #fff; border: 1px solid #e4e4e7; border-radius: 8px; padding: 16px; margin-bottom: 16px; }}
    .exam-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; }}
    .exam-card {{ border: 1px solid #e4e4e7; border-radius: 6px; padding: 10px; background: #fafafa; }}
    .exam-card.deviant {{ border-color: #dc2626; background: #fef2f2; }}
    .exam-title {{ margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center; }}
    .badge-danger {{ background: #dc2626; color: #fff; padding: 2px 7px; border-radius: 999px; font-size: 11px; }}
    .img-label {{ font-size: 11.5px; color: #71717a; margin: 8px 0 4px; text-transform: uppercase; }}
    .hdr-img, .work-img {{ width: 100%; height: auto; border: 1px solid #e4e4e7; background: #fff; border-radius: 4px; }}
    .empty-img {{ padding: 12px; background: #f4f4f5; color: #71717a; font-size: 12px; text-align: center; border-radius: 4px; }}
  </style>
</head>
<body>
  <h1>Báo cáo đối chiếu chữ viết — {html.escape(class_name)}</h1>
  <div class="meta">Thời gian xuất: {now_str} · Tổng số sinh viên: {len(verdicts)}</div>
  <div class="summary">
    <div class="stat"><b style="color:#b91c1c">{n_clear}</b><span>Nghi vấn rõ</span></div>
    <div class="stat"><b style="color:#b45309">{n_review}</b><span>Cần xem thêm</span></div>
    <div class="stat"><b style="color:#15803d">{n_clean}</b><span>Bình thường</span></div>
    <div class="stat"><b>{n_other}</b><span>Không đủ bài</span></div>
  </div>
  <h2>1. Hồ sơ cần kiểm tra</h2>
  {review_html}
  <h2>2. Danh sách toàn lớp</h2>
  <table>
    <thead><tr><th>MSSV</th><th>Sinh viên</th><th>Số đợt</th><th>Kết luận</th><th>Đợt nghi vấn</th><th>Lý do</th></tr></thead>
    <tbody>{''.join(table_rows)}</tbody>
  </table>
</body>
</html>"""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc, encoding="utf-8")
