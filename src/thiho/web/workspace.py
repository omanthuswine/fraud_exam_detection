from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import io
import json
from pathlib import Path
import shutil
import threading
import time
import uuid

import cv2
import numpy as np
import torch

from thiho.config import Config, load_config
from thiho.essay_engine import (
    ExamFeatures,
    FeatureCache,
    LoadedWeights,
    ModelRouter,
    PairScorer,
    Verdict,
    build_scorer,
    combine_verdicts,
    extract_features,
    load_checkpoint,
    score_real_class,
    select_pool_indices,
)
from thiho.header_engine import extract_header_fields, score_class_headers
from thiho.ingest import (
    analyze_batch_pdfs,
    commit_batch_pages,
    import_archive_to_class,
    import_folder_to_class,
    sanitize_slug,
)
from thiho.preprocess import (
    STATUS_TESTABLE,
    ExamRef,
    load_exams,
    read_gray_image,
    render_pdf_gray,
    scan_class,
)
from thiho.report import sort_verdicts_for_report, write_check_csv, write_check_html, write_run_json


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class JobManager:
    def __init__(self, max_workers: int = 2) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}
        self._max_workers = max_workers
        self._pool: ThreadPoolExecutor | None = None

    def create_job(self, kind: str, class_id: str, title: str) -> str:
        job_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._jobs[job_id] = {
                "job_id": job_id,
                "kind": kind,
                "class_id": class_id,
                "title": title,
                "status": "running",
                "progress": 2,
                "message": "Đang khởi tạo tác vụ...",
                "started_at": time.time(),
                "finished_at": None,
                "result": None,
                "error": None,
            }
        return job_id

    def update(self, job_id: str, progress: int, message: str) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id]["progress"] = int(max(0, min(100, progress)))
                self._jobs[job_id]["message"] = message

    def finish(self, job_id: str, result: dict | None = None) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id]["status"] = "completed"
                self._jobs[job_id]["progress"] = 100
                self._jobs[job_id]["message"] = "Hoàn tất!"
                self._jobs[job_id]["finished_at"] = time.time()
                self._jobs[job_id]["result"] = result or {}

    def fail(self, job_id: str, error_msg: str) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id]["status"] = "failed"
                self._jobs[job_id]["message"] = f"Lỗi: {error_msg}"
                self._jobs[job_id]["finished_at"] = time.time()
                self._jobs[job_id]["error"] = error_msg

    def submit(self, job_id: str, fn, *args, **kwargs) -> None:
        def _wrapped():
            try:
                res = fn(*args, **kwargs)
                self.finish(job_id, res)
            except Exception as exc:
                self.fail(job_id, str(exc))

        with self._lock:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=self._max_workers)
            pool = self._pool
        pool.submit(_wrapped)

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            out = dict(job)
            end_t = out["finished_at"] or time.time()
            out["elapsed_sec"] = round(end_t - out["started_at"], 1)
            return out

    def list_for_class(self, class_id: str) -> list[dict]:
        with self._lock:
            ids = [jid for jid, j in self._jobs.items() if j["class_id"] == class_id]
        return [self.get(jid) for jid in reversed(ids) if self.get(jid) is not None]


class WorkspaceManager:
    def __init__(
        self,
        root_dir: Path | str = "app_data",
        weights_dir: Path | str = "weights",
        cache_root: Path | str = ".cache",
        cfg: Config | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.classes_dir = self.root_dir / "classes"
        self.classes_dir.mkdir(parents=True, exist_ok=True)
        self.weights_dir = Path(weights_dir)
        self.cache_root = Path(cache_root)
        self.cfg = cfg or load_config()
        self.jobs = JobManager(max_workers=2)
        self._review_lock = threading.Lock()

    def discover_weights(self) -> dict[str, list[Path]]:
        wdir = self.weights_dir
        found: dict[str, list[Path]] = {}
        m1 = [wdir / "m1_hoc_dev.pth", wdir / "m1_hoc_test.pth"]
        if all(p.is_file() and p.with_suffix(".json").is_file() for p in m1):
            found["M1"] = m1

        m2 = [wdir / f"m2_tru_{g}.pth" for g in range(4)]
        if all(p.is_file() and p.with_suffix(".json").is_file() for p in m2):
            found["M2"] = m2

        m0 = [wdir / "m0_cvl.pth"]
        if all(p.is_file() and p.with_suffix(".json").is_file() for p in m0):
            found["M0"] = m0

        h1 = [wdir / "h1_hoc_dev.pth", wdir / "h1_hoc_test.pth"]
        if all(p.is_file() and p.with_suffix(".json").is_file() for p in h1):
            found["H1"] = h1
        return found

    def class_path(self, class_id: str) -> Path:
        safe = sanitize_slug(class_id)
        return self.classes_dir / safe

    def list_classes(self) -> list[dict]:
        items: list[dict] = []
        for d in sorted(self.classes_dir.iterdir()):
            meta_f = d / "meta.json"
            if not d.is_dir() or not meta_f.is_file():
                continue
            meta = json.loads(meta_f.read_text(encoding="utf-8"))
            summary = self._summarize_class_files(d)
            meta.update(summary)
            items.append(meta)
        items.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return items

    def create_class(self, name: str, course_code: str = "", semester: str = "") -> dict:
        clean_title = name.strip()
        if not clean_title:
            raise ValueError("Tên lớp không được để trống")
        base_id = sanitize_slug(clean_title)[:28]
        class_id = f"{base_id}_{uuid.uuid4().hex[:6]}"
        cdir = self.classes_dir / class_id
        (cdir / "exams").mkdir(parents=True, exist_ok=True)
        (cdir / "batches").mkdir(parents=True, exist_ok=True)
        (cdir / "outputs").mkdir(parents=True, exist_ok=True)

        meta = {
            "id": class_id,
            "name": clean_title,
            "course_code": course_code.strip(),
            "semester": semester.strip(),
            "created_at": _now_iso(),
            "last_run_at": None,
        }
        (cdir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        (cdir / "reviews.json").write_text("{}", encoding="utf-8")
        meta.update(self._summarize_class_files(cdir))
        return meta

    def delete_class(self, class_id: str) -> None:
        cdir = self.class_path(class_id)
        if not cdir.is_dir():
            raise FileNotFoundError("Không tìm thấy lớp")
        shutil.rmtree(cdir)

    def get_class(self, class_id: str) -> dict:
        cdir = self.class_path(class_id)
        meta_f = cdir / "meta.json"
        if not meta_f.is_file():
            raise FileNotFoundError(f"Không tìm thấy lớp: {class_id}")
        meta = json.loads(meta_f.read_text(encoding="utf-8"))
        meta.update(self._summarize_class_files(cdir))
        meta["roster"] = self._build_roster(cdir / "exams")
        meta["batches"] = self.list_batches(class_id)
        return meta

    def _summarize_class_files(self, cdir: Path) -> dict:
        exams_dir = cdir / "exams"
        refs = scan_class(exams_dir) if exams_dir.is_dir() else []
        students = sorted({r.mssv for r in refs})
        sessions = sorted({r.session for r in refs})
        detail_f = cdir / "outputs" / "results_detail.json"
        has_results = detail_f.is_file()
        flagged_clear = 0
        flagged_review = 0
        reviewed_count = 0

        reviews = self.get_reviews_raw(cdir)
        for rv in reviews.values():
            if rv.get("decision") in ("confirmed", "cleared"):
                reviewed_count += 1

        if has_results:
            try:
                data = json.loads(detail_f.read_text(encoding="utf-8"))
                for row in data.get("students", []):
                    if row.get("ket_luan") == "CÓ THỂ THI HỘ":
                        if row.get("muc") == "Rõ":
                            flagged_clear += 1
                        else:
                            flagged_review += 1
            except Exception:
                pass

        return {
            "num_students": len(students),
            "num_exams": len(refs),
            "sessions": sessions,
            "has_results": has_results,
            "flagged_clear": flagged_clear,
            "flagged_review": flagged_review,
            "reviewed_count": reviewed_count,
        }

    def _build_roster(self, exams_dir: Path) -> list[dict]:
        if not exams_dir.is_dir():
            return []
        refs = scan_class(exams_dir)
        by_sv: dict[str, dict] = {}
        for r in refs:
            rec = by_sv.setdefault(
                r.mssv,
                {"mssv": r.mssv, "student": r.student, "sessions": []},
            )
            rec["sessions"].append(r.session)
        out = list(by_sv.values())
        for item in out:
            item["sessions"] = sorted(item["sessions"])
        out.sort(key=lambda x: x["mssv"])
        return out

    # ------------------- NHẬP LIỆU & TÁCH XẤP PDF -------------------

    def import_zip(self, class_id: str, zip_path: Path) -> dict:
        cdir = self.class_path(class_id)
        tmp_dir = cdir / "batches" / f"_tmp_zip_{uuid.uuid4().hex[:8]}"
        return import_archive_to_class(zip_path, cdir / "exams", tmp_dir)

    def import_local_folder(self, class_id: str, folder_path: str) -> dict:
        cdir = self.class_path(class_id)
        src = Path(folder_path)
        if not src.is_Absolute() if hasattr(src, "is_Absolute") else not src.is_absolute():
            src = (Path.cwd() / src).resolve()
        return import_folder_to_class(src, cdir / "exams")

    def start_batch_pdf_analysis(self, class_id: str, session_name: str, saved_pdfs: list[Path]) -> tuple[str, str]:
        cdir = self.class_path(class_id)
        batch_id = f"{sanitize_slug(session_name)}_{uuid.uuid4().hex[:8]}"
        batch_json = cdir / "batches" / f"{batch_id}.json"
        job_id = self.jobs.create_job(
            kind="analyze_pdf",
            class_id=class_id,
            title=f"Đọc & nhận diện MSSV đợt '{session_name}'",
        )

        def _task():
            def _prog(done: int, total: int, msg: str):
                pct = int(round(5 + 90 * done / max(total, 1)))
                self.jobs.update(job_id, pct, msg)

            exams_dir = cdir / "exams"
            known_mssvs = {r.mssv for r in scan_class(exams_dir)} if exams_dir.is_dir() else set()
            items = analyze_batch_pdfs(
                saved_pdfs,
                self.cfg,
                progress_cb=_prog,
                known_mssvs=known_mssvs,
                weights_dir=self.weights_dir,
            )
            payload = {
                "batch_id": batch_id,
                "session_name": sanitize_slug(session_name),
                "created_at": _now_iso(),
                "status": "pending_review",
                "total_pages": len(items),
                "needs_review_count": sum(1 for it in items if it.needs_review and not it.skip),
                "skipped_count": sum(1 for it in items if it.skip),
                "pages": [it.to_dict() for it in items],
            }
            batch_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            return {
                "batch_id": batch_id,
                "total_pages": len(items),
                "needs_review_count": payload["needs_review_count"],
            }

        self.jobs.submit(job_id, _task)
        return job_id, batch_id

    def list_batches(self, class_id: str) -> list[dict]:
        cdir = self.class_path(class_id)
        bdir = cdir / "batches"
        if not bdir.is_dir():
            return []
        out: list[dict] = []
        for jf in sorted(bdir.glob("*.json"), reverse=True):
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
                out.append(
                    {
                        "batch_id": data["batch_id"],
                        "session_name": data["session_name"],
                        "created_at": data.get("created_at"),
                        "status": data.get("status", "pending_review"),
                        "total_pages": data.get("total_pages", 0),
                        "needs_review_count": data.get("needs_review_count", 0),
                    }
                )
            except Exception:
                continue
        return out

    def get_batch(self, class_id: str, batch_id: str) -> dict:
        cdir = self.class_path(class_id)
        jf = cdir / "batches" / f"{sanitize_slug(batch_id)}.json"
        if not jf.is_file():
            raise FileNotFoundError(f"Không tìm thấy lô tách PDF: {batch_id}")
        return json.loads(jf.read_text(encoding="utf-8"))

    def commit_batch(
        self,
        class_id: str,
        batch_id: str,
        session_name: str,
        pages_update: list[dict],
        student_names: dict[str, str] | None = None,
    ) -> dict:
        cdir = self.class_path(class_id)
        jf = cdir / "batches" / f"{sanitize_slug(batch_id)}.json"
        if not jf.is_file():
            raise FileNotFoundError(f"Không tìm thấy lô tách PDF: {batch_id}")

        batch_data = json.loads(jf.read_text(encoding="utf-8"))
        by_id = {p["item_id"]: p for p in batch_data["pages"]}
        for upd in pages_update:
            iid = upd.get("item_id")
            if iid in by_id:
                by_id[iid]["assigned_mssv"] = str(upd.get("assigned_mssv", "")).strip()
                by_id[iid]["skip"] = bool(upd.get("skip", False))

        merged_pages = list(by_id.values())
        res = commit_batch_pages(
            class_dir=cdir / "exams",
            session_name=session_name or batch_data["session_name"],
            page_mappings=merged_pages,
            student_names=student_names,
        )
        batch_data["pages"] = merged_pages
        batch_data["status"] = "committed"
        batch_data["committed_at"] = _now_iso()
        batch_data["needs_review_count"] = 0
        jf.write_text(json.dumps(batch_data, ensure_ascii=False), encoding="utf-8")
        return res

    # ------------------- CHẠY RÀ SOÁT AI NGẦM -------------------

    def start_check_job(self, class_id: str, mode: str = "auto") -> str:
        cdir = self.class_path(class_id)
        refs = scan_class(cdir / "exams")
        if not refs:
            raise ValueError("Lớp chưa có bài thi nào để chấm. Vui lòng nạp PDF hoặc ZIP trước.")

        weights = self.discover_weights()
        if mode == "header_only":
            weights = {k: v for k, v in weights.items() if k == "H1"}
        elif mode == "essay_only":
            weights = {k: v for k, v in weights.items() if k in ("M1", "M2", "M0")}

        if not weights:
            raise ValueError(f"Không tìm thấy bộ trọng số phù hợp trong {self.weights_dir}")

        job_id = self.jobs.create_job(
            kind="run_check",
            class_id=class_id,
            title="Đối chiếu chữ viết toàn lớp",
        )

        def _task():
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.jobs.update(job_id, 8, f"Đang đọc, căn phẳng và phân loại {len(refs)} bài thi...")
            exam_cache = self.cache_root / "exams"
            feat_cache = FeatureCache(self.cache_root / "features")
            exams = load_exams(refs, self.cfg, exam_cache_dir=exam_cache)

            # Tự động nhận diện loại đề của lớp dựa trên cấu trúc phiếu và lượng nét chữ thực tế
            all_stypes = {st for ex in exams for st in ex.sheet_types}
            pool_indices = select_pool_indices(exams, pool_mode="all", split_mssvs=None)
            usable_by_sv: dict[str, int] = {}
            for ex in exams:
                if ex.usable:
                    usable_by_sv[ex.ref.mssv] = usable_by_sv.get(ex.ref.mssv, 0) + 1
            num_essay_testable = sum(1 for c in usable_by_sv.values() if c >= 2)
            has_usable_essays = len(pool_indices) >= 2 and num_essay_testable >= 1

            if not has_usable_essays:
                detected_label = "Đề thuần trắc nghiệm / không đủ chữ tự luận"
                essay_models: list[str] = []
            elif "tracnghiem" in all_stypes or "gop" in all_stypes:
                detected_label = "Kết hợp Trắc nghiệm & Tự luận"
                essay_models = [m for m in ("M1", "M2", "M0") if m in weights]
            else:
                detected_label = "Đề Tự luận"
                essay_models = [m for m in ("M1", "M2", "M0") if m in weights]

            scorers_by_model: dict[str, PairScorer] = {}
            loaded_by_model: dict[str, list[LoadedWeights]] = {}

            if essay_models:
                for idx_m, m_name in enumerate(essay_models):
                    pct = 20 + int(45 * idx_m / max(len(essay_models), 1))
                    self.jobs.update(
                        job_id,
                        pct,
                        f"Phát hiện {detected_label} — đang phân tích nét chữ bài làm ({idx_m + 1}/{len(essay_models)})...",
                    )
                    w_list = [load_checkpoint(p, device=device, expected_model=m_name) for p in weights[m_name]]
                    loaded_by_model[m_name] = w_list
                    router = ModelRouter(model_name=m_name, weights_list=w_list)
                    feats_by_key: dict[str, ExamFeatures] = {
                        w_key: extract_features(exams, w_obj, self.cfg, cache=feat_cache)
                        for w_key, w_obj in router.all_weights.items()
                    }
                    scorers_by_model[m_name] = build_scorer(
                        exams=exams,
                        feats_by_weight_key=feats_by_key,
                        pool_indices=pool_indices,
                        router=router,
                        cfg=self.cfg,
                    )
                self.jobs.update(job_id, 68, "Đang tính độ lệch chữ viết bài làm trong lớp...")
            else:
                self.jobs.update(job_id, 45, f"Phát hiện {detected_label} — chuyển sang đối chiếu Họ tên & Chữ ký...")

            students_info, statuses, results_by_model, decisions_by_model, weights_used = score_real_class(
                exams, scorers_by_model, self.cfg
            )

            header_class_res = None
            h1_loaded: list[LoadedWeights] = []
            if "H1" in weights:
                self.jobs.update(job_id, 80, "Đang tách sạch và đối chiếu Họ tên, Ngày sinh, Chữ ký đầu trang...")
                h1_loaded = [load_checkpoint(p, device=device, expected_model="H1") for p in weights["H1"]]
                header_class_res = score_class_headers(
                    exams=exams,
                    h1_weights=h1_loaded,
                    half_split=None,
                    cfg=self.cfg,
                )

            if not decisions_by_model and header_class_res is None:
                raise ValueError("Không đủ dữ liệu bài làm tự luận cũng như thiếu mô hình đối chiếu Họ tên/Chữ ký")

            self.jobs.update(job_id, 92, "Đang tổng hợp kết luận & xuất ảnh đối chiếu...")
            verdicts = combine_verdicts(
                students=students_info,
                statuses=statuses,
                decisions_by_model=decisions_by_model,
                results_by_model=results_by_model,
                weights_used_by_model=weights_used,
                header_class_res=header_class_res,
            )

            out_dir = cdir / "outputs"
            out_dir.mkdir(parents=True, exist_ok=True)
            write_check_csv(verdicts, out_dir / "ket_qua.csv", has_r0=False, has_hoten=bool(h1_loaded))
            write_check_html(
                class_name=cdir.name,
                verdicts=verdicts,
                exams=exams,
                decisions_by_model=decisions_by_model,
                out_path=out_dir / "bao_cao.html",
                header_decision=(header_class_res.decision if header_class_res else None),
            )

            weight_hashes = {
                m: {w.name: w.sha256 for w in w_list}
                for m, w_list in loaded_by_model.items()
            }
            if h1_loaded:
                weight_hashes["H1"] = {w.name: w.sha256 for w in h1_loaded}
            num_testable = sum(1 for st in statuses.values() if st == STATUS_TESTABLE)
            write_run_json(
                out_path=out_dir / "run.json",
                cfg=self.cfg,
                device_str=str(device),
                pool_mode="all",
                num_testable=num_testable,
                weight_hashes=weight_hashes,
                decisions_by_model=decisions_by_model,
            )

            self._save_detailed_ui_bundle(
                cdir=cdir,
                verdicts=verdicts,
                exams=exams,
                decisions_by_model=decisions_by_model,
                header_class_res=header_class_res,
                device_str=str(device),
                mode=mode,
            )

            meta_f = cdir / "meta.json"
            if meta_f.is_file():
                meta = json.loads(meta_f.read_text(encoding="utf-8"))
                meta["last_run_at"] = _now_iso()
                meta["last_run_mode"] = mode
                meta["detected_exam_label"] = detected_label
                meta_f.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

            return {"num_students": len(verdicts), "detected_exam_label": detected_label}

        self.jobs.submit(job_id, _task)
        return job_id

    def _save_detailed_ui_bundle(
        self,
        cdir: Path,
        verdicts: list[Verdict],
        exams: list,
        decisions_by_model: dict,
        header_class_res,
        device_str: str,
        mode: str,
    ) -> None:
        out_dir = cdir / "outputs"
        prv_dir = out_dir / "previews"
        prv_dir.mkdir(parents=True, exist_ok=True)

        exams_by_sv: dict[str, list] = {}
        for ex in exams:
            exams_by_sv.setdefault(ex.ref.mssv, []).append(ex)
            if ex.header is not None and ex.header.size > 0:
                cv2.imwrite(
                    str(prv_dir / f"{ex.ref.mssv}_{ex.ref.session}_hdr.jpg"),
                    ex.header,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 85],
                )
            if ex.preview is not None and ex.preview.size > 0:
                cv2.imwrite(
                    str(prv_dir / f"{ex.ref.mssv}_{ex.ref.session}_work.jpg"),
                    ex.preview,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 82],
                )

        ordered = sort_verdicts_for_report(verdicts)
        rows_json: list[dict] = []

        for v in ordered:
            sv_exams = exams_by_sv.get(v.mssv, [])
            exams_meta = []
            for ex in sv_exams:
                # Đếm số trang file gốc
                n_raw_pages = max(len(ex.sheet_types), 1)
                exams_meta.append(
                    {
                        "session": ex.ref.session,
                        "strokes": ex.strokes,
                        "usable": ex.usable,
                        "num_pages": n_raw_pages,
                        "sheet_types": ex.sheet_types,
                        "has_header": bool(ex.header is not None and ex.header.size > 0),
                        "has_work_preview": bool(ex.preview is not None and ex.preview.size > 0),
                        "notes": ex.notes,
                    }
                )

            pairs_m1 = (
                [{"a": a, "b": b, "score": round(sc, 3)} for a, b, sc in v.set_results["M1"].pairs]
                if "M1" in v.set_results
                else []
            )
            pairs_m2 = (
                [{"a": a, "b": b, "score": round(sc, 3)} for a, b, sc in v.set_results["M2"].pairs]
                if "M2" in v.set_results
                else []
            )
            pairs_ht = (
                [{"a": a, "b": b, "score": round(sc, 3)} for a, b, sc in v.header_result.pairs]
                if v.header_result is not None
                else []
            )

            dev_m1 = v.set_results["M1"].deviant_session if "M1" in v.set_results else None
            dev_m2 = v.set_results["M2"].deviant_session if "M2" in v.set_results else None
            dev_ht = v.header_result.deviant_session if v.header_result is not None else None
            low_pair_m1 = list(v.set_results["M1"].lowest_pair) if "M1" in v.set_results else None
            low_pair_ht = list(v.header_result.lowest_pair) if v.header_result is not None else None

            rows_json.append(
                {
                    "student": v.student,
                    "mssv": v.mssv,
                    "num_exams": v.num_exams,
                    "num_usable_exams": v.num_usable_exams,
                    "ket_luan": v.ket_luan,
                    "muc": v.muc,
                    "so_mo_hinh_bao": v.so_mo_hinh_bao,
                    "z_M1": round(v.z_by_model["M1"], 2) if v.z_by_model.get("M1") is not None else None,
                    "z_M2": round(v.z_by_model["M2"], 2) if v.z_by_model.get("M2") is not None else None,
                    "z_M0": round(v.z_by_model["M0"], 2) if v.z_by_model.get("M0") is not None else None,
                    "z_hoten": round(v.z_hoten, 2) if v.z_hoten is not None else None,
                    "rank_M1": v.rank_by_model.get("M1"),
                    "rank_M2": v.rank_by_model.get("M2"),
                    "rank_M0": v.rank_by_model.get("M0"),
                    "rank_hoten": v.rank_hoten,
                    "deviant_M1": dev_m1,
                    "deviant_M2": dev_m2,
                    "deviant_hoten": dev_ht,
                    "lowest_pair_M1": low_pair_m1,
                    "lowest_pair_hoten": low_pair_ht,
                    "pairs_M1": pairs_m1,
                    "pairs_M2": pairs_m2,
                    "pairs_hoten": pairs_ht,
                    "notes": v.notes,
                    "exams": exams_meta,
                }
            )

        thresholds = {
            m: {
                "median": round(dec.median, 3) if dec.median is not None else None,
                "mad": round(dec.mad, 3) if dec.mad is not None else None,
                "tau": round(dec.tau, 3) if dec.tau is not None else None,
            }
            for m, dec in decisions_by_model.items()
        }
        if header_class_res is not None:
            hd = header_class_res.decision
            thresholds["H1"] = {
                "median": round(hd.median, 3) if hd.median is not None else None,
                "mad": round(hd.mad, 3) if hd.mad is not None else None,
                "tau": round(hd.tau, 3) if hd.tau is not None else None,
            }

        bundle = {
            "generated_at": _now_iso(),
            "device": device_str,
            "mode": mode,
            "thresholds": thresholds,
            "students": rows_json,
        }
        (out_dir / "results_detail.json").write_text(
            json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # ------------------- KẾT QUẢ, ẢNH SIDE-BY-SIDE & PHÁN QUYẾT GIẢNG VIÊN -------------------

    def get_reviews_raw(self, cdir: Path) -> dict[str, dict]:
        rf = cdir / "reviews.json"
        if not rf.is_file():
            return {}
        try:
            return json.loads(rf.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def get_results(self, class_id: str) -> dict:
        cdir = self.class_path(class_id)
        detail_f = cdir / "outputs" / "results_detail.json"
        if not detail_f.is_file():
            raise FileNotFoundError("Lớp chưa có kết quả chấm")
        bundle = json.loads(detail_f.read_text(encoding="utf-8"))
        reviews = self.get_reviews_raw(cdir)
        for st in bundle.get("students", []):
            rv = reviews.get(st["mssv"], {"decision": "pending", "note": "", "updated_at": None})
            st["review"] = rv
        return bundle

    def save_review(self, class_id: str, mssv: str, decision: str, note: str) -> dict:
        if decision not in ("pending", "confirmed", "cleared"):
            raise ValueError("Trạng thái duyệt không hợp lệ")
        cdir = self.class_path(class_id)
        rf = cdir / "reviews.json"
        with self._review_lock:
            reviews = self.get_reviews_raw(cdir)
            entry = {
                "decision": decision,
                "note": note.strip(),
                "updated_at": _now_iso(),
            }
            reviews[mssv] = entry
            rf.write_text(json.dumps(reviews, ensure_ascii=False, indent=2), encoding="utf-8")
        return entry

    def _find_exam_ref(self, class_id: str, mssv: str, session: str) -> ExamRef:
        cdir = self.class_path(class_id)
        for r in scan_class(cdir / "exams"):
            if r.mssv == mssv and r.session == session:
                return r
        raise FileNotFoundError(f"Không tìm thấy bài thi {mssv} / {session}")

    def get_preview_jpeg(self, class_id: str, mssv: str, session: str, kind: str) -> bytes:
        cdir = self.class_path(class_id)
        suffix = "hdr" if kind == "header" else "work"
        p = cdir / "outputs" / "previews" / f"{mssv}_{session}_{suffix}.jpg"
        if not p.is_file():
            raise FileNotFoundError("Không có ảnh cắt cho vùng này")
        return p.read_bytes()

    def get_clean_strips_png(self, class_id: str, mssv: str, session: str) -> bytes:
        """ Ghép các mảnh chữ sạch mà nhánh H1 đã trích (Họ tên, Ngày sinh, Chữ ký) thành 1 ảnh trực quan."""
        cdir = self.class_path(class_id)
        hdr_p = cdir / "outputs" / "previews" / f"{mssv}_{session}_hdr.jpg"
        if not hdr_p.is_file():
            raise FileNotFoundError("Không có ảnh vùng thông tin đầu trang")
        hdr = read_gray_image(hdr_p)
        hf = extract_header_fields(hdr)
        slots = [("name", "Ho ten"), ("dob", "Ngay sinh"), ("sig", "Chu ky")]
        panels: list[np.ndarray] = []
        for key, label in slots:
            crop = hf.fields.get(key)
            if crop is None:
                continue
            inv = 255 - crop  # Chữ đen trên nền trắng cho dễ nhìn mắt thường
            ch, cw = inv.shape[:2]
            canvas = np.full((ch + 28, max(cw + 20, 140)), 255, dtype=np.uint8)
            cv2.putText(canvas, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 90, 1, cv2.LINE_AA)
            canvas[22 : 22 + ch, 10 : 10 + cw] = inv
            panels.append(canvas)

        if not panels:
            blank = np.full((60, 260), 245, dtype=np.uint8)
            ok, buf = cv2.imencode(".png", blank)
            return buf.tobytes() if ok else b""

        max_w = max(p.shape[1] for p in panels)
        padded = []
        for p in panels:
            pad_r = max_w - p.shape[1]
            if pad_r > 0:
                p = np.pad(p, ((0, 0), (0, pad_r)), constant_values=255)
            sep = np.full((6, max_w), 230, dtype=np.uint8)
            padded.extend([p, sep])
        merged = np.vstack(padded[:-1])
        ok, buf = cv2.imencode(".png", merged)
        return buf.tobytes() if ok else b""

    def get_full_page_jpeg(self, class_id: str, mssv: str, session: str, page_idx: int) -> tuple[bytes, int]:
        cdir = self.class_path(class_id)
        cache_dir = cdir / "outputs" / "page_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        ref = self._find_exam_ref(class_id, mssv, session)

        # Render tất cả các trang của bài này một lần vào cache
        existing = sorted(cache_dir.glob(f"{mssv}_{session}_p*.jpg"))
        if not existing:
            pages: list[np.ndarray] = []
            for f in ref.files:
                if f.suffix.lower() == ".pdf":
                    pages.extend(render_pdf_gray(f, dpi=150, prefer_pdftoppm=True))
                else:
                    im = read_gray_image(f)
                    if im is not None:
                        pages.append(im)
            for idx, pg in enumerate(pages):
                h, w = pg.shape[:2]
                if w > 1100:
                    nh = max(1, int(round(h * 1100.0 / w)))
                    pg = cv2.resize(pg, (1100, nh), interpolation=cv2.INTER_AREA)
                cv2.imwrite(
                    str(cache_dir / f"{mssv}_{session}_p{idx:02d}.jpg"),
                    pg,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 82],
                )
            existing = sorted(cache_dir.glob(f"{mssv}_{session}_p*.jpg"))

        if not existing:
            raise FileNotFoundError("Không đọc được trang bài thi")
        clamped = max(0, min(page_idx, len(existing) - 1))
        return existing[clamped].read_bytes(), len(existing)

    def export_reviewed_csv_bytes(self, class_id: str) -> bytes:
        bundle = self.get_results(class_id)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "MSSV",
                "Sinh_vien",
                "So_dot_thi",
                "Ket_luan_he_thong",
                "Dot_nghi_van",
                "Ly_do",
                "Giang_vien_duyet",
                "Ghi_chu_giang_vien",
            ]
        )
        label_map = {
            "pending": "Chưa duyệt",
            "confirmed": "Xác nhận vi phạm",
            "cleared": "Hợp lệ",
        }
        for s in bundle.get("students", []):
            rv = s.get("review") or {}
            dec_code = rv.get("decision", "pending")
            is_flagged = s["ket_luan"] == "CÓ THỂ THI HỘ"
            ket_luan_txt = (
                ("Nghi vấn rõ" if s["muc"] == "Rõ" else "Cần xem thêm")
                if is_flagged
                else ("Bình thường" if s["ket_luan"] == "Không thi hộ" else s["ket_luan"])
            )
            dot_nghi = (s["deviant_M1"] or s["deviant_M2"] or s["deviant_hoten"] or "") if is_flagged else ""
            reasons = []
            if is_flagged:
                if (s["z_M1"] is not None and s["z_M1"] < -2.0) or (s["z_M2"] is not None and s["z_M2"] < -2.0):
                    reasons.append("Lệch nét bài làm tự luận")
                if s["z_hoten"] is not None and s["z_hoten"] < -2.0:
                    reasons.append("Lệch họ tên / chữ ký đầu trang")
            writer.writerow(
                [
                    s["mssv"],
                    s["student"],
                    s["num_exams"],
                    ket_luan_txt,
                    dot_nghi,
                    "; ".join(reasons),
                    label_map.get(dec_code, dec_code),
                    rv.get("note", ""),
                ]
            )
        return ("\ufeff" + buf.getvalue()).encode("utf-8")

    def export_exams_zip_bytes(self, class_id: str, session: str | None = None) -> bytes:
        """Đóng gói toàn bộ bài thi đã tách trong lớp (hoặc riêng 1 đợt thi) thành file .zip để tải về."""
        import zipfile

        cdir = self.class_path(class_id)
        exams_dir = cdir / "exams"
        if not exams_dir.is_dir():
            raise FileNotFoundError("Lớp chưa có bài thi nào để tải về")

        refs = scan_class(exams_dir)
        if session:
            target_slug = sanitize_slug(session)
            refs = [r for r in refs if r.session == target_slug]
        if not refs:
            raise FileNotFoundError("Không tìm thấy bài thi phù hợp để đóng gói")

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for r in refs:
                for f in r.files:
                    if f.is_file():
                        arcname = f"{r.student}/{f.name}"
                        zf.write(f, arcname=arcname)
        return buf.getvalue()
