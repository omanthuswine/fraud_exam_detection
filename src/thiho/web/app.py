from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import torch

from thiho.ingest import sanitize_slug
from thiho.web.workspace import WorkspaceManager


class CreateClassReq(BaseModel):
    name: str
    course_code: str = ""
    semester: str = ""


class ImportFolderReq(BaseModel):
    folder_path: str


class CommitBatchReq(BaseModel):
    session_name: str
    pages: list[dict[str, Any]]
    student_names: dict[str, str] | None = None


class StartCheckReq(BaseModel):
    mode: str = "auto"  # auto | full | header_only | essay_only


class SaveReviewReq(BaseModel):
    decision: str  # pending | confirmed | cleared
    note: str = ""


def create_app(
    workspace_root: Path | str = "app_data",
    weights_dir: Path | str = "weights",
    cache_root: Path | str = ".cache",
) -> FastAPI:
    ws = WorkspaceManager(
        root_dir=workspace_root,
        weights_dir=weights_dir,
        cache_root=cache_root,
    )

    app = FastAPI(
        title="ThiHo — Hệ thống sàng lọc thi hộ qua chữ viết tay",
        version="1.0.0",
    )
    app.state.ws = ws

    static_dir = Path(__file__).resolve().parent / "static"
    static_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index_page() -> HTMLResponse:
        idx = static_dir / "index.html"
        return HTMLResponse(idx.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})

    @app.get("/api/system")
    def system_info() -> dict[str, Any]:
        cuda_ok = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
        weights = ws.discover_weights()
        return {
            "cuda_available": cuda_ok,
            "device_label": f"GPU: {gpu_name}" if cuda_ok else "CPU",
            "available_models": sorted(weights.keys()),
            "has_demo_folder": (Path.cwd() / "data" / "data_thi").is_dir(),
        }

    @app.get("/api/classes")
    def list_classes() -> dict[str, Any]:
        return {"classes": ws.list_classes()}

    @app.post("/api/classes")
    def create_class(req: CreateClassReq) -> dict[str, Any]:
        try:
            return ws.create_class(req.name, req.course_code, req.semester)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/classes/{class_id}")
    def get_class(class_id: str) -> dict[str, Any]:
        try:
            return ws.get_class(class_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/classes/{class_id}")
    def delete_class(class_id: str) -> dict[str, Any]:
        try:
            ws.delete_class(class_id)
            return {"ok": True}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/classes/{class_id}/import-zip")
    async def import_zip(class_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
        if not file.filename or not file.filename.lower().endswith(".zip"):
            raise HTTPException(status_code=400, detail="Vui lòng tải lên tệp định dạng .zip")
        cdir = ws.class_path(class_id)
        if not cdir.is_dir():
            raise HTTPException(status_code=404, detail="Không tìm thấy lớp")

        tmp_zip = cdir / "batches" / f"upload_{uuid.uuid4().hex[:8]}.zip"
        try:
            with tmp_zip.open("wb") as f_out:
                shutil.copyfileobj(file.file, f_out)
            res = ws.import_zip(class_id, tmp_zip)
            return res
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            tmp_zip.unlink(missing_ok=True)

    @app.post("/api/classes/{class_id}/import-folder")
    def import_folder(class_id: str, req: ImportFolderReq) -> dict[str, Any]:
        try:
            return ws.import_local_folder(class_id, req.folder_path)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/classes/{class_id}/batches/upload")
    async def upload_batch_pdfs(
        class_id: str,
        session_name: str = Form(...),
        files: list[UploadFile] = File(...),
    ) -> dict[str, Any]:
        cdir = ws.class_path(class_id)
        if not cdir.is_dir():
            raise HTTPException(status_code=404, detail="Không tìm thấy lớp")
        if not session_name.strip():
            raise HTTPException(status_code=400, detail="Vui lòng đặt tên đợt thi (vd: giuaki, cuoiky)")

        raw_dir = cdir / "batches" / f"raw_{sanitize_slug(session_name)}_{uuid.uuid4().hex[:6]}"
        raw_dir.mkdir(parents=True, exist_ok=True)
        saved_paths: list[Path] = []
        for idx, up in enumerate(files):
            fname = sanitize_slug(Path(up.filename or f"scan_{idx}.pdf").stem) + ".pdf"
            out_p = raw_dir / f"{idx:02d}_{fname}"
            with out_p.open("wb") as f_out:
                shutil.copyfileobj(up.file, f_out)
            saved_paths.append(out_p)

        if not saved_paths:
            raise HTTPException(status_code=400, detail="Chưa có file PDF nào được tải lên")

        job_id, batch_id = ws.start_batch_pdf_analysis(class_id, session_name, saved_paths)
        return {"job_id": job_id, "batch_id": batch_id}

    @app.get("/api/classes/{class_id}/batches/{batch_id}")
    def get_batch(class_id: str, batch_id: str) -> dict[str, Any]:
        try:
            return ws.get_batch(class_id, batch_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/classes/{class_id}/batches/{batch_id}/commit")
    def commit_batch(class_id: str, batch_id: str, req: CommitBatchReq) -> dict[str, Any]:
        try:
            return ws.commit_batch(
                class_id=class_id,
                batch_id=batch_id,
                session_name=req.session_name,
                pages_update=req.pages,
                student_names=req.student_names,
            )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/classes/{class_id}/check")
    def start_check(class_id: str, req: StartCheckReq) -> dict[str, Any]:
        try:
            job_id = ws.start_check_job(class_id, mode=req.mode)
            return {"job_id": job_id}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        job = ws.jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ")
        return job

    @app.get("/api/classes/{class_id}/results")
    def get_results(class_id: str) -> dict[str, Any]:
        try:
            return ws.get_results(class_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/classes/{class_id}/students/{mssv}/review")
    def save_student_review(class_id: str, mssv: str, req: SaveReviewReq) -> dict[str, Any]:
        try:
            return ws.save_review(class_id, mssv, req.decision, req.note)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/classes/{class_id}/students/{mssv}/exams/{session}/preview/{kind}")
    def get_exam_preview(class_id: str, mssv: str, session: str, kind: str) -> Response:
        if kind not in ("header", "work"):
            raise HTTPException(status_code=400, detail="Loại ảnh không hợp lệ")
        try:
            data = ws.get_preview_jpeg(class_id, mssv, session, kind)
            return Response(content=data, media_type="image/jpeg")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/classes/{class_id}/students/{mssv}/exams/{session}/strips")
    def get_exam_strips(class_id: str, mssv: str, session: str) -> Response:
        try:
            data = ws.get_clean_strips_png(class_id, mssv, session)
            return Response(content=data, media_type="image/png")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/classes/{class_id}/students/{mssv}/exams/{session}/page/{page_idx}")
    def get_exam_full_page(class_id: str, mssv: str, session: str, page_idx: int) -> Response:
        try:
            data, total_pages = ws.get_full_page_jpeg(class_id, mssv, session, page_idx)
            return Response(
                content=data,
                media_type="image/jpeg",
                headers={"X-Total-Pages": str(total_pages), "Access-Control-Expose-Headers": "X-Total-Pages"},
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/classes/{class_id}/export/csv")
    def export_csv(class_id: str) -> Response:
        try:
            csv_bytes = ws.export_reviewed_csv_bytes(class_id)
            return Response(
                content=csv_bytes,
                media_type="text/csv; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="ket_qua_duyet_{class_id}.csv"'},
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/classes/{class_id}/export/html")
    def export_html(class_id: str) -> FileResponse:
        cdir = ws.class_path(class_id)
        html_p = cdir / "outputs" / "bao_cao.html"
        if not html_p.is_file():
            raise HTTPException(status_code=404, detail="Chưa có báo cáo HTML")
        return FileResponse(str(html_p), media_type="text/html", filename=f"bao_cao_{class_id}.html")

    @app.get("/api/classes/{class_id}/export/exams-zip")
    def export_exams_zip(class_id: str, session: str | None = None) -> Response:
        try:
            data = ws.export_exams_zip_bytes(class_id, session=session)
            suffix = f"_{sanitize_slug(session)}" if session else ""
            return Response(
                content=data,
                media_type="application/zip",
                headers={"Content-Disposition": f'attachment; filename="bai_thi_da_tach_{class_id}{suffix}.zip"'},
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app
