"""FastAPI backend server for Ladder Telemetry & Replay Studio (port 8001)."""

from __future__ import annotations

import json
import shutil
import socket
import sys
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional

import cv2
import uvicorn
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from models import (
    export_results_csv,
    export_results_json,
    normalize_ladder_model,
    normalize_tracking_data,
    recompute_metrics,
    to_native,
)
from renderer import render_telemetry_mp4
from tracker import ARUCO_DICTIONARIES, detect_aruco_in_frame, generate_demo_session, run_tracking_pipeline
from version import APP_NAME, APP_VERSION
from video_utils import encode_jpeg, ensure_browser_mp4, extract_frame_bgr


BASE_DIR = Path(__file__).resolve().parent
RESOURCE_DIR = Path(getattr(sys, "_MEIPASS", BASE_DIR))
STATIC_DIR = RESOURCE_DIR / "static"
if getattr(sys, "frozen", False):
    SESSIONS_DIR = Path(tempfile.gettempdir()) / "ladder_replay_studio_sessions"
else:
    SESSIONS_DIR = BASE_DIR / ".sessions"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

MAX_SESSIONS = 8
SESSIONS: OrderedDict[str, dict[str, Any]] = OrderedDict()
JOBS: dict[str, dict[str, Any]] = {}
STATE_LOCK = threading.Lock()

app = FastAPI(title=APP_NAME, version=APP_VERSION)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class AnalyzeRequest(BaseModel):
    camera_mode: str = Field(default="static")
    calibration_points: list[dict[str, Any]]
    aruco_dictionary: str = Field(default="AUTO")
    slip_min_frames: int = Field(default=3, ge=2, le=30)
    slip_sensitivity: float = Field(default=0.55, ge=0.1, le=1.0)


class DetectArucoRequest(BaseModel):
    frame_idx: int = Field(default=0, ge=0)
    dictionary: str = Field(default="AUTO")


class UpdateTrackingRequest(BaseModel):
    tracking_data: dict[str, Any]


class ExportMp4Request(BaseModel):
    tracking_data: Optional[dict[str, Any]] = None
    layout: str = Field(default="split")
    speed: float = Field(default=1.0)
    show_video_overlay: bool = Field(default=True)


class ExportDataRequest(BaseModel):
    tracking_data: Optional[dict[str, Any]] = None


def _find_default_ladder_path() -> Optional[Path]:
    candidates = [
        BASE_DIR.parent / "ladder_model.json",
        BASE_DIR / "ladder_model.json",
        Path.cwd() / "ladder_model.json",
        RESOURCE_DIR / "assets" / "default_ladder_model.json",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _create_session() -> dict[str, Any]:
    with STATE_LOCK:
        sid = uuid.uuid4().hex[:12]
        sdir = SESSIONS_DIR / sid
        sdir.mkdir(parents=True, exist_ok=True)
        sess = {
            "id": sid,
            "dir": sdir,
            "created_at": time.time(),
            "ladder": None,
            "raw_video_path": None,
            "preview_video_path": None,
            "video_info": None,
            "tracking_data": None,
        }
        SESSIONS[sid] = sess
        while len(SESSIONS) > MAX_SESSIONS:
            _, old = SESSIONS.popitem(last=False)
            old_dir = old.get("dir")
            if isinstance(old_dir, Path) and old_dir.exists():
                shutil.rmtree(old_dir, ignore_errors=True)
        return sess


def _restore_session_from_disk(sid: str, sdir: Path) -> dict[str, Any]:
    """Rebuild a session after a server restart from the files it saved (ladder, video, tracking).

    Before, only the preview video came back: the ladder and the analysed tracking data were lost,
    so a reloaded page could neither re-export nor edit the slips of an existing session.
    """
    ladder = None
    tracking = None
    video_info = None
    ladder_path = sdir / "ladder_model.json"
    if ladder_path.is_file():
        try:
            ladder = normalize_ladder_model(json.loads(ladder_path.read_text(encoding="utf-8")))
        except (ValueError, json.JSONDecodeError):
            ladder = None
    track_path = sdir / "tracking_data.json"
    if track_path.is_file():
        try:
            tracking = json.loads(track_path.read_text(encoding="utf-8"))
            video_info = tracking.get("video_info")
        except json.JSONDecodeError:
            tracking = None
    preview = sdir / "preview.mp4"
    raw = next((p for p in sorted(sdir.glob("input.*")) if p.is_file()), None)
    return {
        "id": sid,
        "dir": sdir,
        "created_at": time.time(),
        "ladder": ladder,
        "raw_video_path": raw,
        "preview_video_path": preview if preview.exists() else None,
        "video_info": video_info,
        "tracking_data": tracking,
    }


def _get_session(sid: str) -> dict[str, Any]:
    with STATE_LOCK:
        if sid not in SESSIONS:
            sdir = SESSIONS_DIR / sid
            if sdir.is_dir():
                SESSIONS[sid] = _restore_session_from_disk(sid, sdir)
            else:
                raise HTTPException(status_code=404, detail="A munkamenet lejárt vagy nem található.")
        SESSIONS.move_to_end(sid)
        return SESSIONS[sid]


def _create_job(job_type: str, sid: str, message: str) -> str:
    job_id = uuid.uuid4().hex[:12]
    with STATE_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "type": job_type,
            "session_id": sid,
            "status": "queued",
            "progress": 0.0,
            "message": message,
            "result": None,
            "error": None,
        }
    return job_id


def _update_job(job_id: str, **kwargs: Any) -> None:
    with STATE_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(kwargs)


@app.get("/")
async def index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="A frontend index.html fájl nem található.")
    return FileResponse(str(index_path))


@app.get("/api/health")
async def health() -> dict[str, Any]:
    default_ladder = _find_default_ladder_path()
    return {
        "status": "ok",
        "version": APP_VERSION,
        "opencv_version": cv2.__version__,
        "aruco_dictionaries": list(ARUCO_DICTIONARIES.keys()),
        "has_default_ladder": default_ladder is not None,
    }


@app.get("/api/default-ladder")
async def get_default_ladder() -> dict[str, Any]:
    path = _find_default_ladder_path()
    if not path:
        raise HTTPException(status_code=404, detail="Nem található alapértelmezett ladder_model.json a munkakönyvtárban.")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {"filename": path.name, "ladder": normalize_ladder_model(raw)}


@app.post("/api/session/create")
async def create_session() -> dict[str, Any]:
    sess = _create_session()
    return {"session_id": sess["id"]}


@app.post("/api/session/{sid}/ladder")
async def upload_ladder(
    sid: str,
    file: Optional[UploadFile] = File(default=None),
    use_default: bool = Query(default=False),
) -> dict[str, Any]:
    sess = _get_session(sid)
    if use_default or file is None:
        default_path = _find_default_ladder_path()
        if not default_path:
            raise HTTPException(status_code=404, detail="Nincs alapértelmezett ladder_model.json.")
        raw = json.loads(default_path.read_text(encoding="utf-8"))
        filename = default_path.name
    else:
        raw_bytes = await file.read()
        try:
            raw = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Érvénytelen ladder_model.json: {exc}") from exc
        filename = file.filename or "ladder_model.json"

    try:
        ladder = normalize_ladder_model(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    with STATE_LOCK:
        sess["ladder"] = ladder
        if sess.get("tracking_data"):
            sess["tracking_data"] = recompute_metrics(sess["tracking_data"], ladder, preserve_explicit_gates=True)
        (sess["dir"] / "ladder_model.json").write_text(json.dumps(ladder, indent=2, ensure_ascii=False), encoding="utf-8")

    return {"session_id": sid, "filename": filename, "ladder": ladder}


def _transcode_video_job(job_id: str, sid: str, raw_path: Path, preview_path: Path) -> None:
    _update_job(job_id, status="running", progress=1.0, message="Videó feldolgozása megkezdve...")
    try:
        info = ensure_browser_mp4(
            raw_path,
            preview_path,
            progress_cb=lambda pct, msg: _update_job(job_id, progress=round(pct, 1), message=msg),
        )
        with STATE_LOCK:
            if sid in SESSIONS:
                SESSIONS[sid]["preview_video_path"] = preview_path
                SESSIONS[sid]["video_info"] = info
        _update_job(
            job_id,
            status="done",
            progress=100.0,
            message="Videó előkészítve.",
            result={"video_info": info, "video_url": f"/api/session/{sid}/video/stream?t={int(time.time())}"},
        )
    except Exception as exc:
        _update_job(job_id, status="error", error=str(exc), message=f"Hiba: {exc}")


@app.post("/api/session/{sid}/video")
async def upload_video(
    sid: str,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    sess = _get_session(sid)
    ext = Path(file.filename or "video.mp4").suffix.lower() or ".mp4"
    if ext not in {".mp4", ".mts", ".m2ts", ".mov", ".avi", ".mkv"}:
        raise HTTPException(status_code=400, detail=f"Nem támogatott videó formátum: {ext}")

    raw_path = sess["dir"] / f"input{ext}"
    preview_path = sess["dir"] / "preview.mp4"

    with raw_path.open("wb") as out_fh:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            out_fh.write(chunk)

    with STATE_LOCK:
        sess["raw_video_path"] = raw_path
        sess["preview_video_path"] = None

    job_id = _create_job("transcode", sid, "Videó ellenőrzése és előkészítése...")
    background_tasks.add_task(_transcode_video_job, job_id, sid, raw_path, preview_path)
    return {"session_id": sid, "job_id": job_id, "filename": file.filename}


@app.get("/api/session/{sid}/video/stream")
async def stream_video(sid: str) -> FileResponse:
    sess = _get_session(sid)
    preview_path = sess.get("preview_video_path")
    if not preview_path or not Path(preview_path).exists():
        raise HTTPException(status_code=404, detail="Még nincs betöltött vagy konvertált preview videó.")
    return FileResponse(
        path=str(preview_path),
        media_type="video/mp4",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/session/{sid}/video/frame/{frame_idx}")
async def get_video_frame(sid: str, frame_idx: int) -> Response:
    sess = _get_session(sid)
    preview_path = sess.get("preview_video_path") or sess.get("raw_video_path")
    if not preview_path or not Path(preview_path).exists():
        raise HTTPException(status_code=404, detail="Nincs elérhető videófájl a képkocka kinyeréséhez.")
    try:
        frame_bgr = extract_frame_bgr(Path(preview_path), frame_idx)
        jpg = encode_jpeg(frame_bgr, quality=88)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.post("/api/session/{sid}/detect-aruco")
async def detect_aruco(sid: str, req: DetectArucoRequest) -> dict[str, Any]:
    sess = _get_session(sid)
    preview_path = sess.get("preview_video_path") or sess.get("raw_video_path")
    if not preview_path or not Path(preview_path).exists():
        raise HTTPException(status_code=404, detail="Előbb tölts fel egy videót!")
    frame_bgr = extract_frame_bgr(Path(preview_path), req.frame_idx)
    res = detect_aruco_in_frame(frame_bgr, dictionary_name=req.dictionary)
    return to_native(res)


@app.post("/api/session/{sid}/tracking/upload")
async def upload_tracking_json(sid: str, file: UploadFile = File(...)) -> dict[str, Any]:
    sess = _get_session(sid)
    raw_bytes = await file.read()
    try:
        raw = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Érvénytelen tracking_data.json: {exc}") from exc

    try:
        tracking_data = normalize_tracking_data(
            raw,
            ladder=sess.get("ladder"),
            fallback_video_info=sess.get("video_info"),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    with STATE_LOCK:
        sess["tracking_data"] = tracking_data
        (sess["dir"] / "tracking_data.json").write_text(
            json.dumps(tracking_data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return {"session_id": sid, "tracking_data": tracking_data}


def _analyze_video_job(job_id: str, sid: str, video_path: Path, ladder: dict[str, Any], config: dict[str, Any]) -> None:
    _update_job(job_id, status="running", progress=1.0, message="Videóelemző pipeline indítása...")
    try:
        tracking_data = run_tracking_pipeline(
            video_path=video_path,
            ladder=ladder,
            config=config,
            progress_cb=lambda pct, msg: _update_job(job_id, progress=round(pct, 1), message=msg),
        )
        with STATE_LOCK:
            if sid in SESSIONS:
                SESSIONS[sid]["tracking_data"] = tracking_data
                SESSIONS[sid]["video_info"] = tracking_data.get("video_info")
                (SESSIONS[sid]["dir"] / "tracking_data.json").write_text(
                    json.dumps(tracking_data, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
        _update_job(
            job_id,
            status="done",
            progress=100.0,
            message="Videóelemzés kész!",
            result={"tracking_data": tracking_data},
        )
    except Exception as exc:
        _update_job(job_id, status="error", error=str(exc), message=f"Elemzési hiba: {exc}")


@app.post("/api/session/{sid}/analyze")
async def analyze_video(sid: str, req: AnalyzeRequest, background_tasks: BackgroundTasks) -> dict[str, Any]:
    sess = _get_session(sid)
    ladder = sess.get("ladder")
    if not ladder:
        raise HTTPException(status_code=400, detail="Előbb tölts be egy ladder_model.json fájlt!")
    video_path = sess.get("preview_video_path") or sess.get("raw_video_path")
    if not video_path or not Path(video_path).exists():
        raise HTTPException(status_code=400, detail="Előbb tölts fel egy videót!")
    if len(req.calibration_points) < 4:
        raise HTTPException(status_code=400, detail="Legalább 4 kalibrációs pont kijelölése szükséges.")

    job_id = _create_job("analyze", sid, "Elemzési feladat várólistán...")
    background_tasks.add_task(_analyze_video_job, job_id, sid, Path(video_path), ladder, req.model_dump())
    return {"session_id": sid, "job_id": job_id}


@app.post("/api/session/{sid}/demo")
async def load_demo(sid: str) -> dict[str, Any]:
    sess = _get_session(sid)
    ladder = sess.get("ladder")
    if not ladder:
        default_path = _find_default_ladder_path()
        if not default_path:
            raise HTTPException(status_code=404, detail="Nincs alapértelmezett ladder_model.json a demóhoz.")
        ladder = normalize_ladder_model(json.loads(default_path.read_text(encoding="utf-8")))
        sess["ladder"] = ladder
    (sess["dir"] / "ladder_model.json").write_text(json.dumps(ladder, indent=2, ensure_ascii=False), encoding="utf-8")

    demo_video_path = sess["dir"] / "preview.mp4"
    tracking_data = generate_demo_session(ladder, demo_video_path)

    with STATE_LOCK:
        sess["preview_video_path"] = demo_video_path
        sess["raw_video_path"] = demo_video_path
        sess["video_info"] = tracking_data["video_info"]
        sess["tracking_data"] = tracking_data
        (sess["dir"] / "tracking_data.json").write_text(
            json.dumps(tracking_data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return {
        "session_id": sid,
        "ladder": ladder,
        "tracking_data": tracking_data,
        "video_url": f"/api/session/{sid}/video/stream?t={int(time.time())}",
    }


@app.put("/api/session/{sid}/tracking")
async def update_tracking(sid: str, req: UpdateTrackingRequest) -> dict[str, Any]:
    sess = _get_session(sid)
    ladder = sess.get("ladder")
    normalized = normalize_tracking_data(
        req.tracking_data,
        ladder=ladder,
        fallback_video_info=sess.get("video_info"),
    )
    if ladder:
        normalized = recompute_metrics(normalized, ladder, preserve_explicit_gates=True)

    with STATE_LOCK:
        sess["tracking_data"] = normalized
        (sess["dir"] / "tracking_data.json").write_text(
            json.dumps(normalized, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return {"session_id": sid, "tracking_data": normalized}


def _export_mp4_job(
    job_id: str,
    sid: str,
    video_path: Optional[Path],
    ladder: dict[str, Any],
    tracking_data: dict[str, Any],
    out_path: Path,
    layout: str,
    speed: float,
    show_video_overlay: bool,
) -> None:
    _update_job(job_id, status="running", progress=1.0, message="MP4 renderelő indítása...")
    try:
        info = render_telemetry_mp4(
            video_path=video_path,
            ladder=ladder,
            tracking_data=tracking_data,
            output_path=out_path,
            layout=layout,
            speed=speed,
            show_video_overlay=show_video_overlay,
            progress_cb=lambda pct, msg: _update_job(job_id, progress=round(pct, 1), message=msg),
        )
        _update_job(
            job_id,
            status="done",
            progress=100.0,
            message="MP4 videó renderelése kész!",
            result={
                **info,
                "download_url": f"/api/session/{sid}/download/{out_path.name}",
            },
        )
    except Exception as exc:
        _update_job(job_id, status="error", error=str(exc), message=f"MP4 export hiba: {exc}")


@app.post("/api/session/{sid}/export/mp4")
async def export_mp4(sid: str, req: ExportMp4Request, background_tasks: BackgroundTasks) -> dict[str, Any]:
    sess = _get_session(sid)
    ladder = sess.get("ladder")
    if not ladder:
        raise HTTPException(status_code=400, detail="Hiányzik a létramodell.")

    td_raw = req.tracking_data or sess.get("tracking_data")
    if not td_raw:
        raise HTTPException(status_code=400, detail="Hiányoznak a nyomkövetési adatok (tracking_data).")

    tracking_data = normalize_tracking_data(td_raw, ladder=ladder, fallback_video_info=sess.get("video_info"))
    tracking_data = recompute_metrics(tracking_data, ladder, preserve_explicit_gates=True)
    with STATE_LOCK:
        sess["tracking_data"] = tracking_data

    video_path = sess.get("preview_video_path") or sess.get("raw_video_path")
    layout_tag = "split" if req.layout == "split" else "twin"
    spd_tag = "0.5x" if req.speed <= 0.75 else "1x"
    out_name = f"ladder_telemetry_{layout_tag}_{spd_tag}_{uuid.uuid4().hex[:6]}.mp4"
    out_path = sess["dir"] / out_name

    job_id = _create_job("export_mp4", sid, "MP4 export feladat előkészítése...")
    background_tasks.add_task(
        _export_mp4_job,
        job_id,
        sid,
        Path(video_path) if video_path else None,
        ladder,
        tracking_data,
        out_path,
        req.layout,
        req.speed,
        req.show_video_overlay,
    )
    return {"session_id": sid, "job_id": job_id}


@app.get("/api/jobs/{job_id}")
async def get_job_status(job_id: str) -> dict[str, Any]:
    with STATE_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="A háttérfeladat nem található.")
        return to_native(dict(job))


@app.get("/api/session/{sid}/download/{filename}")
async def download_generated_file(sid: str, filename: str) -> FileResponse:
    sess = _get_session(sid)
    safe_name = Path(filename).name
    target = sess["dir"] / safe_name
    if not target.is_file():
        raise HTTPException(status_code=404, detail="A kért exportált fájl nem található.")
    return FileResponse(
        path=str(target),
        media_type="video/mp4" if safe_name.endswith(".mp4") else "application/octet-stream",
        filename=safe_name,
    )


@app.post("/api/session/{sid}/export/{fmt}")
async def export_data(sid: str, fmt: str, req: ExportDataRequest) -> Response:
    sess = _get_session(sid)
    ladder = sess.get("ladder")
    if not ladder:
        raise HTTPException(status_code=400, detail="Hiányzik a létramodell.")
    td_raw = req.tracking_data or sess.get("tracking_data")
    if not td_raw:
        raise HTTPException(status_code=400, detail="Hiányoznak a nyomkövetési adatok.")

    tracking_data = normalize_tracking_data(td_raw, ladder=ladder, fallback_video_info=sess.get("video_info"))
    tracking_data = recompute_metrics(tracking_data, ladder, preserve_explicit_gates=True)

    fmt_l = fmt.lower()
    if fmt_l == "csv":
        content = export_results_csv(tracking_data, ladder)
        media_type = "text/csv; charset=utf-8"
        filename = "ladder_telemetry_results.csv"
    elif fmt_l == "json":
        content = export_results_json(tracking_data, ladder)
        media_type = "application/json; charset=utf-8"
        filename = "tracking_data_validated.json"
    else:
        raise HTTPException(status_code=400, detail="Támogatott formátumok: csv, json.")

    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )


def _get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.settimeout(0.5)
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


if __name__ == "__main__":
    lan_ip = _get_lan_ip()
    print("\n============================================================")
    print(f"  {APP_NAME} v{APP_VERSION} elindítva!")
    print("  Helyi böngészőből:   http://localhost:8001")
    print(f"  Helyi hálózatról:    http://{lan_ip}:8001")
    print("============================================================\n")
    uvicorn.run(app, host="0.0.0.0", port=8001, log_config=None if sys.stdout is None else uvicorn.config.LOGGING_CONFIG)
