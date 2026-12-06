import asyncio
import os
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from app.config import settings
from app.schemas import JobResponse, RenderRequest, RouterOutput
from app.router_llm import route, resize_image_for_vision
from app.workers import render_job, get_job, JOBS

_TRACKED_TASKS: set[asyncio.Task] = set()


def _cleanup_tmp() -> None:
    """Remove orphaned files in tmp/."""
    tmp_dir = Path("tmp")
    if tmp_dir.exists():
        for child in tmp_dir.iterdir():
            try:
                if child.is_file():
                    child.unlink()
                elif child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
            except OSError:
                pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- Startup ---
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("tmp", exist_ok=True)

    # Verify critical binaries / files.
    from shutil import which
    checks = {
        "dotnet": bool(which("dotnet")),
        "ffmpeg": bool(which("ffmpeg")),
        "ffprobe": bool(which("ffprobe")),
        "contyer_dll": Path(settings.contyer_dll_resolved).exists(),
        "manimater_python": Path(settings.manimater_python_resolved).exists(),
    }
    print(f"[startup] dependency checks: {checks}")
    print(f"[startup] LLM_MODE={settings.LLM_MODE}")

    yield

    # --- Shutdown ---
    for task in list(_TRACKED_TASKS):
        task.cancel()
    if _TRACKED_TASKS:
        await asyncio.gather(*_TRACKED_TASKS, return_exceptions=True)
    _TRACKED_TASKS.clear()
    _cleanup_tmp()
    print("[shutdown] cleanup complete")


app = FastAPI(title="Catalyst Backend", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", "https://*.vercel.app"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/videos", StaticFiles(directory="outputs"), name="videos")


def _track_task(coro) -> asyncio.Task:
    task = asyncio.create_task(coro)
    _TRACKED_TASKS.add(task)
    task.add_done_callback(_TRACKED_TASKS.discard)
    return task


@app.get("/health")
async def health():
    from shutil import which
    return {
        "dotnet": bool(which("dotnet")),
        "ffmpeg": bool(which("ffmpeg")),
        "ffprobe": bool(which("ffprobe")),
        "contyer_dll": Path(settings.contyer_dll_resolved).exists(),
        "manimater_python": Path(settings.manimater_python_resolved).exists(),
        "llm_mode": settings.LLM_MODE,
        "status": "ok",
    }


@app.post("/generate")
async def generate(
    background_tasks: BackgroundTasks,
    prompt: str | None = Form(default=None),
    image: UploadFile | None = File(default=None),
):
    if not prompt and not image:
        raise HTTPException(status_code=400, detail="prompt or image required")

    job_id = str(uuid.uuid4())
    image_path: str | None = None
    tmp_file: str | None = None

    if image:
        os.makedirs("tmp", exist_ok=True)
        tmp_file = os.path.join("tmp", f"{uuid.uuid4()}_{image.filename}")
        with open(tmp_file, "wb") as f:
            shutil.copyfileobj(image.file, f)
        image_path = resize_image_for_vision(tmp_file)

    # Route (AI router) — this can be slow for ollama/gemini; do it inline
    # so we return a 400/502 quickly if the LLM is unreachable.
    router_out: RouterOutput = await route(prompt or "", image_path)

    # Clean up uploaded image once routing is done.
    if tmp_file and os.path.exists(tmp_file):
        try:
            os.remove(tmp_file)
        except OSError:
            pass
    if image_path and image_path != tmp_file and os.path.exists(image_path):
        try:
            os.remove(image_path)
        except OSError:
            pass

    from app.workers import _new_job
    # Merge storyboard into params for 2d_math engine
    render_params = dict(router_out.params)
    if router_out.storyboard:
        render_params["storyboard"] = router_out.storyboard
    _new_job(
        job_id,
        engine=router_out.engine,
        scene=router_out.scene,
        params=render_params,
        steps=router_out.steps,
    )

    async def _pipeline():
        await render_job(
            job_id,
            engine=router_out.engine,
            scene=router_out.scene,
            params=render_params,
            steps=router_out.steps,
            narration=router_out.narration,
        )

    _track_task(_pipeline())
    return {"job_id": job_id}


@app.post("/render")
async def render_direct(req: RenderRequest, background_tasks: BackgroundTasks):
    """Direct structured render, bypassing the AI router."""
    job_id = str(uuid.uuid4())

    # Merge storyboard into params for 2d_math engine
    render_params = dict(req.params)
    if req.storyboard:
        render_params["storyboard"] = req.storyboard

    from app.workers import _new_job
    _new_job(
        job_id,
        engine=req.engine,
        scene=req.scene,
        params=render_params,
        steps=[],
    )

    async def _pipeline():
        # For 2D direct mode, params may contain a storyboard; pass narration through.
        narration = req.narration
        await render_job(
            job_id,
            engine=req.engine,
            scene=req.scene,
            params=render_params,
            steps=[],
            narration=narration,
        )

    _track_task(_pipeline())
    return {"job_id": job_id}


@app.get("/jobs/{job_id}", response_model=JobResponse)
async def get_job_endpoint(job_id: str):
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="job not found")
    # Build a clean response without internal fields.
    return {
        "job_id": job["job_id"],
        "status": job["status"],
        "engine": job["engine"],
        "scene": job["scene"],
        "params": job["params"],
        "steps": job["steps"],
        "stage": job["stage"],
        "video_url": job["video_url"],
        "cached": job["cached"],
        "render_time_sec": job["render_time_sec"],
        "elapsed_sec": round(time.time() - job["_started_at"], 3) if job.get("_started_at") else None,
        "error": job["error"],
    }
