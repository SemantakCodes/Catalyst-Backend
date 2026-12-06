import asyncio
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.router_llm import resize_image_for_vision, route
from app.schemas import JobResponse, RenderRequest, RouterOutput
from app.workers import _new_job, get_job, render_job

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = BASE_DIR / "outputs"
TMP_DIR = BASE_DIR / "tmp"

_TRACKED_TASKS: set[asyncio.Task] = set()


def _cleanup_tmp() -> None:
    """Remove orphaned files in tmp/."""
    if TMP_DIR.exists():
        for child in TMP_DIR.iterdir():
            try:
                if child.is_file():
                    child.unlink()
                elif child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
            except OSError:
                pass


def _dependency_checks() -> dict[str, bool]:
    return {
        "dotnet": bool(shutil.which("dotnet")),
        "ffmpeg": bool(shutil.which("ffmpeg")),
        "ffprobe": bool(shutil.which("ffprobe")),
        "contyer_dll": Path(settings.contyer_dll_resolved).exists(),
        "manimater_python": Path(settings.manimater_python_resolved).exists(),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- Startup ---
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[startup] dependency checks: {_dependency_checks()}")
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
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_origin_regex=r"^https://.*\.vercel\.app$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/videos", StaticFiles(directory=str(OUTPUTS_DIR), check_dir=False), name="videos")


def _track_task(coro) -> asyncio.Task:
    task = asyncio.create_task(coro)
    _TRACKED_TASKS.add(task)
    task.add_done_callback(_TRACKED_TASKS.discard)
    return task


@app.get("/health")
async def health():
    return {
        **_dependency_checks(),
        "llm_mode": settings.LLM_MODE,
        "status": "ok",
    }


@app.post("/generate")
async def generate(
    prompt: str | None = Form(default=None),
    image: UploadFile | None = File(default=None),
):
    if not prompt and not image:
        raise HTTPException(status_code=400, detail="prompt or image required")

    job_id = str(uuid.uuid4())
    image_path: str | None = None
    tmp_file: Path | None = None

    try:
        if image:
            TMP_DIR.mkdir(parents=True, exist_ok=True)
            safe_name = Path(image.filename or "upload.jpg").name
            tmp_file = TMP_DIR / f"{uuid.uuid4()}_{safe_name}"
            with open(tmp_file, "wb") as f:
                shutil.copyfileobj(image.file, f)
            image_path = resize_image_for_vision(str(tmp_file))

        # Route inline so we surface LLM errors immediately.
        router_out: RouterOutput = await route(prompt or "", image_path)
    finally:
        for path_item in {str(tmp_file) if tmp_file else None, image_path}:
            if path_item:
                try:
                    Path(path_item).unlink(missing_ok=True)
                except OSError:
                    pass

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
        )

    _track_task(_pipeline())
    return {"job_id": job_id}


@app.post("/render")
async def render_direct(req: RenderRequest):
    """Direct structured render, bypassing the AI router."""
    job_id = str(uuid.uuid4())

    render_params = dict(req.params)
    if req.storyboard:
        render_params["storyboard"] = req.storyboard

    _new_job(
        job_id,
        engine=req.engine,
        scene=req.scene,
        params=render_params,
        steps=[],
    )

    async def _pipeline():
        await render_job(
            job_id,
            engine=req.engine,
            scene=req.scene,
            params=render_params,
            steps=[],
        )

    _track_task(_pipeline())
    return {"job_id": job_id}


@app.get("/jobs/{job_id}", response_model=JobResponse)
async def get_job_endpoint(job_id: str):
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="job not found")

    if job["status"] in ("done", "failed") and job.get("render_time_sec") is not None:
        elapsed = job["render_time_sec"]
    elif job.get("_started_at"):
        elapsed = round(time.time() - job["_started_at"], 3)
    else:
        elapsed = None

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
        "elapsed_sec": elapsed,
        "error": job["error"],
    }