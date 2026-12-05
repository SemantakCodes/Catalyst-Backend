from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uuid
import os
import shutil

from app.config import settings
from app.schemas import JobResponse
from app.router_llm import route, resize_image_for_vision
from app.workers import render_job, _new_job, JOBS

app = FastAPI(title="Catalyst Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", "https://*.vercel.app"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("outputs", exist_ok=True)
app.mount("/videos", StaticFiles(directory="outputs"), name="videos")


@app.get("/health")
async def health():
    dll_ok = os.path.exists(settings.CONTYER_DLL_PATH)
    return {
        "dotnet": True,
        "ffmpeg": True,
        "contyer_dll": dll_ok,
        "llm_mode": settings.LLM_MODE,
        "status": "ok" if dll_ok else "degraded",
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
    if image:
        os.makedirs("tmp", exist_ok=True)
        img_path = os.path.join("tmp", f"{uuid.uuid4()}_{image.filename}")
        with open(img_path, "wb") as f:
            shutil.copyfileobj(image.file, f)
        image_path = resize_image_for_vision(img_path)

    router_out = await route(prompt or "", image_path)

    _new_job(
        job_id,
        engine=router_out.engine,
        scene=router_out.scene,
        params=router_out.params,
        steps=router_out.steps,
    )

    async def _pipeline():
        await render_job(
            job_id,
            engine=router_out.engine,
            scene=router_out.scene,
            params=router_out.params,
            steps=router_out.steps,
            narration=router_out.narration,
        )

    background_tasks.add_task(_pipeline)
    return {"job_id": job_id}


@app.get("/jobs/{job_id}", response_model=JobResponse)
async def get_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="job not found")
    return job
