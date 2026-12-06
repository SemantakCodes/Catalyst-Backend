import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import time
from collections import OrderedDict

from app.cache import cache_key, cached_output_path, cached_temp_path, is_cached, validate_cached
from app.config import settings
from app.engines import get_engine

JOBS: OrderedDict[str, dict] = OrderedDict()
RENDER_SEMAPHORE = asyncio.Semaphore(settings.MAX_CONCURRENT_RENDERS)

_STAGE_ORDER = ["queued", "routing", "rendering_video", "done", "failed"]


def _evict_if_needed() -> None:
    while len(JOBS) > settings.MAX_JOBS:
        JOBS.popitem(last=False)


def _new_job(job_id: str, engine: str, scene: str, params: dict, steps: list[str]) -> None:
    now = time.time()
    JOBS[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "engine": engine,
        "scene": scene,
        "params": params,
        "steps": steps,
        "stage": "queued",
        "video_url": None,
        "cached": False,
        "render_time_sec": None,
        "elapsed_sec": None,
        "error": None,
        "_started_at": now,
        "_stage_at": now,
    }
    _evict_if_needed()


def _set_stage(job_id: str, stage: str) -> None:
    if job_id in JOBS:
        JOBS[job_id]["stage"] = stage
        JOBS[job_id]["status"] = stage
        JOBS[job_id]["_stage_at"] = time.time()


def _set_job(job_id: str, **kwargs) -> None:
    if job_id in JOBS:
        JOBS[job_id].update(kwargs)


def get_job(job_id: str) -> dict | None:
    return JOBS.get(job_id)


async def render_job(job_id: str, engine: str, scene: str, params: dict,
                     steps: list[str], narration: str | None = None) -> None:
    adapter = get_engine(engine)
    start = time.time()
    canonical = adapter.canonical_cache_payload(params)
    ckey = cache_key(engine, scene, params)
    out_path = cached_output_path(ckey)
    temp_path = cached_temp_path(ckey)

    # --- routing stage ---
    _set_stage(job_id, "routing")
    adapter.validate_request({"params": params})

    # --- cache check ---
    if validate_cached(ckey):
        _set_job(job_id, status="done", stage="done", video_url=f"/videos/{ckey}.mp4",
                 cached=True, render_time_sec=time.time() - start, elapsed_sec=time.time() - start)
        return

    # --- rendering_video stage (guarded by semaphore) ---
    async with RENDER_SEMAPHORE:
        _set_stage(job_id, "rendering_video")

        work_dir = tempfile.mkdtemp(prefix=f"render_{job_id}_")
        try:
            rendered = await adapter.render(
                job_id=job_id,
                params=params,
                work_dir=work_dir,
                narration=narration,
            )

            # Atomic cache write: render to .tmp, verify, then os.replace.
            if os.path.getsize(rendered) == 0:
                raise RuntimeError("Render produced an empty file")

            shutil.copyfile(rendered, temp_path)

            # Verify the temp file is a valid MP4 before caching.
            verify = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=codec_type", "-of",
                 "default=noprint_wrappers=1:nokey=1", temp_path],
                capture_output=True, text=True, timeout=15,
            )
            if verify.returncode != 0 or "video" not in verify.stdout:
                raise RuntimeError("Rendered file failed ffprobe validation")

            os.replace(temp_path, out_path)

            _set_job(job_id, status="done", stage="done", video_url=f"/videos/{ckey}.mp4",
                     cached=False, render_time_sec=time.time() - start,
                     elapsed_sec=time.time() - start)
        except Exception as exc:
            _set_job(job_id, status="failed", stage="failed", error=str(exc),
                     render_time_sec=time.time() - start, elapsed_sec=time.time() - start)
            raise
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
