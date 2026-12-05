import asyncio
import json
import os
import shutil
import tempfile
import time

from app.cache import cache_key, cached_output_path, is_cached
from app.config import settings
from app.tts import tts_with_duration

JOBS: dict[str, dict] = {}


def _new_job(job_id: str, engine: str, scene: str, params: dict[str, float], steps: list[str]) -> None:
    JOBS[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "engine": engine,
        "scene": scene,
        "params": params,
        "steps": steps,
        "video_url": None,
        "cached": False,
        "render_time_sec": None,
        "error": None,
    }


def _set_job(job_id: str, **kwargs) -> None:
    JOBS[job_id].update(kwargs)


async def _run_3d_contyer(scene_dict: dict, output_path: str, audio_path: str | None) -> None:
    cmd = ["dotnet", settings.CONTYER_DLL_PATH, "--input", scene_dict["_tmp_path"], "--output", output_path]
    if audio_path:
        cmd.extend(["--audio", audio_path])
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"Contyer.CLI failed (exit {proc.returncode}): {stderr.decode(errors='replace')}")


async def _run_2d_math(output_path: str) -> None:
    stub = os.path.join("engines", "math_2d", "cli.py")
    proc = await asyncio.create_subprocess_exec(
        "python", stub, "--output", output_path,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"2D engine failed: {stderr.decode(errors='replace') or '2D engine not yet connected'}")


async def render_job(job_id: str, engine: str, scene: str, params: dict[str, float],
                     steps: list[str], narration: str) -> None:
    _set_job(job_id, status="rendering")
    start = time.time()

    key = cache_key(engine, scene, params)
    out_path = cached_output_path(key)

    if is_cached(key):
        _set_job(job_id, status="done", video_url=f"/videos/{key}.mp4", cached=True,
                 render_time_sec=time.time() - start)
        return

    os.makedirs("outputs", exist_ok=True)
    tmpdir = tempfile.mkdtemp(prefix="contyer_")
    try:
        scene_dict = {
            "scene": scene,
            "width": 1280,
            "height": 720,
            "fps": 30,
            "durationSec": 7.0,
            "params": params,
            "_tmp_path": None,
        }
        scene_path = os.path.join(tmpdir, "scene.json")
        scene_dict["_tmp_path"] = scene_path
        with open(scene_path, "w") as f:
            json.dump(scene_dict, f)

        audio_path: str | None = None
        duration_sec = scene_dict["durationSec"]
        if narration:
            audio_path, duration_sec = await tts_with_duration(narration, tmpdir)
            scene_dict["durationSec"] = duration_sec
            with open(scene_path, "w") as f:
                json.dump(scene_dict, f)

        if engine == "3d_contyer":
            await _run_3d_contyer(scene_dict, out_path, audio_path)
        elif engine == "2d_math":
            await _run_2d_math(out_path)
        else:
            raise ValueError(f"Unknown engine: {engine}")

        if not os.path.exists(out_path):
            raise RuntimeError("Render produced no output file")

        _set_job(job_id, status="done", video_url=f"/videos/{key}.mp4", cached=False,
                 render_time_sec=time.time() - start)
    except Exception as exc:
        _set_job(job_id, status="failed", error=str(exc), render_time_sec=time.time() - start)
        raise
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
