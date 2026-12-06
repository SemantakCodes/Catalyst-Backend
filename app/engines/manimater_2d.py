import asyncio
import json
import os
import shutil
import subprocess
import tempfile
from typing import Any

from app.engines.base import BaseEngineAdapter
from app.config import settings


class Manimater2DAdapter(BaseEngineAdapter):
    """Adapter for the isolated Manimater 2D engine (runs in its own venv)."""

    def __init__(self) -> None:
        self.python = settings.manimater_python_resolved
        # MANIMATER_DIR = engines/math_2d/manimater relative to project root.
        # Go up 3 levels: manimater -> math_2d -> engines -> project root.
        project_root = os.path.dirname(
            os.path.dirname(os.path.dirname(settings.manimater_dir_resolved))
        )
        self.cli_path = os.path.join(project_root, "engines", "math_2d", "cli.py")

    def validate_request(self, payload: dict) -> dict:
        params = dict(payload.get("params", {}))
        return params

    def canonical_cache_payload(self, params: dict) -> str:
        ordered = {k: params[k] for k in sorted(params)} if params else {}
        return json.dumps(ordered, sort_keys=True, separators=(",", ":"))

    async def render(self, job_id: str, params: dict, work_dir: str,
                     narration: str | None, voice: str = "en-US-AriaNeural",
                     audio_path: str | None = None) -> str:
        os.makedirs("outputs", exist_ok=True)
        out_path = os.path.join(work_dir, "output.mp4")

        job = {
            "mode": "storyboard",
            "storyboard": params.get("storyboard"),
            "seconds": float(params.get("seconds", 6.0)),
            "quality": str(params.get("quality", "low")),
            "workers": int(params.get("workers", 2)),
            "tts_voice": voice,
        }
        if narration:
            job["narration"] = narration

        job_path = os.path.join(work_dir, "job.json")
        with open(job_path, "w") as f:
            json.dump(job, f)

        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        proc = await asyncio.create_subprocess_exec(
            self.python, self.cli_path, "--input", job_path, "--output", out_path,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            creationflags=creationflags,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=settings.RENDER_TIMEOUT_SEC
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise TimeoutError(f"Manimater 2D render timed out after {settings.RENDER_TIMEOUT_SEC}s")

        if proc.returncode != 0:
            raise RuntimeError(
                f"Manimater 2D CLI failed (exit {proc.returncode}): "
                f"{stderr.decode(errors='replace') or stdout.decode(errors='replace')}"
            )

        if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
            raise RuntimeError("Manimater 2D CLI produced no output file")

        return out_path
