import asyncio
import json
import math
import os
import subprocess
from typing import Any

from app.engines.base import BaseEngineAdapter
from app.config import settings


class Contyer3DAdapter(BaseEngineAdapter):
    """Adapter for the compiled C# Contyer.CLI 3D engine."""

    def __init__(self) -> None:
        self.dll_path = settings.contyer_dll_resolved

    def validate_request(self, payload: dict) -> dict:
        params = dict(payload.get("params", {}))
        defaults = {"v0": 40.0, "angle_deg": 45.0, "height": 12.0, "gravity": 9.81}
        for k, v in defaults.items():
            params.setdefault(k, float(v))
        return {k: float(v) for k, v in params.items()}

    def canonical_cache_payload(self, params: dict) -> str:
        ordered = {k: params[k] for k in sorted(params)}
        return json.dumps(ordered, sort_keys=True, separators=(",", ":"))

    async def render(self, job_id: str, params: dict, work_dir: str,
                     narration: str | None = None,
                     voice: str = "en-US-AriaNeural",
                     audio_path: str | None = None) -> str:
        os.makedirs("outputs", exist_ok=True)
        out_path = os.path.join(work_dir, "output.mp4")

        # Compute duration from projectile flight time, clamped to 5-10s.
        v0 = float(params.get("v0", 40.0))
        angle = float(params.get("angle_deg", 45.0))
        h = float(params.get("height", 12.0))
        g = float(params.get("gravity", 9.81))
        rad = math.radians(angle)
        vy = v0 * math.sin(rad)
        t_flight = (vy + math.sqrt(vy * vy + 2 * g * h)) / g
        duration_sec = max(5.0, min(10.0, round(t_flight + 0.5, 2)))

        scene_dict = {
            "scene": params.get("scene", "projectile"),
            "width": 1280,
            "height": 720,
            "fps": 30,
            "durationSec": duration_sec,
            "params": params,
        }
        scene_path = os.path.join(work_dir, "scene.json")
        with open(scene_path, "w") as f:
            json.dump(scene_dict, f)

        cmd = ["dotnet", self.dll_path, "--input", scene_path, "--output", out_path]

        # .NET on Windows can choke on redirected pipes with verbose stdout; send stdout to DEVNULL,
        # capture stderr only for error diagnostics.
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
            creationflags=creationflags,
        )
        try:
            _, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=settings.RENDER_TIMEOUT_SEC
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise TimeoutError(f"Contyer.CLI render timed out after {settings.RENDER_TIMEOUT_SEC}s")

        # Contyer.CLI quirk: exits 3 with "The pipe has been ended" but still produces valid output.
        output_ok = os.path.exists(out_path) and os.path.getsize(out_path) > 0
        if proc.returncode not in (0, 3) or not output_ok:
            raise RuntimeError(
                f"Contyer.CLI failed (exit {proc.returncode}): "
                f"{stderr.decode(errors='replace')}"
            )

        if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
            raise RuntimeError("Contyer.CLI produced no output file")

        return out_path
