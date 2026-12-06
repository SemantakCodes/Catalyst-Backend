"""Unified 2D CLI wrapper for the Manimater engine.

Usage:
    python engines/math_2d/cli.py --input <job.json> --output <out.mp4>

job.json schema (Direct Storyboard Mode):
    {
        "mode": "storyboard",
        "storyboard": {"title": "...", "scenes": [{"component": "...", "params": {...}}]},
        "seconds": 5.0,
        "quality": "low",
        "workers": 2
    }

job.json schema (Agent Topic Mode):
    {
        "mode": "topic",
        "topic": "How a synchronous motor works",
        "seconds": 8.0,
        "quality": "low",
        "workers": 2
    }
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import imageio_ffmpeg

# Ensure the manimater repo root (where manimate/ lives) is importable.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from manimate.preview import render
from manimate.storyboard import validate, MIN_SCENE_S, MAX_SCENE_S

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
DEFAULT_SECONDS = 5.0
DEFAULT_QUALITY = "low"
DEFAULT_WORKERS = 2


def _creationflags() -> int:
    return subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def _concat_videos(videos: list[Path], output: Path) -> None:
    """Concatenate video-only MP4s into one output using ffmpeg -an (no audio)."""
    if not videos:
        raise RuntimeError("No videos to concatenate")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
        for v in videos:
            tf.write(f"file '{v.resolve()}'\n")
        list_file = Path(tf.name)
    try:
        cmd = [FFMPEG, "-y", "-f", "concat", "-safe", "0",
               "-i", str(list_file), "-c", "copy", "-an", str(output)]
        proc = subprocess.run(cmd, capture_output=True, text=True, creationflags=_creationflags())
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr[-3000:])
            raise RuntimeError(f"ffmpeg concat failed: {output}")
    finally:
        list_file.unlink(missing_ok=True)


def _run_topic_agent(topic: str, out_dir: Path, seconds: float, quality: str,
                     workers: int) -> Path:
    """Invoke manimation_agent/pipeline.py in a subprocess, forwarding API env vars."""
    pipeline = _REPO_ROOT / "manimation_agent" / "pipeline.py"
    env = dict(os.environ)
    env.setdefault("PYTHONPATH", str(_REPO_ROOT))

    cmd = [
        sys.executable, str(pipeline), topic,
        str(out_dir), str(seconds), quality, str(workers), "en",
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True,
                          creationflags=_creationflags())
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr[-3000:])
        raise RuntimeError(f"manimation_agent pipeline failed: {proc.stderr[-500:]}")

    final = out_dir / "final_vid.mp4"
    if not final.exists():
        raise RuntimeError("manimation_agent pipeline produced no final_vid.mp4")
    return final


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manimater 2D CLI wrapper")
    parser.add_argument("--input", required=True, help="Path to job.json")
    parser.add_argument("--output", required=True, help="Path to output MP4")
    args = parser.parse_args(argv)

    with open(args.input, "r", encoding="utf-8") as f:
        job = json.load(f)

    mode = job.get("mode", "storyboard")
    seconds = float(job.get("seconds", DEFAULT_SECONDS))
    quality = str(job.get("quality", DEFAULT_QUALITY))
    workers = int(job.get("workers", DEFAULT_WORKERS))
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if mode == "topic":
        topic = job.get("topic")
        if not topic:
            print("topic mode requires a 'topic' field", file=sys.stderr)
            return 1
        with tempfile.TemporaryDirectory(prefix="manimater_topic_") as tmp:
            tmp_path = Path(tmp)
            final = _run_topic_agent(topic, tmp_path, seconds, quality, workers)
            shutil.copyfile(final, output_path)
        print(f"Topic render complete -> {output_path}")
        return 0

    # ---- Direct storyboard mode ----
    storyboard = job.get("storyboard")
    if not storyboard:
        print("storyboard mode requires a 'storyboard' field", file=sys.stderr)
        return 1

    sb, errors = validate(storyboard)
    if errors:
        # Normalize known fixable issues and retry once:
        valid_kinds = {"takeaway", "definition", "warning"}
        for scene in storyboard.get("scenes", []):
            if scene.get("component") == "callout":
                kind = scene.get("params", {}).get("kind")
                if kind not in valid_kinds:
                    scene["params"]["kind"] = "takeaway"
        sb, errors = validate(storyboard)
        if errors:
            print("Storyboard validation failed:", file=sys.stderr)
            for e in errors:
                print(f"  - {e}", file=sys.stderr)
            return 1

    scenes = sb.scenes
    print(f"Valid storyboard: {len(scenes)} scene(s)")

    with tempfile.TemporaryDirectory(prefix="manimater_storyboard_") as tmp:
        tmp_path = Path(tmp)
        rendered: list[Path] = []

        async def _render_all() -> None:
            for i, scene in enumerate(scenes, start=1):
                scene_dir = tmp_path / f"_scene_{i:03d}"
                scene_dir.mkdir(parents=True, exist_ok=True)

                # Use scene duration from narration length estimate, clamped.
                duration = max(MIN_SCENE_S, min(MAX_SCENE_S, seconds))

                print(f"[{i}/{len(scenes)}] Rendering {scene.component} ({duration:.1f}s) ...")
                rendered_video = render(
                    name=scene.component,
                    params=scene.params,
                    seconds=duration,
                    quality=quality,
                    out=scene_dir,
                )
                video = tmp_path / f"scene_{i:03d}.mp4"
                shutil.copyfile(rendered_video, video)
                rendered.append(video)
                print(f"      -> {video.name}")

        asyncio.run(_render_all())

        rendered.sort(key=lambda p: int(p.stem.split("_")[1]))
        _concat_videos(rendered, output_path)

    print(f"Storyboard render complete -> {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
