import hashlib
import json
import os
import subprocess

from app.config import settings


def cache_key(engine: str, scene: str, params: dict, narration: str | None = None) -> str:
    normalized = {
        "engine": engine,
        "scene": scene,
        "params": {k: params[k] for k in sorted(params)} if params else {},
        "narration": hashlib.sha256((narration or "").encode()).hexdigest()[:16],
    }
    payload = json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def cached_output_path(cache_hash: str) -> str:
    return f"outputs/{cache_hash}.mp4"


def cached_temp_path(cache_hash: str) -> str:
    return f"outputs/{cache_hash}.tmp.mp4"


def is_cached(cache_hash: str) -> bool:
    path = cached_output_path(cache_hash)
    if not os.path.exists(path):
        return False
    try:
        if os.path.getsize(path) == 0:
            return False
    except OSError:
        return False
    return True


def validate_cached(cache_hash: str) -> bool:
    """Return True only if the cached MP4 exists, is non-empty, and ffprobe can read a video stream."""
    path = cached_output_path(cache_hash)
    if not os.path.exists(path):
        return False
    try:
        if os.path.getsize(path) == 0:
            return False
    except OSError:
        return False
    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=codec_type", "-of", "default=noprint_wrappers=1:nokey=1", path],
            capture_output=True, text=True, timeout=15,
        )
        return proc.returncode == 0 and "video" in proc.stdout
    except Exception:
        return False
