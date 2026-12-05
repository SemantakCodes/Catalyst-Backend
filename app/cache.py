import hashlib
import json
import os

from app.config import settings


def cache_key(engine: str, scene: str, params: dict[str, float]) -> str:
    normalized = {
        "engine": engine,
        "scene": scene,
        "params": {k: params[k] for k in sorted(params)},
    }
    payload = json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def cached_output_path(cache_hash: str) -> str:
    return f"outputs/{cache_hash}.mp4"


def is_cached(cache_hash: str) -> bool:
    return os.path.exists(cached_output_path(cache_hash))
