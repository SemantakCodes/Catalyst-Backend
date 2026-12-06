from abc import ABC, abstractmethod
from typing import Any


class BaseEngineAdapter(ABC):
    """Interface every render engine adapter must implement."""

    @abstractmethod
    def validate_request(self, payload: dict) -> dict:
        """Return canonicalized params for the given raw request payload."""
        raise NotImplementedError

    @abstractmethod
    def canonical_cache_payload(self, params: dict) -> str:
        """Stable JSON string used for SHA-256 cache key derivation."""
        raise NotImplementedError

    @abstractmethod
    async def render(self, job_id: str, params: dict, work_dir: str,
                     narration: str | None, voice: str = "en-US-AriaNeural",
                     audio_path: str | None = None) -> str:
        """Render and return the final output MP4 path."""
        raise NotImplementedError


__all__ = ["BaseEngineAdapter"]
