from typing import Any, Literal
from pydantic import BaseModel, Field


class RouterOutput(BaseModel):
    engine: Literal["3d_contyer", "2d_math"]
    scene: str
    params: dict[str, Any]
    narration: str
    steps: list[str]


class RenderRequest(BaseModel):
    engine: Literal["3d_contyer", "2d_math"]
    scene: str
    params: dict[str, Any]
    storyboard: dict[str, Any] | None = None
    narration: str | None = None
    mode: Literal["direct", "topic"] = "direct"


class JobResponse(BaseModel):
    job_id: str
    status: Literal["queued", "routing", "synthesizing_audio", "rendering_video", "done", "failed"]
    engine: str
    scene: str
    params: dict[str, Any]
    steps: list[str]
    stage: Literal["queued", "routing", "synthesizing_audio", "rendering_video", "done", "failed"]
    video_url: str | None = None
    cached: bool = False
    render_time_sec: float | None = None
    elapsed_sec: float | None = None
    error: str | None = None
