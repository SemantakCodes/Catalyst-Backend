from typing import Literal
from pydantic import BaseModel, Field


class RouterOutput(BaseModel):
    engine: Literal["3d_contyer", "2d_math"]
    scene: str
    params: dict[str, float]
    narration: str
    steps: list[str]


class JobResponse(BaseModel):
    job_id: str
    status: Literal["queued", "rendering", "done", "failed"]
    engine: str
    scene: str
    params: dict[str, float]
    steps: list[str]
    video_url: str | None = None
    cached: bool = False
    render_time_sec: float | None = None
    error: str | None = None
