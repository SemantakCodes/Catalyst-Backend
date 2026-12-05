import os
import re
import base64
import httpx
from PIL import Image

from app.config import settings
from app.schemas import RouterOutput


DEFAULT_PARAMS = {"v0": 40.0, "angle_deg": 45.0, "height": 12.0, "gravity": 9.81}


def resize_image_for_vision(image_path: str, max_width: int = 1024) -> str:
    """Resize an uploaded image to max_width px wide JPEG. Returns new path."""
    img = Image.open(image_path)
    if img.width > max_width:
        ratio = max_width / img.width
        new_height = int(img.height * ratio)
        img = img.resize((max_width, new_height), Image.LANCZOS)
    out_path = image_path.rsplit(".", 1)[0] + "_vision.jpg"
    img.convert("RGB").save(out_path, "JPEG", quality=85)
    return out_path


def image_to_data_url(image_path: str) -> str:
    ext = os.path.splitext(image_path)[1].lower().lstrip(".")
    mime = f"image/{ext}" if ext in ("png", "jpg", "jpeg", "webp") else "image/jpeg"
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def offline_mock(prompt: str) -> RouterOutput:
    """Deterministic regex/keyword extractor for projectile prompts."""
    p = prompt.lower()
    params = dict(DEFAULT_PARAMS)

    m = re.search(r"(\d+(?:\.\d+)?)\s*m/?s", p)
    if m:
        params["v0"] = float(m.group(1))
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:deg|degrees?)", p)
    if m:
        params["angle_deg"] = float(m.group(1))
    m = re.search(r"(\d+(?:\.\d+)?)\s*m\b(?!/?\s*s)", p)
    if m:
        params["height"] = float(m.group(1))
    m = re.search(r"gravity\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)", p)
    if m:
        params["gravity"] = float(m.group(1))

    v0 = params["v0"]
    angle = params["angle_deg"]
    h = params["height"]
    g = params["gravity"]

    import math
    rad = math.radians(angle)
    vx = v0 * math.cos(rad)
    vy = v0 * math.sin(rad)
    t_flight = (vy + math.sqrt(vy * vy + 2 * g * h)) / g
    range_x = vx * t_flight
    max_h = h + (vy * vy) / (2 * g)

    steps = [
        f"1. Resolve initial velocity: vx = {v0:.2f} cos({angle}°) = {vx:.2f} m/s, vy = {v0:.2f} sin({angle}°) = {vy:.2f} m/s",
        f"2. Time of flight: t = (vy + sqrt(vy^2 + 2gh)) / g = {t_flight:.2f} s",
        f"3. Horizontal range: x = vx * t = {range_x:.2f} m",
        f"4. Max height: h_max = h + vy^2 / (2g) = {max_h:.2f} m",
    ]
    narration = (
        f"A projectile launched at {v0:.0f} m/s and {angle:.0f}° from {h:.0f} m "
        f"lands after about {t_flight:.1f} s, traveling {range_x:.0f} m horizontally."
    )

    return RouterOutput(
        engine="3d_contyer",
        scene="projectile_motion",
        params=params,
        narration=narration,
        steps=steps,
    )


async def _ollama(prompt: str, image_path: str | None) -> RouterOutput:
    payload = {
        "model": settings.OLLAMA_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "format": "json",
        "stream": False,
    }
    if image_path:
        payload["messages"][0]["images"] = [image_to_data_url(image_path)]
    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(f"{settings.OLLAMA_URL}/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()
    content = data["message"]["content"]
    import json
    parsed = json.loads(content)
    return RouterOutput(**parsed)


async def _gemini(prompt: str, image_path: str | None) -> RouterOutput:
    import google.generativeai as genai

    if not settings.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY not set")
    genai.configure(api_key=settings.GEMINI_API_KEY)
    model = genai.GenerativeModel(settings.GEMINI_MODEL)
    parts = [prompt]
    if image_path:
        from PIL import Image as PILImage
        parts.append(PILImage.open(image_path))
    response = model.generate_content(
        parts,
        generation_config={"response_mime_type": "application/json"},
    )
    import json
    parsed = json.loads(response.text)
    return RouterOutput(**parsed)


async def route(prompt: str, image_path: str | None = None) -> RouterOutput:
    mode = settings.LLM_MODE
    if mode == "ollama":
        return await _ollama(prompt, image_path)
    if mode == "gemini":
        return await _gemini(prompt, image_path)
    return offline_mock(prompt)
