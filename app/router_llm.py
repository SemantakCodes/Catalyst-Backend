import json
import logging
import os
import re
import base64
import httpx
from PIL import Image

from app.config import settings
from app.schemas import RouterOutput

logger = logging.getLogger("catalyst.router")

# ---------------------------------------------------------------------------
# Compact system prompt (~400-600 tokens) for Ollama router.
# ---------------------------------------------------------------------------

ROUTER_SYSTEM_PROMPT = """You are an AI router for a physics/math video backend. Read the user's text prompt and/or uploaded textbook image, then return ONE JSON object only. No markdown, no prose, no code fences.

Choose engine:
- "3d_contyer": 3D spatial physics / projectile motion. scene="projectile_motion". params: {v0: float m/s, angle_deg: float, height: float m, gravity: float}.
- "2d_math": math plots, CS, ML, circuits, control systems, conceptual explainers. Return a "storyboard" with 2-3 compact scenes.

2D component menu (exact param keys):
- title_card: {title: string, subtitle: string}
- function_plot: {expression: string, title: string, x_label: string, y_label: string}
- bar_chart: {labels: string[], values: number[], title: string, unit: string}
- circuit: {elements: string[], title: string}
- synchronous_motor: {poles: int, frequency_hz: number}
- binary_search_tree: {values: number[], traversal: string}
- neural_network: {layers: number[], forward_pass: bool}
- pid_response: {plant: string, kp: number, ki: number, kd: number}
- callout: {text: string, kind: string}

Output schema:
{
  "engine": "3d_contyer" | "2d_math",
  "scene": string (e.g. "projectile_motion", "function_plot"),
  "params": object (engine-native numeric/string params),
  "storyboard": object|null (required for 2d_math; {title: string, scenes: [{component, params, narration}]}),
  "narration": string (1-2 spoken sentences),
  "steps": string[] (analytical formula/concept steps)
}

Rules:
- Always include concise narration and steps.
- For 3d_contyer, params must contain v0, angle_deg, height, gravity.
- For 2d_math, storyboard scenes: 2-3, each with component, params, narration.
- Use defaults from the menu if user values are missing.
- Return valid JSON only.
"""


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


def image_to_raw_b64(image_path: str) -> str:
    """Return raw base64-encoded image (no data URL prefix) for Ollama."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def _strip_code_fences(text: str) -> str:
    """Remove accidental markdown code fences from model output."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*\n?", "", text)
    text = re.sub(r"\n?```\s*$", "", text)
    return text.strip()


def _validate_router_output(data: dict) -> RouterOutput:
    """Validate parsed JSON against RouterOutput schema."""
    return RouterOutput(**data)


async def _ollama(prompt: str, image_path: str | None) -> RouterOutput:
    """Route via Ollama /api/chat with retry guard and fallback."""

    messages: list[dict] = [{"role": "system", "content": ROUTER_SYSTEM_PROMPT}]
    user_content: dict = {"role": "user", "content": prompt}

    if image_path:
        user_content["images"] = [image_to_raw_b64(image_path)]

    messages.append(user_content)

    payload = {
        "model": settings.OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "think": False,
        "format": "json",
        "keep_alive": settings.OLLAMA_KEEP_ALIVE,
        "options": {
            "temperature": 0.1,
            "num_ctx": settings.OLLAMA_NUM_CTX,
        },
    }

    last_error = ""

    for attempt in range(2):
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(
                    f"{settings.OLLAMA_URL}/api/chat", json=payload
                )
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            last_error = f"Ollama unreachable: {exc}"
            logger.warning(last_error)
            break

        content = data.get("message", {}).get("content", "")
        if not content:
            last_error = "Empty response from Ollama"
            logger.warning(last_error)
            continue

        content = _strip_code_fences(content)

        try:
            parsed = json.loads(content)
            return _validate_router_output(parsed)
        except Exception as exc:
            last_error = f"Parse/validate error (attempt {attempt + 1}): {exc}"
            logger.warning(last_error)
            if attempt == 0:
                # One correction turn
                messages.append(
                    {
                        "role": "assistant",
                        "content": content,
                    }
                )
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous output failed validation: "
                            f"{last_error}. Return ONLY valid JSON matching the schema. No markdown."
                        ),
                    }
                )
                payload["messages"] = messages
                continue
            break

    # Fallback
    if settings.LLM_FALLBACK_TO_MOCK:
        logger.error(f"Ollama routing failed ({last_error}); falling back to offline_mock")
        return offline_mock(prompt)
    raise RuntimeError(last_error)


# ---------------------------------------------------------------------------
# Offline mock (deterministic fallback) - unchanged logic, kept for fallback.
# ---------------------------------------------------------------------------

DEFAULT_PARAMS = {"v0": 40.0, "angle_deg": 45.0, "height": 12.0, "gravity": 9.81}

_PHYSICS_KEYWORDS = [
    "projectile", "ball", "thrown", "throw", "gravity", "velocity", "cliff",
    "launch", "trajectory", "m/s", "angle", "degrees", "falling", "kinematic",
    "parabolic", "range", "height", "v0", "initial velocity",
]

_TWO_D_KEYWORDS = [
    "binary search tree", "bst", "neural network", "bar chart", "graph", "plot",
    "quadratic", "function", "circuit", "motor", "synchronous", "pid", "cpu",
    "pipeline", "transformer", "attention", "kv cache", "sort", "stack", "queue",
    "graph traversal", "phasor", "transformer", "triangle", "power", "waveform",
]


def _storyboard(title: str, scenes: list[dict]) -> dict:
    return {"title": title, "scenes": scenes}


def _scene(component: str, params: dict, narration: str, seconds: float = 5.5) -> dict:
    return {"component": component, "params": params, "narration": narration}


def _2d_menu(scene_slug: str, params: dict) -> tuple[str, dict, list[str]]:
    """Return (narration, storyboard, steps) for a known 2D scene slug."""
    steps: list[str] = []

    if scene_slug == "binary_search_tree":
        values = params.get("values", [8, 3, 10, 1, 6, 14])
        traversal = params.get("traversal", "inorder")
        narration = (
            f"A binary search tree built from {values}, traversed in {traversal} order."
        )
        storyboard = _storyboard("Binary Search Tree", [
            _scene("title_card", {"title": "Binary Search Tree", "subtitle": f"Insert: {values}"},
                   "Building a binary search tree, then walking it.", 5.0),
            _scene("binary_search_tree", {"values": values, "traversal": traversal},
                   f"{traversal.capitalize()} traversal: visiting nodes in order.", 5.5),
            _scene("callout", {"text": "BST search takes O(log n) on a balanced tree.", "kind": "takeaway"},
                   "That is the binary search tree in a nutshell.", 5.0),
        ])
        steps = [
            f"1. Insert values {values} into a binary search tree.",
            f"2. Perform {traversal} traversal to visit nodes in sorted order.",
            "3. Search time is O(log n) on a balanced tree, O(n) worst case.",
        ]
        return narration, storyboard, steps

    if scene_slug == "neural_network":
        layers = params.get("layers", [3, 5, 4, 2])
        narration = f"A feed-forward neural network with layers {layers}."
        storyboard = _storyboard("Neural Network", [
            _scene("title_card", {"title": "Neural Network", "subtitle": f"Layers: {layers}"},
                   "Visualizing a feed-forward neural network layer by layer.", 5.0),
            _scene("neural_network", {"layers": layers, "forward_pass": True},
                   "Forward pass: activations flow from input to output.", 5.5),
            _scene("callout", {"text": "Each layer transforms the input toward the output.", "kind": "takeaway"},
                   "That is the neural network in a nutshell.", 5.0),
        ])
        steps = [
            f"1. Define layer sizes: {layers}.",
            "2. Propagate input forward through weighted layers.",
            "3. Apply activation at each neuron to produce output.",
        ]
        return narration, storyboard, steps

    if scene_slug == "bar_chart":
        labels = params.get("labels", ["A", "B", "C"])
        values = params.get("values", [3, 5, 4])
        title = params.get("title", "Bar Chart")
        narration = f"A bar chart comparing {title.lower()}."
        storyboard = _storyboard("Bar Chart", [
            _scene("title_card", {"title": title, "subtitle": "Comparing values"},
                   f"Bar chart showing {title}.", 5.0),
            _scene("bar_chart", {"labels": labels, "values": values, "title": title},
                   "Each bar height encodes its value.", 5.5),
            _scene("callout", {"text": "The tallest bar represents the maximum value.", "kind": "takeaway"},
                   "That is the bar chart in a nutshell.", 5.0),
        ])
        steps = [
            f"1. Categories: {labels}.",
            f"2. Values: {values}.",
            "3. Bar height is proportional to value.",
        ]
        return narration, storyboard, steps

    if scene_slug == "function_plot":
        expression = params.get("expression", "sin(x)")
        title = params.get("title", "Function Plot")
        narration = f"Plotting the function {expression}."
        storyboard = _storyboard("Function Plot", [
            _scene("title_card", {"title": title, "subtitle": f"y = {expression}"},
                   f"Plotting y = {expression}.", 5.0),
            _scene("function_plot", {"expression": expression, "title": title,
                                    "x_label": "x", "y_label": "y"},
                   f"The curve of y = {expression}.", 5.5),
            _scene("callout", {"text": f"y = {expression} visualized on Cartesian axes.", "kind": "takeaway"},
                   "That is the function plot in a nutshell.", 5.0),
        ])
        steps = [
            f"1. Function: y = {expression}.",
            "2. Sample x across the domain.",
            "3. Plot y values as a continuous curve.",
        ]
        return narration, storyboard, steps

    if scene_slug == "circuit":
        elements = params.get("elements", ["battery:12 V", "resistor:R", "lamp:L"])
        title = params.get("title", "Series Circuit")
        narration = f"A series circuit: {', '.join(elements)}."
        storyboard = _storyboard("Series Circuit", [
            _scene("title_card", {"title": title, "subtitle": "Current flow"},
                   f"Circuit: {title}.", 5.0),
            _scene("circuit", {"elements": elements, "title": title},
                   "Animated current flows around the closed loop.", 5.5),
            _scene("callout", {"text": "Current is the same everywhere in a series circuit.", "kind": "takeaway"},
                   "That is the series circuit in a nutshell.", 5.0),
        ])
        steps = [
            f"1. Elements: {', '.join(elements)}.",
            "2. Current flows around the closed loop.",
            "3. Series current is identical through each element.",
        ]
        return narration, storyboard, steps

    if scene_slug == "synchronous_motor":
        poles = params.get("poles", 2)
        frequency_hz = params.get("frequency_hz", 50)
        ns = 120 * frequency_hz / poles
        narration = (
            f"A synchronous motor with {poles} poles at {frequency_hz} Hz runs at exactly {ns:g} rpm."
        )
        storyboard = _storyboard("Synchronous Motor", [
            _scene("title_card", {"title": "Synchronous Motor", "subtitle": f"Ns = {ns:g} rpm"},
                   "The rotor locks onto the rotating stator field.", 5.0),
            _scene("synchronous_motor", {"poles": poles, "frequency_hz": frequency_hz},
                   "Rotor turns at exactly synchronous speed.", 5.5),
            _scene("callout", {"text": "The motor runs at exactly synchronous speed, no slip.", "kind": "takeaway"},
                   "That is the synchronous motor in a nutshell.", 5.0),
        ])
        steps = [
            f"1. Poles: {poles}, supply: {frequency_hz} Hz.",
            f"2. Synchronous speed Ns = 120 × {frequency_hz} / {poles} = {ns:g} rpm.",
            "3. Rotor locks to the rotating field (zero slip).",
        ]
        return narration, storyboard, steps

    if scene_slug == "pid_response":
        plant = params.get("plant", "second_order")
        kp = params.get("kp", 1.0)
        ki = params.get("ki", 0.1)
        kd = params.get("kd", 0.01)
        narration = f"PID response: Kp={kp}, Ki={ki}, Kd={kd} on a {plant} plant."
        storyboard = _storyboard("PID Response", [
            _scene("title_card", {"title": "PID Control", "subtitle": f"Plant: {plant}"},
                   "PID tuning on a step response.", 5.0),
            _scene("pid_response", {"plant": plant, "kp": kp, "ki": ki, "kd": kd},
                   "Proportional, integral, and derivative terms shape the response.", 5.5),
            _scene("callout", {"text": "Derivative action damps overshoot; integral closes steady-state error.", "kind": "takeaway"},
                   "That is PID control in a nutshell.", 5.0),
        ])
        steps = [
            f"1. Plant: {plant}.",
            f"2. Gains: Kp={kp}, Ki={ki}, Kd={kd}.",
            "3. Integral removes offset; derivative reduces overshoot.",
        ]
        return narration, storyboard, steps

    if scene_slug == "cpu_pipeline":
        program = params.get("program", ["ADD", "LOAD", "STORE", "JUMP"])
        forwarding = params.get("forwarding", True)
        branch_policy = params.get("branch_policy", "predict not taken")
        narration = f"A 5-stage CPU pipeline: {', '.join(program)}."
        storyboard = _storyboard("CPU Pipeline", [
            _scene("title_card", {"title": "CPU Pipeline", "subtitle": "5 stages: IF ID EX MEM WB"},
                   "Cycle-by-cycle pipeline execution.", 5.0),
            _scene("cpu_pipeline", {"program": program, "forwarding": forwarding,
                                    "branch_policy": branch_policy},
                   "Instructions flow through IF, ID, EX, MEM, WB stages.", 5.5),
            _scene("callout", {"text": "Forwarding reduces data hazards; stalls handle structural conflicts.", "kind": "takeaway"},
                   "That is the CPU pipeline in a nutshell.", 5.0),
        ])
        steps = [
            f"1. Program: {', '.join(program)}.",
            "2. Five stages: Fetch, Decode, Execute, Memory, Writeback.",
            "3. Forwarding bypasses results to avoid stalls.",
        ]
        return narration, storyboard, steps

    # Fallback: generic bullet_points explainer
    topic = params.get("topic", scene_slug)
    narration = f"An explainer about {topic}."
    storyboard = _storyboard(topic.replace("_", " ").title(), [
        _scene("title_card", {"title": topic.replace("_", " ").title(), "subtitle": "Overview"},
               f"Explaining {topic}.", 5.0),
        _scene("bullet_points", {"heading": f"Key ideas: {topic}",
                                 "points": ["Concept definition", "How it works", "Why it matters"]},
               "Three key points about the topic.", 5.5),
        _scene("callout", {"text": f"{topic} explained.", "kind": "takeaway"},
               "That is the explainer in a nutshell.", 5.0),
    ])
    steps = [
        f"1. Define {topic}.",
        "2. Explain the mechanism.",
        "3. Summarize the takeaway.",
    ]
    return narration, storyboard, steps


def _classify_2d(prompt_lower: str) -> str | None:
    """Return a 2D scene slug if the prompt matches a known 2D topic, else None."""
    for kw in _TWO_D_KEYWORDS:
        if kw in prompt_lower:
            kw_map = {
                "binary search tree": "binary_search_tree",
                "bst": "binary_search_tree",
                "neural network": "neural_network",
                "bar chart": "bar_chart",
                "quadratic": "function_plot",
                "function plot": "function_plot",
                "circuit": "circuit",
                "motor": "synchronous_motor",
                "synchronous": "synchronous_motor",
                "pid": "pid_response",
                "cpu": "cpu_pipeline",
                "pipeline": "cpu_pipeline",
                "transformer": "neural_network",
                "attention": "neural_network",
                "kv cache": "neural_network",
                "sort": "binary_search_tree",
                "stack": "binary_search_tree",
                "queue": "binary_search_tree",
                "graph traversal": "binary_search_tree",
                "phasor": "circuit",
                "power triangle": "circuit",
                "waveform": "circuit",
                "graph": "bar_chart",
                "plot": "function_plot",
            }
            return kw_map.get(kw)
    return None


def offline_mock(prompt: str) -> RouterOutput:
    """Deterministic regex/keyword extractor (fallback)."""
    p = prompt.lower()

    is_physics = any(kw in p for kw in _PHYSICS_KEYWORDS)
    scene_slug = _classify_2d(p)

    if scene_slug and not is_physics:
        params: dict = {}
        m = re.search(r"(\d+(?:\.\d+)?)\s*pole", p)
        if m:
            params["poles"] = int(float(m.group(1)))
        m = re.search(r"(\d+(?:\.\d+)?)\s*hz", p)
        if m:
            params["frequency_hz"] = float(m.group(1))

        narration, storyboard, steps = _2d_menu(scene_slug, params)

        return RouterOutput(
            engine="2d_math",
            scene=scene_slug,
            params={"storyboard": storyboard, "seconds": 5.5, "quality": "low", "workers": 2, **params},
            narration=narration,
            steps=steps,
        )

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


async def route(prompt: str, image_path: str | None = None) -> RouterOutput:
    mode = settings.LLM_MODE
    if mode == "ollama":
        return await _ollama(prompt, image_path)
    return offline_mock(prompt)
