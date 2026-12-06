import os
import re
import base64
import httpx
from PIL import Image

from app.config import settings
from app.schemas import RouterOutput


DEFAULT_PARAMS = {"v0": 40.0, "angle_deg": 45.0, "height": 12.0, "gravity": 9.81}

# Prompt keywords that indicate 3D physics rendering (Contyer engine).
_PHYSICS_KEYWORDS = [
    "projectile", "ball", "thrown", "throw", "gravity", "velocity", "cliff",
    "launch", "trajectory", "m/s", "angle", "degrees", "falling", "kinematic",
    "parabolic", "range", "height", "v0", "initial velocity",
]

# Prompt keywords that indicate 2D math / CS / ML / circuits (Manimater engine).
_TWO_D_KEYWORDS = [
    "binary search tree", "bst", "neural network", "bar chart", "graph", "plot",
    "quadratic", "function", "circuit", "motor", "synchronous", "pid", "cpu",
    "pipeline", "transformer", "attention", "kv cache", "sort", "stack", "queue",
    "graph traversal", "phasor", "transformer", "triangle", "power", "waveform",
]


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


# ---------------------------------------------------------------------------
# Compact 2D storyboard menu (zero-plugin built-in components only).
# Each entry: (narration, scenes) where scenes are 2 snappy 5-6s scenes.
# ---------------------------------------------------------------------------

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
        layers = params.get("layers", [3, 4, 2])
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
        plant = params.get("plant", "first order")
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
            # Map keyword to scene slug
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
    """Deterministic regex/keyword extractor.

    Classifies 3D physics vs 2D math/CS/ML/circuits explainer prompts.
    For 2D, builds a direct storyboard JSON from the compact menu (no manimate imports).
    """
    p = prompt.lower()

    # 3D physics detection
    is_physics = any(kw in p for kw in _PHYSICS_KEYWORDS)

    # 2D detection takes precedence for explainer/math topics
    scene_slug = _classify_2d(p)

    if scene_slug and not is_physics:
        # --- 2D math explainer ---
        # Extract any numeric params the user mentioned
        params: dict = {}
        m = re.search(r"(\d+(?:\.\d+)?)\s*pole", p)
        if m:
            params["poles"] = int(float(m.group(1)))
        m = re.search(r"(\d+(?:\.\d+)?)\s*hz", p)
        if m:
            params["frequency_hz"] = float(m.group(1))
        m = re.search(r"layers?\s*(?:of|:)?\s*(\[[\d,\s]+\])", p)
        if m:
            try:
                params["layers"] = eval(m.group(1))  # safe: only digits/commas/brackets
            except Exception:
                params["layers"] = [3, 4, 2]
        m = re.search(r"values?\s*(?:of|:)?\s*(\[[\d,\s]+\])", p)
        if m:
            try:
                params["values"] = eval(m.group(1))
            except Exception:
                params["values"] = [8, 3, 10, 1, 6, 14]

        narration, storyboard, steps = _2d_menu(scene_slug, params)

        return RouterOutput(
            engine="2d_math",
            scene=scene_slug,
            params={"storyboard": storyboard, "seconds": 5.5, "quality": "low", "workers": 2, **params},
            narration=narration,
            steps=steps,
        )

    # --- 3D physics (default) ---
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
