"""Phi-3.5-Vision-Instruct client — OpenVINO GenAI VLMPipeline.

Loads the int4 OpenVINO IR cached at:
  ~/.cache/huggingface/hub/models--OpenVINO--Phi-3.5-vision-instruct-int4-ov

Loading order: GPU (Arc) → CPU → unavailable (caller falls back to mock).
Phi-3.5-Vision is not supported on the Intel AI Boost NPU yet, so we skip
NPU and target the Arc GPU directly — the user explicitly asked for this.

Threadsafe via a lock around generate() (VLMPipeline isn't reentrant).

Drop-in compatible with vision_client.VisionResult so app.py needs no
changes — vision_client.py prefers this module when it loads successfully.
"""
from __future__ import annotations

import io
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# Re-export the existing dataclass so callers don't import two things.
from vision_client import VisionResult  # noqa: F401

_HF_REPO = "OpenVINO/Phi-3.5-vision-instruct-int4-ov"
_HF_HUB_ROOT = Path(os.path.expanduser("~/.cache/huggingface/hub"))


def _find_snapshot() -> Optional[Path]:
    """Locate the local snapshot directory for the Phi-3.5-Vision repo."""
    repo_dir = _HF_HUB_ROOT / f"models--{_HF_REPO.replace('/', '--')}"
    snaps = repo_dir / "snapshots"
    if not snaps.is_dir():
        return None
    for d in snaps.iterdir():
        if d.is_dir() and (d / "openvino_language_model.xml").exists():
            return d
        # Some packagings put the IR at the root
        if d.is_dir() and any(p.name.startswith("openvino") and p.suffix == ".xml" for p in d.iterdir()):
            return d
    return None


_DESCRIBE_PROMPTS = {
    "healthcare": (
        "You are a clinical imaging assistant. Describe this medical image in "
        "3-4 short sentences: visible anatomy, abnormal findings, what a "
        "radiologist should review next. Be precise; avoid speculation."
    ),
    "energy": (
        "You are a pipeline integrity inspector. Describe this field photo in "
        "3-4 short sentences: asset type, visible defects (corrosion, coating "
        "loss, leaks, deformation), overall condition."
    ),
    "oilgas": (
        "You are a pipeline integrity inspector. Describe this field photo in "
        "3-4 short sentences: asset type, visible defects (corrosion, coating "
        "loss, leaks, deformation), overall condition."
    ),
    "construction": (
        "You are a construction site safety inspector. Describe this photo in "
        "3-4 short sentences: trades and conditions, OSHA-relevant hazards "
        "(fall, struck-by, electrical, PPE), severity."
    ),
    "default": (
        "Describe this image in 3-4 short sentences. Be specific and concrete."
    ),
}

_CLASSIFY_PROMPT = (
    "Examine this image and respond as JSON: "
    '{"category": "<short category>", "severity": "<Low|Medium|High|Critical>", '
    '"confidence": <0-100>, "explanation": "<2-3 sentence rationale>"}'
)


@dataclass
class _State:
    pipe: object = None
    device: str = "mock"
    live: bool = False
    model: str = "phi-3.5-vision-instruct-int4-ov"
    last_error: str = ""


_state = _State()
_lock = threading.Lock()
_load_lock = threading.Lock()
_load_attempted = False


def _try_load() -> None:
    """Attempt to load the VLM pipeline. Idempotent."""
    global _load_attempted
    with _load_lock:
        if _load_attempted or _state.pipe is not None:
            return
        _load_attempted = True

        if os.environ.get("DEMO_MOCK") == "1":
            _state.last_error = "DEMO_MOCK=1 — skipping load"
            print(f"[phi35_vision] {_state.last_error}", flush=True)
            return

        snap = _find_snapshot()
        if snap is None:
            _state.last_error = (
                f"Snapshot not found under {_HF_HUB_ROOT}. "
                "Run scripts/download_models.py to fetch the Phi-3.5-Vision IR."
            )
            print(f"[phi35_vision] {_state.last_error}", flush=True)
            return

        try:
            import openvino_genai as ovg  # type: ignore
        except ImportError as e:
            _state.last_error = f"openvino_genai missing: {e}"
            print(f"[phi35_vision] {_state.last_error}", flush=True)
            return

        # Prefer Arc GPU; fall back to CPU. (NPU lacks dynamic-shape support
        # for the Phi-3.5-Vision graph at the time of writing.)
        for device in ("GPU", "CPU"):
            try:
                print(f"[phi35_vision] Loading {snap.name[:8]}… on {device}", flush=True)
                t0 = time.time()
                pipe = ovg.VLMPipeline(str(snap), device)
                # Quick smoke: a 1-token generation on a 1×1 grey image is
                # too brittle, so we just record load time.
                _state.pipe = pipe
                _state.device = device.lower()
                _state.live = True
                print(f"[phi35_vision] ready on {device} in {time.time()-t0:.1f}s", flush=True)
                return
            except Exception as e:
                _state.last_error = f"{device} load failed: {e}"
                print(f"[phi35_vision] {_state.last_error}", flush=True)
                continue


def is_available() -> bool:
    if not _load_attempted:
        _try_load()
    return _state.pipe is not None


def status() -> dict:
    return {
        "live": _state.live,
        "device": _state.device,
        "model": _state.model,
        "loaded": _state.pipe is not None,
        "last_error": _state.last_error,
    }


def reset() -> None:
    """Force re-load on next call (used by /warmup)."""
    global _load_attempted
    with _load_lock:
        _load_attempted = False
        _state.pipe = None
        _state.live = False
        _state.last_error = ""


def _to_ov_tensor(image_bytes: bytes):
    """Decode bytes -> RGB numpy -> openvino.Tensor of shape (1,H,W,3)."""
    from PIL import Image
    import numpy as np
    import openvino as ov

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    # Cap on the long side. Smaller = faster vision-encoder pass on Arc.
    # 672 keeps charts/photos legible while halving encoder cost vs 896.
    max_side = int(os.environ.get("PHI35_MAX_SIDE", "672"))
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    arr = np.array(img, dtype=np.uint8)            # (H,W,3)
    arr = np.expand_dims(arr, 0)                   # (1,H,W,3)
    return ov.Tensor(arr)


def _generate(image_bytes: bytes, prompt: str, max_new_tokens: int = 220) -> str:
    import openvino_genai as ovg
    tensor = _to_ov_tensor(image_bytes)
    cfg = ovg.GenerationConfig()
    cfg.max_new_tokens = max_new_tokens
    cfg.temperature = 0.0
    cfg.do_sample = False
    with _lock:
        result = _state.pipe.generate(prompt, images=[tensor], generation_config=cfg)
    return str(result).strip()


def describe_image(image_bytes: bytes, kind: str = "detailed", context: str = "energy") -> VisionResult:
    if not is_available():
        from vision_client import _mock_describe
        r = _mock_describe(context)
        return VisionResult(description=r.description, source="mock", latency_ms=r.latency_ms)
    prompt = _DESCRIBE_PROMPTS.get(context, _DESCRIBE_PROMPTS["default"])
    start = time.time()
    try:
        desc = _generate(image_bytes, prompt, max_new_tokens=220)
    except Exception as e:
        print(f"[phi35_vision] describe failed: {e}", flush=True)
        from vision_client import _mock_describe
        r = _mock_describe(context)
        return VisionResult(description=r.description, source="mock", latency_ms=r.latency_ms)
    return VisionResult(
        description=desc,
        source=f"phi35_vision_ov_{_state.device}",
        latency_ms=(time.time() - start) * 1000.0,
    )


def classify_image(image_bytes: bytes) -> VisionResult:
    if not is_available():
        from vision_client import _mock_classify
        return _mock_classify()
    start = time.time()
    try:
        raw = _generate(image_bytes, _CLASSIFY_PROMPT, max_new_tokens=160)
    except Exception as e:
        print(f"[phi35_vision] classify failed: {e}", flush=True)
        from vision_client import _mock_classify
        return _mock_classify()
    # Best-effort parse — Phi sometimes wraps in markdown fences.
    import json, re
    txt = raw
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            data = json.loads(m.group(0))
            return VisionResult(
                description=str(data.get("explanation", raw)),
                source=f"phi35_vision_ov_{_state.device}",
                latency_ms=(time.time() - start) * 1000.0,
                category=str(data.get("category", "")),
                severity=str(data.get("severity", "")),
                confidence=int(data.get("confidence", 0) or 0),
            )
        except Exception:
            pass
    return VisionResult(
        description=txt,
        source=f"phi35_vision_ov_{_state.device}",
        latency_ms=(time.time() - start) * 1000.0,
    )
