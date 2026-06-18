"""Vision Client — HTTP wrapper for Phi Silica Vision microservice (localhost:5100).

Falls back to realistic, industry-specific mock descriptions when the service is
unavailable. Ported from CDW-Vision-Showcase-v2; kept verbatim except for this
docstring. The on-device vision tab in each industry pipes the result of these
calls into the SLM (see ov_engine + industries/vision_handlers).
"""

import io
import time
import requests
from dataclasses import dataclass

VISION_URL = "http://localhost:5100"
TIMEOUT = 30


@dataclass
class VisionResult:
    description: str
    source: str  # "phi_silica" or "mock"
    latency_ms: float
    category: str = ""
    severity: str = ""
    confidence: int = 0


def _check_available() -> bool:
    try:
        r = requests.get(f"{VISION_URL}/health", timeout=3)
        data = r.json()
        return data.get("phi_silica_available", False)
    except Exception:
        return False


_available = None


def is_available() -> bool:
    global _available
    if _available is None:
        _available = _check_available()
    return _available


def reset_availability() -> None:
    """Force re-check on next call. Used by /warmup endpoint."""
    global _available
    _available = None


def describe_image(image_bytes: bytes, kind: str = "detailed", context: str = "oilgas") -> VisionResult:
    """Describe an image using Phi-3.5-Vision (OpenVINO GPU) first, then Phi-Silica, then mock."""
    # Preferred: Phi-3.5-Vision-Instruct running locally on the Arc GPU.
    try:
        import phi35_vision_client as _phi35
        if _phi35.is_available():
            r = _phi35.describe_image(image_bytes, kind=kind, context=context)
            if r.source != "mock":
                return r
    except Exception as e:
        print(f"[Vision] phi35 path errored: {e}")

    if is_available():
        try:
            start = time.time()
            r = requests.post(
                f"{VISION_URL}/describe",
                files={"image": ("photo.jpg", io.BytesIO(image_bytes), "image/jpeg")},
                data={"kind": kind},
                timeout=TIMEOUT,
            )
            elapsed = (time.time() - start) * 1000
            data = r.json()
            if "error" not in data:
                return VisionResult(
                    description=data.get("description", ""),
                    source="phi_silica",
                    latency_ms=elapsed,
                )
        except Exception as e:
            print(f"[Vision] Describe failed: {e}")

    return _mock_describe(context)


def classify_image(image_bytes: bytes) -> VisionResult:
    """Classify an image using Phi-3.5-Vision (OpenVINO GPU) first, then Phi-Silica, then mock."""
    try:
        import phi35_vision_client as _phi35
        if _phi35.is_available():
            r = _phi35.classify_image(image_bytes)
            if r.source != "mock":
                return r
    except Exception as e:
        print(f"[Vision] phi35 path errored: {e}")

    if is_available():
        try:
            start = time.time()
            r = requests.post(
                f"{VISION_URL}/classify",
                files={"image": ("photo.jpg", io.BytesIO(image_bytes), "image/jpeg")},
                timeout=TIMEOUT,
            )
            elapsed = (time.time() - start) * 1000
            data = r.json()
            if "error" not in data:
                return VisionResult(
                    description=data.get("explanation", ""),
                    source="phi_silica",
                    latency_ms=elapsed,
                    category=data.get("category", ""),
                    severity=data.get("severity", ""),
                    confidence=data.get("confidence", 0),
                )
        except Exception as e:
            print(f"[Vision] Classify failed: {e}")

    return _mock_classify()


# ── Mock Fallbacks ────────────────────────────────────────────

def _mock_describe(context: str = "oilgas") -> VisionResult:
    if context == "healthcare":
        desc = (
            "The image shows a clinician in protective gear holding a printed sheet of "
            "brain MRI scans against a light background. The sheet contains approximately "
            "20-25 axial cross-sectional slices of a human brain arranged in a grid pattern, "
            "progressing from superior to inferior cuts. The images appear to be T1-weighted "
            "MRI sequences showing clear grey-white matter differentiation. The ventricles "
            "are visible in multiple slices with apparent mild asymmetry. There are areas "
            "of increased signal intensity in the right temporal region that may warrant "
            "further evaluation. No obvious mass effect or midline shift is observed."
        )
    elif context in ("oilgas", "energy"):
        desc = (
            "The image shows an above-ground section of a 12-inch carbon-steel transmission "
            "pipeline with a flanged joint. External coating is visibly delaminated over a "
            "patch roughly 0.6 m² near the bottom-of-pipe (6 o'clock) position. Pitting "
            "corrosion is evident along the bottom of the pipe and at the flange neck, with "
            "rust streaking. Flange bolting shows surface oxidation. No through-wall leak is "
            "visible. Pipe supports, cathodic-protection lead, and adjacent valves appear "
            "engaged and intact. Background shows arid, desert-like terrain consistent with "
            "a Permian Basin well-pad."
        )
    else:
        desc = (
            "The image shows an above-ground section of carbon-steel pipeline with external "
            "coating delamination and surface corrosion at a flanged joint."
        )
    return VisionResult(
        description=desc,
        source="mock",
        latency_ms=150.0,
    )


def _mock_classify() -> VisionResult:
    return VisionResult(
        description=(
            "The image shows visible damage to a concrete structural element. There are "
            "multiple linear cracks extending from a corner joint, with evidence of "
            "displacement along the primary fracture line. The crack width appears to "
            "exceed 3mm in several locations with debris accumulation."
        ),
        source="mock",
        latency_ms=180.0,
        category="Structural Crack",
        severity="High",
        confidence=87,
    )
