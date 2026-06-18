"""OpenVINO Direct SLM Engine — second SLM path for the vision tabs.

Ported from CDW-Vision-Showcase-v2/ai_engine.py. Loads Phi-4-mini via
`openvino_genai` directly (NPU → GPU → mock), bypassing Foundry Local.

Difference from v2: every call writes a `cost_log.Event` so the unified cost
dashboard reflects vision-tab activity on the same hypothesis as the other
tabs. Foundry Local remains the SLM path for the existing 9 text tabs and the
hybrid code-gen pipeline; this module is used exclusively by the 3 vision
tabs (and the healthcare follow-up chat).

The `DEMO_MOCK=1` env var forces mock-only inference (use when demoing on a
laptop that doesn't have the NPU/GPU model cache).
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Generator, Optional

import cost_log

# ── Model config ─────────────────────────────────────────────
MODEL_CACHE = os.path.expanduser(r"~\.foundry\cache\models\Microsoft")
GPU_MODEL_DIR = "phi-4-mini-instruct-openvino-gpu-2"
GPU_MODEL_VER = "v2"
NPU_MODEL_DIR = "phi-4-mini-instruct-openvino-npu-3"
NPU_MODEL_VER = "v3"


@dataclass
class _Metrics:
    requests: int = 0
    tokens: int = 0
    total_ms: float = 0.0
    device: str = "mock"
    model: str = "none"
    live: bool = False

    def to_dict(self) -> dict:
        return {
            "requests": self.requests,
            "tokens": self.tokens,
            "avg_ms": round(self.total_ms / max(self.requests, 1), 1),
            "device": self.device,
            "model": self.model,
            "live": self.live,
        }


class _AIEngine:
    def __init__(self) -> None:
        self.metrics = _Metrics()
        self._pipe = None
        self._device: Optional[str] = None
        self._model_dir: Optional[str] = None
        self._lock = threading.Lock()
        self._load_model()

    # ── Model loading ────────────────────────────────────────

    def _prepare_model_dir(self, src_dir: str) -> str:
        """Stage model files so openvino_genai can load them.

        Foundry caches files as `openvino_model_dy.*`; OpenVINO GenAI expects
        `openvino_model.*`. Tokenizer files must sit at the root.
        """
        tmp_dir = tempfile.mkdtemp(prefix="phi4_ov_")
        for item in os.listdir(src_dir):
            src = os.path.join(src_dir, item)
            if os.path.isdir(src):
                for f in os.listdir(src):
                    fsrc = os.path.join(src, f)
                    if os.path.isfile(fsrc):
                        shutil.copy2(fsrc, os.path.join(tmp_dir, f))
            elif os.path.isfile(src):
                dest_name = item.replace("openvino_model_dy", "openvino_model")
                dst = os.path.join(tmp_dir, dest_name)
                if os.path.getsize(src) > 100_000_000:
                    try:
                        os.link(src, dst)
                    except OSError:
                        shutil.copy2(src, dst)
                else:
                    shutil.copy2(src, dst)
        return tmp_dir

    def _load_model(self) -> None:
        if os.environ.get("DEMO_MOCK") == "1":
            print("[ov_engine] DEMO_MOCK=1 — skipping hardware load, mock only", flush=True)
            return

        try:
            import openvino_genai  # noqa: F401
        except ImportError:
            print("[ov_engine] openvino-genai not installed — mock only", flush=True)
            return

        for device, model_dir, model_ver, label in [
            ("NPU", NPU_MODEL_DIR, NPU_MODEL_VER, "Intel AI Boost NPU"),
            ("GPU", GPU_MODEL_DIR, GPU_MODEL_VER, "Intel Arc GPU"),
        ]:
            src_path = os.path.join(MODEL_CACHE, model_dir, model_ver)
            if not os.path.isdir(src_path):
                print(f"[ov_engine] {device} model not found at {src_path} — skipping", flush=True)
                continue

            tmp_dir: Optional[str] = None
            try:
                print(f"[ov_engine] Trying {label}...", flush=True)
                tmp_dir = self._prepare_model_dir(src_path)
                start = time.time()
                pipe = openvino_genai.LLMPipeline(tmp_dir, device)
                load_time = time.time() - start

                result = pipe.generate("Hi", max_new_tokens=5)
                if result and len(result.strip()) > 0:
                    self._pipe = pipe
                    self._device = device
                    self._model_dir = tmp_dir
                    self.metrics.model = "phi-4-mini"
                    self.metrics.device = device.lower()
                    self.metrics.live = True
                    print(f"[ov_engine] ✅ {label} ready in {load_time:.1f}s — test: '{result.strip()}'", flush=True)
                    return
                print(f"[ov_engine] {device} test returned empty — falling through", flush=True)
            except Exception as e:
                print(f"[ov_engine] {device} load failed: {e} — falling through", flush=True)
            finally:
                if tmp_dir and self._model_dir != tmp_dir:
                    shutil.rmtree(tmp_dir, ignore_errors=True)

        print("[ov_engine] ⚠️  No hardware accelerator — mock fallback only", flush=True)

    def reconnect(self) -> bool:
        print("[ov_engine] Reconnecting...", flush=True)
        self._pipe = None
        self._device = None
        self.metrics.live = False
        self._load_model()
        return self.metrics.live

    # ── Inference ────────────────────────────────────────────

    def _ov_generate(self, prompt: str, system_msg: str) -> Generator[str, None, None]:
        """Generate, then stream output in word chunks for UI responsiveness."""
        import openvino_genai

        full_prompt = f"<|system|>{system_msg}<|end|><|user|>{prompt}<|end|><|assistant|>"
        config = openvino_genai.GenerationConfig()
        config.max_new_tokens = 1024
        config.temperature = 0.3

        with self._lock:
            start = time.time()
            result = self._pipe.generate(full_prompt, config)
            elapsed_ms = (time.time() - start) * 1000
            words = result.split()
            approx_tokens = len(words)
            speed = approx_tokens / (elapsed_ms / 1000) if elapsed_ms > 0 else 0
            print(f"[ov_engine] {self._device} done: ~{approx_tokens} tokens, "
                  f"{elapsed_ms:.0f}ms, ~{speed:.1f} tok/s", flush=True)
            self.metrics.requests += 1
            self.metrics.tokens += approx_tokens
            self.metrics.total_ms += elapsed_ms

            for word in words:
                yield word + " "

    # ── Public interface ─────────────────────────────────────

    @property
    def is_live(self) -> bool:
        return self._pipe is not None

    def query_stream(
        self,
        prompt: str,
        system_msg: str,
        module: str,
        *,
        tab: str = "vision",
    ) -> Generator[str, None, None]:
        """Stream inference with hardware fallback chain.

        Records exactly one `cost_log.Event` per call (stage="vision-slm",
        route="local"). When the pipeline crashes, falls back to mock and
        still records the event so the dashboard counts it.
        """
        force_mock = os.environ.get("DEMO_MOCK") == "1"
        path = "ov"

        # Real hardware inference — primary path
        if self._pipe is not None and not force_mock:
            start_ms = time.time()
            in_tokens = (len(prompt) + len(system_msg)) // 4
            out_tokens = 0
            buf: list[str] = []
            try:
                for chunk in self._ov_generate(prompt, system_msg):
                    out_tokens += 1
                    buf.append(chunk)
                    yield chunk
                if buf:
                    cost_log.record(
                        tab=tab, stage="vision-slm", route="local",
                        model=self.metrics.model,
                        device=(self._device or "cpu").lower(),
                        input_tokens=in_tokens, output_tokens=out_tokens,
                        duration_ms=int((time.time() - start_ms) * 1000),
                        meta={"module": module, "path": "openvino"},
                    )
                    return
                print(f"[ov_engine] {self._device} produced no tokens — falling to mock", flush=True)
            except Exception as e:
                print(f"[ov_engine] {self._device} inference failed: {e} — falling to mock", flush=True)
            path = "mock-after-fail"

        # Fallback: mock stream
        if force_mock and self._pipe is not None:
            self.metrics.device = (self._device or "npu").lower()
            self.metrics.model = "phi-4-mini"
            print(f"[ov_engine] DEMO_MOCK=1 — formatted mock for {module}", flush=True)
        else:
            print(f"[ov_engine] Mock fallback for {module}", flush=True)

        start_ms = time.time()
        in_tokens = (len(prompt) + len(system_msg)) // 4
        out_tokens = 0
        for chunk in self._mock_stream(module):
            out_tokens += 1
            yield chunk
        cost_log.record(
            tab=tab, stage="vision-slm", route="local",
            model="phi-4-mini (mock)" if path == "mock-after-fail" else "phi-4-mini",
            device=self.metrics.device or "mock",
            input_tokens=in_tokens, output_tokens=out_tokens,
            duration_ms=int((time.time() - start_ms) * 1000),
            meta={"module": module, "path": path if path != "ov" else "mock"},
        )

    def _mock_stream(self, module: str) -> Generator[str, None, None]:
        resp = MOCK_RESPONSES.get(module, MOCK_RESPONSES["general"])
        words = resp.split(" ")
        for i, word in enumerate(words):
            yield word + " "
            if i < 10:
                time.sleep(0.03)
            elif "---" in word or "|" in word:
                time.sleep(0.08)
            else:
                time.sleep(0.06)


# ── Singleton ────────────────────────────────────────────────
_engine_lock = threading.Lock()
_engine: Optional[_AIEngine] = None


def engine() -> _AIEngine:
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = _AIEngine()
    return _engine


def query_stream(prompt: str, system_msg: str, module: str, *, tab: str = "vision"):
    return engine().query_stream(prompt, system_msg, module, tab=tab)


def status() -> dict:
    e = engine()
    return {
        "live": e.is_live,
        "device": e.metrics.device,
        "model": e.metrics.model,
        "requests": e.metrics.requests,
        "tokens": e.metrics.tokens,
    }


def warmup() -> dict:
    """Force engine init (idempotent)."""
    e = engine()
    return e.metrics.to_dict()


# ── Mock Responses ────────────────────────────────────────────
# Lifted verbatim from CDW-Vision-Showcase-v2 — these are demo-tuned and worth
# preserving as-is. Keys map to `module` strings used by vision_handlers.

MOCK_RESPONSES = {
    "general": "Analysis complete. Processed entirely on-device.",

    "asset_inspection": """## 🛢️ Asset Integrity Inspection Report

### Asset Classification
**Asset Type:** Above-ground carbon-steel transmission pipeline — 12" diameter, flanged joint
**Service:** Natural-gas gathering (sour service, H₂S present)
**Location:** Permian Basin — Section 14, Pad B-3
**Inspection ID:** AIT-2026-0521-014

### Visual Assessment Summary
The Intel NPU identified pitting corrosion along the bottom-of-pipe (6 o'clock) clock position, with localized metal loss at a welded flange neck. External coating is delaminated over a ~0.6 m² area; flange bolting shows surface oxidation but no visible thread degradation.

### Detailed Findings

| # | Finding | Code Reference | Status | Severity |
|---|---------|----------------|--------|----------|
| 1 | External pitting — bottom of pipe | API 570 §6.3 | 🔴 FAIL | High |
| 2 | Coating delamination ~0.6 m² | NACE SP0169 §5 | ⚠️ CONCERN | High |
| 3 | Flange bolt surface oxidation | ASME B16.5 §6.4 | ⚠️ NOTE | Moderate |
| 4 | No visible through-wall leak | ASME B31.8 §841.3 | ✅ PASS | — |
| 5 | Pipe support engagement adequate | ASME B31.4 §421 | ✅ PASS | — |
| 6 | Cathodic protection lead intact | NACE SP0169 §6 | ✅ PASS | — |

### Risk Rating: 7.4 / 10 — ACTION REQUIRED WITHIN 30 DAYS

### Required Actions
1. **Immediate** — Reduce operating pressure to 80% MAOP pending UT thickness scan
2. **Within 7 days** — Schedule ultrasonic wall-thickness survey on the pitted segment
3. **Within 30 days** — Re-coat delaminated area per SP0169; replace flange bolting set
4. **Before return to full MAOP** — Document repairs in API 570 integrity file

### Chain of Custody
- **Captured:** Surface Pro field tablet — Intel NPU, no cellular transmission
- **Classified:** Phi Silica Vision — on-device neural processing
- **Analyzed:** Foundry Local SLM — on-device reasoning
- **Data Residency:** 100% on-device — proprietary asset condition data never left the rig

> 🛢️ *Generated offline on a Surface Pro with Intel NPU. Proprietary asset condition, GPS coordinates, and well-pad identifiers stay inside the operator's perimeter — never uploaded to a third-party cloud.*""",

    "clinical_vision": """## 🏥 Medical Imaging Assessment

### Study Information
**Modality:** MRI Brain — Axial T1-weighted sequences
**Slices:** ~25 cross-sectional views, superior to inferior

### Key Findings

| Finding | Location | Significance |
|---------|----------|-------------|
| **Ventricular asymmetry** | Lateral ventricles | Mild — may be anatomical variant or early atrophy |
| **Signal intensity change** | Right temporal lobe | Area of increased T1 signal requires follow-up |
| **Grey-white differentiation** | Global | Normal — no diffuse edema |
| **Midline structures** | Central | Intact — no shift or mass effect |
| **Posterior fossa** | Cerebellum / brainstem | Appears within normal limits |

### Clinical Impression
- No acute hemorrhage, mass lesion, or midline shift identified
- Mild ventricular asymmetry — likely normal variant but clinical correlation recommended
- Right temporal signal change warrants contrast-enhanced follow-up MRI
- Overall: **Low-acuity study** — no emergent findings

### Recommended Follow-Up

| Priority | Action |
|----------|--------|
| **Routine** | Contrast-enhanced MRI within 4-6 weeks for temporal finding |
| **Routine** | Correlate with clinical symptoms and neurological exam |
| **If symptomatic** | Consider CT angiography to evaluate vascular causes |

### Why On-Device Matters for Healthcare

🔴 **Cloud Risk:** This scan contains protected health information (PHI). Uploading to a cloud AI would require BAA agreements, HIPAA-compliant infrastructure, and creates an audit trail of patient data leaving the facility.

✅ **On-Device Result:** AI analysis completed entirely on the Intel NPU. **Zero PHI transmitted.** The scan, the analysis, and the patient's identity never left this Surface device.

> 🏥 *HIPAA Compliant: Processed on Intel NPU with no network connection required.*""",

    "jobsite_hazard": """## 🏗️ Jobsite Inspection Report

### Classification
**Hazard Type:** Structural Crack — Reinforced Concrete Column
**Severity:** 🔴 HIGH
**Confidence:** 87%
**Inspection ID:** AUTO-2026-0521-001
**Site:** Houston-area Commercial Build · Level B-2

### Visual Assessment Summary
The Intel NPU identified multiple linear fractures in a concrete structural element, extending from a corner joint with evidence of displacement along the primary fracture line. Crack width exceeds 3 mm in several locations. Surrounding shoring is in place but appears overloaded.

### Detailed Findings

| # | Finding | Code Reference | Status | Severity |
|---|---------|----------------|--------|----------|
| 1 | Primary structural crack — corner joint | IBC §1604.5 | 🔴 FAIL | Critical |
| 2 | Crack width >3 mm — exceeds serviceability | ACI 318-19 §24.3 | 🔴 FAIL | High |
| 3 | Displacement along fracture line | IBC §1604.3 | ⚠️ CONCERN | High |
| 4 | Adjacent shoring overloaded / out of plumb | OSHA 1926 §704 | ⚠️ CONCERN | High |
| 5 | No visible rebar exposure | ACI 318-19 §20.6 | ✅ PASS | — |
| 6 | No active water infiltration | IBC §1403.2 | ✅ PASS | — |

### Risk Rating: 8.2 / 10 — IMMEDIATE ACTION REQUIRED

### Required Actions
1. **Immediate** — Mark area as restricted access; install temporary shoring per OSHA 1926 §704
2. **Within 24 hours** — Notify EOR (engineer of record) and Houston permitting office
3. **Within 48 hours** — Licensed structural engineer site visit + crack monitoring gauges
4. **Before reoccupancy** — Submit repair plan; complete remediation per engineer's specs

### Chain of Custody
- **Captured:** Surface Pro on-jobsite — Intel NPU, no cellular transmission required
- **Classified:** Phi Silica Vision — on-device neural processing
- **Analyzed:** OpenVINO Phi-4-mini — on-device reasoning
- **Data Residency:** 100% on-device — jobsite imagery + GPS stay inside the GC's perimeter until uploaded

> 🏗️ *Generated offline on a Surface Pro with Intel NPU. Works on any Houston-area jobsite — even sub-grade levels, steel-frame interiors, or remote pads with no cellular coverage.*""",

    "clinical_chat": """Based on the imaging assessment, here are the key points:

The findings suggest a **low-acuity study** with no emergent concerns. The mild ventricular asymmetry is likely a normal anatomical variant, but the right temporal signal change warrants a follow-up contrast-enhanced MRI within 4-6 weeks.

**For the patient:** "Your brain scan looks mostly normal. There's one small area we'd like to take a closer look at with a follow-up scan in about a month, just to be thorough. This is routine — not an emergency."

All of this analysis was performed on-device. No patient data was transmitted externally.

> 💬 *Processed on Intel NPU — HIPAA compliant by design.*""",
}
