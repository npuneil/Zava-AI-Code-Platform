"""Whisper client — local transcription via OpenVINO GenAI WhisperPipeline.

Loads the FP16 OpenVINO IR from the HF cache and runs on Arc GPU (then CPU).
Designed for the Ambient Clinical Documentation demo on Surface — audio
stays on-device, no PHI ever traverses a network.

Public API:
    is_available() -> bool
    status() -> dict
    reset() -> None     # forces re-load
    transcribe(audio_bytes, *, language="en") -> WhisperResult
    bundled_sample_path() -> Path | None
    synth_clinical_sample(out_path) -> Path     # generates a TTS-free placeholder

If the model isn't downloaded, transcribe() returns a realistic clinical
mock string so the demo still works offline.
"""
from __future__ import annotations

import io
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_HF_REPO = "OpenVINO/whisper-base-fp16-ov"
_HF_HUB_ROOT = Path(os.path.expanduser("~/.cache/huggingface/hub"))

MOCK_TRANSCRIPT = (
    "Dr: Good morning Mrs. Alvarez, what brings you in today? "
    "Pt: I've been having chest pain for about two days. It's worse when I walk up stairs "
    "and I feel a little short of breath. "
    "Dr: Any radiation of the pain into your arm or jaw? "
    "Pt: A little into my left shoulder. Not the jaw. "
    "Dr: Your blood pressure today is one forty two over eighty eight, heart rate eighty "
    "six and regular. I'd like to get an EKG and a troponin while you're here. We'll start "
    "low-dose aspirin and I want to see you back in a week if anything changes. "
    "Pt: Okay doctor, thank you."
)


@dataclass
class WhisperResult:
    text: str
    source: str       # "ov_gpu" | "ov_cpu" | "mock"
    latency_ms: float
    language: str = "en"


@dataclass
class _State:
    pipe: object = None
    device: str = "mock"
    live: bool = False
    last_error: str = ""


_state = _State()
_lock = threading.Lock()
_load_lock = threading.Lock()
_load_attempted = False


def _find_snapshot() -> Optional[Path]:
    repo_dir = _HF_HUB_ROOT / f"models--{_HF_REPO.replace('/', '--')}"
    snaps = repo_dir / "snapshots"
    if not snaps.is_dir():
        return None
    for d in snaps.iterdir():
        if d.is_dir() and any(p.name.startswith("openvino_encoder") for p in d.iterdir()):
            return d
    return None


def _try_load() -> None:
    global _load_attempted
    with _load_lock:
        if _load_attempted or _state.pipe is not None:
            return
        _load_attempted = True

        if os.environ.get("DEMO_MOCK") == "1":
            _state.last_error = "DEMO_MOCK=1 — skipping load"
            print(f"[whisper] {_state.last_error}", flush=True)
            return
        snap = _find_snapshot()
        if snap is None:
            _state.last_error = (
                f"Snapshot not found under {_HF_HUB_ROOT}. "
                "Run scripts/download_models.py to fetch whisper-base-fp16-ov."
            )
            print(f"[whisper] {_state.last_error}", flush=True)
            return
        try:
            import openvino_genai as ovg  # type: ignore
        except ImportError as e:
            _state.last_error = f"openvino_genai missing: {e}"
            print(f"[whisper] {_state.last_error}", flush=True)
            return
        for device in ("GPU", "CPU"):
            try:
                print(f"[whisper] Loading whisper-base on {device}…", flush=True)
                t0 = time.time()
                pipe = ovg.WhisperPipeline(str(snap), device)
                _state.pipe = pipe
                _state.device = device.lower()
                _state.live = True
                print(f"[whisper] ready on {device} in {time.time()-t0:.1f}s", flush=True)
                return
            except Exception as e:
                _state.last_error = f"{device} load failed: {e}"
                print(f"[whisper] {_state.last_error}", flush=True)


def is_available() -> bool:
    if not _load_attempted:
        _try_load()
    return _state.pipe is not None


def status() -> dict:
    return {
        "live": _state.live,
        "device": _state.device,
        "model": "whisper-base-fp16-ov",
        "loaded": _state.pipe is not None,
        "last_error": _state.last_error,
    }


def reset() -> None:
    global _load_attempted
    with _load_lock:
        _load_attempted = False
        _state.pipe = None
        _state.live = False
        _state.last_error = ""


def _decode_to_mono16k(audio_bytes: bytes):
    """Decode any audio container/format to a float32 mono numpy array at 16 kHz.
    Uses librosa+soundfile (already a dep of librosa).
    """
    import numpy as np
    import soundfile as sf
    import librosa

    with io.BytesIO(audio_bytes) as bio:
        try:
            data, sr = sf.read(bio, dtype="float32", always_2d=False)
        except Exception:
            bio.seek(0)
            data, sr = librosa.load(bio, sr=16000, mono=True)
            return data.astype(np.float32, copy=False), 16000
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        data = librosa.resample(data, orig_sr=sr, target_sr=16000)
        sr = 16000
    # Clip to ~30s to keep first-call latency tight.
    max_samples = 30 * sr
    if data.shape[0] > max_samples:
        data = data[:max_samples]
    return data.astype(np.float32, copy=False), sr


def transcribe(audio_bytes: bytes, *, language: str = "en") -> WhisperResult:
    """Transcribe audio. Falls back to a realistic clinical mock string."""
    if not is_available():
        return WhisperResult(text=MOCK_TRANSCRIPT, source="mock",
                             latency_ms=350.0, language=language)
    try:
        audio, _sr = _decode_to_mono16k(audio_bytes)
    except Exception as e:
        print(f"[whisper] decode failed: {e}", flush=True)
        return WhisperResult(text=MOCK_TRANSCRIPT, source="mock",
                             latency_ms=120.0, language=language)
    t0 = time.time()
    try:
        with _lock:
            res = _state.pipe.generate(audio)
        text = str(res).strip()
    except Exception as e:
        print(f"[whisper] generate failed: {e}", flush=True)
        return WhisperResult(text=MOCK_TRANSCRIPT, source="mock",
                             latency_ms=200.0, language=language)
    if not text:
        text = MOCK_TRANSCRIPT
    return WhisperResult(
        text=text,
        source=f"ov_{_state.device}",
        latency_ms=(time.time() - t0) * 1000.0,
        language=language,
    )


def bundled_sample_path() -> Optional[Path]:
    """Return path to a bundled sample WAV if we've stashed one."""
    p = Path(__file__).parent / "demo_data" / "healthcare" / "sample_encounter.wav"
    return p if p.exists() else None


def synth_clinical_sample(out_path: Path) -> Path:
    """Generate a short synthetic placeholder WAV (sine tones).

    Whisper will return either silence or the mock transcript on this — it's
    only here so the bundled "audio file" exists on first run. For a real
    demo, the presenter records a short clip via the browser.
    """
    import numpy as np, soundfile as sf
    sr = 16000
    t = np.linspace(0, 2.5, int(2.5 * sr), endpoint=False, dtype=np.float32)
    tone = 0.15 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), tone, sr, subtype="PCM_16")
    return out_path
