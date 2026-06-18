"""Zava AI Code Platform (placeholder/sample code).

Single-file Flask app. A hybrid, on-device developer co-pilot for Zava — a
fictional financial-services firm used as sample-code branding — showing how a
bank can accelerate software development with generative AI. Three engineering
domains (Markets / Trading, Risk & Compliance, Asset & Wealth Management) share
one hybrid code-gen pipeline plus a set of on-device developer tools (unit-test
generation, API docs, code review). Zava is fictional; any resemblance to real
companies is coincidental. All code, specs, counterparties, and figures are
synthetic. Not investment advice.
"""

from __future__ import annotations

import sys as _sys

# Windows consoles / redirected pipes often default to cp1252, which crashes on
# the unicode glyphs in our banner and logs (UnicodeEncodeError). Force UTF-8 at
# startup so the app never dies on a print, regardless of how it was launched.
try:  # pragma: no cover - defensive, platform dependent
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import base64
import io
import json
import threading
import time
import zipfile
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory

import cost_log
import foundry_client
import keepalive
import ov_engine
import pricing
import silicon_monitor
import vision_client
import whisper_client
from codegen import pipeline
from industries import handlers as industry_handlers
from industries import vision_handlers
import manufacturing
from manufacturing import sim as manuf_sim
from manufacturing import d365 as manuf_d365

APP_DIR = Path(__file__).parent
STATIC_DIR = APP_DIR / "static"
DEMO_DIR = APP_DIR / "demo_data"

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024


# ── Background warmup ───────────────────────────────────────────────────────
# Initial warmup runs once at startup. After that, a periodic heartbeat keeps
# Foundry Local model handles warm (re-resolves endpoints if Foundry's port
# moves on a cache op, and re-issues the /openai/load to keep weights resident).
# Configurable via env var WARMUP_INTERVAL_SECONDS (0 = off, default 300s).
import os as _os  # noqa: E402

_WARMUP_INTERVAL = int(_os.environ.get("WARMUP_INTERVAL_SECONDS", "300"))


def _do_warmup(verbose: bool = True) -> None:
    try:
        s = foundry_client.warmup()
        if verbose:
            try:
                c = s.get("coder", {}); m = s.get("small", {})
                print(f"  warmup: coder={c.get('alias')}[{c.get('device')}]"
                      f" small={m.get('alias')}[{m.get('device')}] ep={s.get('endpoint')}",
                      flush=True)
            except Exception:
                pass
    except Exception as e:
        print(f"  foundry warmup failed: {e}", flush=True)
    try:
        ov_engine.warmup()
    except Exception as e:
        print(f"  ov_engine warmup failed: {e}", flush=True)
    try:
        vision_client.reset_availability()
        vision_client.is_available()
    except Exception:
        pass


def _warmup_heartbeat() -> None:
    """Initial boot warmup, then hand off to the keepalive module for the
    periodic 1-token-per-role heartbeat that actually prevents Foundry Local
    from evicting models from NPU/GPU memory after its idle TTL.
    """
    _do_warmup(verbose=True)
    # Hand off to keepalive — periodic loop with real 1-token inference per
    # role (this is what stops Foundry Local from evicting weights after
    # ~10 min idle). Configure via KEEPALIVE_INTERVAL_SEC (default 240s).
    keepalive.start()


threading.Thread(target=_warmup_heartbeat, daemon=True, name="warmup-heartbeat").start()

# Connected-Factory sensor simulator (legacy Manufacturing tabs) is dormant in
# the Zava reframe — the Manufacturing domain is no longer in industries.json, so
# its tabs/routes are unreachable. Left importable but not started.
# manuf_sim.start()


# ─────────────────────────────────────────────────────────────────────────────
# System endpoints
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return jsonify({"status": "ok", "ts": time.time()})


@app.post("/warmup")
def warmup_endpoint():
    vision_client.reset_availability()
    foundry_status = foundry_client.warmup()
    # Trigger lazy loads for whisper + phi3.5 vision. Both swallow errors and
    # fall back to mock so warmup never fails the demo.
    try:
        whisper_client.is_available()
    except Exception as e:
        print(f"[warmup] whisper load failed: {e}", flush=True)
    try:
        import phi35_vision_client as _phi35
        _phi35.is_available()
        _phi35_status = _phi35.status()
    except Exception as e:
        print(f"[warmup] phi35 load failed: {e}", flush=True)
        _phi35_status = {"loaded": False}
    return jsonify({
        "foundry": foundry_status,
        "ov_engine": ov_engine.warmup(),
        "vision": {"available": vision_client.is_available() or bool(_phi35_status.get("loaded"))},
        "whisper": whisper_client.status(),
        "phi35_vision": _phi35_status,
    })


@app.get("/keepalive")
def keepalive_status():
    """Inspect the in-process Foundry Local keep-alive heartbeat.

    Returns the running state, current interval, number of beats fired,
    consecutive failure count, and the most recent beat's per-role result
    (latency, alias, device, error if any). Use this to confirm during a
    long-running presentation that the models are still being touched.
    """
    return jsonify(keepalive.status())


@app.post("/keepalive/run")
def keepalive_run():
    """Force an immediate keep-alive beat. Useful as a manual rescue if the
    presenter has been on a single tab for a while and wants to pre-warm
    every role before pivoting to the next demo.
    """
    return jsonify(keepalive.beat_now())


# ─────────────────────────────────────────────────────────────────────────────
# Manufacturing — Connected Factory endpoints
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/manufacturing/sensors")
def manufacturing_sensors():
    """Latest sensor reading + health per machine. Polled by the floor widget."""
    return jsonify(manuf_sim.snapshot())


@app.get("/manufacturing/history/<machine_id>")
def manufacturing_history(machine_id: str):
    if manuf_sim.machine_def(machine_id) is None:
        return jsonify({"error": "unknown machine"}), 404
    return jsonify({"machine_id": machine_id,
                    "readings": manuf_sim.history_for(machine_id, 30)})


@app.get("/manufacturing/customer/<machine_id>")
def manufacturing_customer(machine_id: str):
    c = manuf_d365.customer_for(machine_id)
    if not c:
        return jsonify({"error": "no customer mapped"}), 404
    return jsonify({"asset_id": machine_id, "customer": c})


@app.get("/manufacturing/orders")
def manufacturing_orders():
    asset = request.args.get("asset_id")
    return jsonify({"orders": manuf_d365.orders_for(asset)})


@app.get("/manufacturing/parts")
def manufacturing_parts():
    asset = request.args.get("asset_id")
    return jsonify({"parts": manuf_d365.parts_for(asset)})


@app.post("/manufacturing/parts_forecast")
def manufacturing_parts_forecast():
    """Proactive spare-parts demand forecast computed from current health."""
    snap = manuf_sim.snapshot()["machines"]
    summaries = [
        {"id": m["id"], "name": m["name"], "health": m["health_score"],
         "readings": m["sensors"]}
        for m in snap
    ]
    return jsonify(manuf_d365.forecast_parts(summaries))


@app.get("/status")
def status():
    try:
        phi35_status = __import__("phi35_vision_client").status()
    except Exception:
        phi35_status = {"loaded": False}
    vision_avail = vision_client.is_available() or bool(phi35_status.get("loaded"))
    return jsonify({
        "foundry": foundry_client.status(),
        "ov_engine": ov_engine.status(),
        "vision": {"available": vision_avail},
        "whisper": whisper_client.status(),
        "phi35_vision": phi35_status,
        "silicon_monitor": silicon_monitor.status(),
        "pricing": pricing.constants(),
        "summary": cost_log.summary(),
    })


@app.get("/silicon/metrics")
def silicon_metrics():
    """Return current CPU/GPU/NPU/memory snapshot.

    Proxies PCMonitor (http://127.0.0.1:<port>/api/metrics) when reachable,
    otherwise returns a synthesized stream driven by recent cost_log events.
    Response shape mirrors PCMonitor with an extra `source` field
    ("live" | "mock") so the front-end can label the pill accurately.

    Pass `?mock=1` to force the synthetic path (useful for rehearsal).
    """
    force_mock = request.args.get("mock") in ("1", "true", "yes")
    if force_mock:
        from silicon_monitor import _synthetic_metrics
        data = _synthetic_metrics()
        data["source"] = "mock"
        data["endpoint"] = None
        data["forced"] = True
        return jsonify(data)
    return jsonify(silicon_monitor.metrics())


# ─────────────────────────────────────────────────────────────────────────────
# Companion demos — launch local sibling demos that ship in the same dev box
# ─────────────────────────────────────────────────────────────────────────────
# Mapping is intentionally hard-coded: this is presenter UX, not a generic
# process launcher. The launch helper is idempotent — if the URL already
# responds we just report "running".
COMPANIONS = {
    "foundry_foresight": {
        "label": "Foundry Foresight (Predictive Maintenance)",
        "url": "http://localhost:5001",
        "cwd": r"C:\Users\neilmisak\Foundry-Foresight",
        "bat": "StartApp.bat",
    },
}


def _companion_is_up(url: str, timeout: float = 1.0) -> bool:
    try:
        import urllib.request
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status < 500
    except Exception:
        return False


@app.post("/companion/start/<key>")
def companion_start(key: str):
    cfg = COMPANIONS.get(key)
    if not cfg:
        return jsonify({"ok": False, "error": f"unknown companion: {key}"}), 404
    if _companion_is_up(cfg["url"]):
        return jsonify({"ok": True, "message": f"Companion already running at {cfg['url']}.", "url": cfg["url"]})
    import os as _o, pathlib as _pl, subprocess as _sp
    cwd = cfg.get("cwd")
    bat = cfg.get("bat")
    if not cwd or not _pl.Path(cwd, bat).exists():
        return jsonify({"ok": False, "error": f"Launcher not found: {cwd}\\{bat}. Open the companion repo and run StartApp.bat manually."}), 200
    try:
        # Detached so it survives this request and keeps running for the demo.
        DETACHED = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
        _sp.Popen(["cmd", "/c", "start", "", bat], cwd=cwd, shell=False,
                  creationflags=DETACHED, close_fds=True)
    except Exception as e:
        return jsonify({"ok": False, "error": f"Launch failed: {e}"}), 500
    # Don't block — the companion takes ~20–30 s to warm models. Tell the
    # presenter to click Open in a moment.
    return jsonify({"ok": True, "message": f"Launching {cfg['label']}… give it 20-30 s, then click ▶ Open.", "url": cfg["url"]})


@app.get("/cost/snapshot")
def cost_snapshot():
    return jsonify({"events": cost_log.snapshot(), "summary": cost_log.summary()})


@app.post("/cost/reset")
def cost_reset():
    cost_log.reset()
    return jsonify({"ok": True})


@app.get("/cost/stream")
def cost_stream():
    q = cost_log.subscribe()

    def gen():
        try:
            yield f"event: hello\ndata: {json.dumps(cost_log.summary())}\n\n"
            while True:
                try:
                    ev = q.get(timeout=15)
                    yield cost_log.sse_format(ev)
                except Exception:
                    yield ": keepalive\n\n"
        except GeneratorExit:
            return
        finally:
            cost_log.unsubscribe(q)

    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ─────────────────────────────────────────────────────────────────────────────
# Whisper transcription + translate (Ambient Clinical Documentation tab)
# ─────────────────────────────────────────────────────────────────────────────
DEMO_AMBIENT_TRANSCRIPT = (
    "Dr: Good morning Mrs. Alvarez, what brings you in today?\n"
    "Pt: I've been having chest pain for about two days. It's worse when I walk up stairs "
    "and I feel a little short of breath.\n"
    "Dr: Any radiation of the pain into your arm or jaw?\n"
    "Pt: A little into my left shoulder. Not the jaw.\n"
    "Dr: Your blood pressure today is 142 over 88, heart rate 86 and regular. "
    "I'd like to get an EKG and a troponin while you're here. We'll start low-dose "
    "aspirin and I want to see you back in a week if anything changes.\n"
    "Pt: Okay doctor, thank you."
)


@app.get("/whisper/status")
def whisper_status():
    return jsonify(whisper_client.status())


@app.post("/whisper/transcribe")
def whisper_transcribe():
    """Transcribe an uploaded audio blob; otherwise return the canned encounter."""
    t0 = time.time()
    audio_bytes = b""
    f = request.files.get("audio")
    if f is not None:
        audio_bytes = f.read()
    if audio_bytes:
        r = whisper_client.transcribe(audio_bytes, language="en")
        text, source, latency = r.text, r.source, r.latency_ms
    else:
        time.sleep(0.6)
        text, source, latency = DEMO_AMBIENT_TRANSCRIPT, "mock", 600.0
    cost_log.record(
        tab="healthcare/note_tidy", stage="capture", route="local",
        model=("whisper-base-fp16-ov" if source.startswith("ov_") else "whisper-base (mock)"),
        device=(source.split("_", 1)[1] if source.startswith("ov_") else "mock"),
        input_tokens=0, output_tokens=max(1, len(text) // 4),
        duration_ms=int((time.time() - t0) * 1000),
        meta={"source": source, "latency_ms": round(latency, 1)},
    )
    return jsonify({
        "ok": True, "text": text, "source": source,
        "latency_ms": round(latency, 1), "language": "en",
        "live": source.startswith("ov_"),
    })


@app.post("/translate")
def translate_route():
    """Translate text on-device using Phi-4-mini (NPU/GPU). EN <-> ES."""
    body = request.get_json(silent=True) or {}
    text = (body.get("text") or "").strip()
    target = (body.get("target") or "es").lower()
    if not text:
        return jsonify({"error": "no text"}), 400
    if target not in ("es", "en"):
        target = "es"
    target_name = {"es": "Spanish", "en": "English"}[target]
    system = (
        "You are a precise clinical translator. Translate the user's text into "
        f"{target_name}. Preserve speaker labels (Dr:, Pt:), medical terminology, "
        "vital signs, dosages, and units exactly. Return only the translation."
    )

    def gen():
        t0 = time.time()
        yield f"data: {json.dumps({'event': 'start', 'target': target})}\n\n"
        full: list[str] = []
        for chunk in ov_engine.query_stream(text, system, "translate", tab="healthcare/note_tidy"):
            full.append(chunk)
            yield f"data: {json.dumps({'event': 'delta', 'text': chunk})}\n\n"
        yield f"data: {json.dumps({'event': 'complete', 'latency_ms': round((time.time()-t0)*1000, 1), 'text': ''.join(full)})}\n\n"

    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ─────────────────────────────────────────────────────────────────────────────
# Industry config
# ─────────────────────────────────────────────────────────────────────────────
_INDUSTRIES_CACHE: dict | None = None


def _industries() -> dict:
    global _INDUSTRIES_CACHE
    if _INDUSTRIES_CACHE is None:
        p = APP_DIR / "industries" / "industries.json"
        _INDUSTRIES_CACHE = json.loads(p.read_text(encoding="utf-8"))
    return _INDUSTRIES_CACHE


@app.get("/industries")
def industries():
    return jsonify(_industries())


# ─────────────────────────────────────────────────────────────────────────────
# Code-Gen Factory
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/codegen/specs")
def codegen_specs():
    specs = []
    for p in sorted((APP_DIR / "codegen" / "specs").glob("*.json")):
        if p.name.endswith(".plan.json"):
            continue
        try:
            specs.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return jsonify({"specs": specs})


_LAST_ARTEFACTS: dict[str, dict[str, str]] = {}
_ART_LOCK = threading.Lock()


@app.post("/codegen/run")
def codegen_run():
    body = request.get_json(silent=True) or {}
    spec_id = body.get("spec_id", "trade_booking_api")
    mode = body.get("mode", "hybrid")
    frontier_id = body.get("frontier_id")

    def gen():
        if mode == "mock":
            it = pipeline.run_mock_pipeline(spec_id, frontier_id)
        elif mode == "cloud_only":
            it = pipeline.run_cloud_only(spec_id, frontier_id)
        else:
            it = pipeline.run_hybrid(spec_id, frontier_id)
        for upd in it:
            if upd.get("event") == "complete" and upd.get("files"):
                with _ART_LOCK:
                    _LAST_ARTEFACTS[spec_id] = upd["files"]
            yield f"data: {json.dumps(upd)}\n\n"

    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/codegen/download/<spec_id>")
def codegen_download(spec_id):
    with _ART_LOCK:
        files = _LAST_ARTEFACTS.get(spec_id)
    if not files:
        return jsonify({"error": "no artefacts yet — run the pipeline first"}), 404
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for path, content in files.items():
            z.writestr(path, content)
    buf.seek(0)
    return Response(buf.read(), mimetype="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{spec_id}.zip"'})


# ─────────────────────────────────────────────────────────────────────────────
# Vision tabs (image upload → on-device vision → on-device SLM, SSE-streamed)
# ─────────────────────────────────────────────────────────────────────────────
# Cache of the last analysis per session (used by healthcare follow-up chat).
# Single-user demo — fine to keep this in-process.
_LAST_VISION_ANALYSIS: dict[str, str] = {}
_VIS_LOCK = threading.Lock()


def _get_image_bytes(req) -> tuple[bytes | None, str | None]:
    """Extract image bytes from a Flask request (multipart upload or base64 JSON,
    or `{"sample": "<filename>"}` to load a bundled demo image).

    Returns `(bytes, error)`. On success error is None; on failure bytes is None
    and error is a short human-readable string.
    """
    try:
        if req.content_type and "multipart" in req.content_type:
            f = req.files.get("image")
            if not f:
                return None, "No image field in upload"
            ct = (f.mimetype or "").lower()
            if ct and not ct.startswith("image/"):
                return None, f"Unsupported content type: {ct}"
            data = f.read()
            if len(data) < 64:
                return None, "Image too small / corrupt"
            return data, None
        if req.is_json:
            payload = req.get_json(silent=True) or {}
            b64 = payload.get("image_base64", "")
            if b64:
                if "," in b64:
                    b64 = b64.split(",", 1)[1]
                try:
                    data = base64.b64decode(b64, validate=False)
                except Exception:
                    return None, "Invalid base64 image"
                if len(data) < 64:
                    return None, "Image too small / corrupt"
                return data, None
            sample = payload.get("sample")
            industry = payload.get("industry")
            if sample and industry:
                safe = Path(sample).name  # strip any traversal
                p = STATIC_DIR / "demo_images" / industry / safe
                if p.exists():
                    return p.read_bytes(), None
                return None, f"Sample not found: {industry}/{safe}"
    except Exception as e:
        print(f"[vision] image extraction error: {e}", flush=True)
        return None, "Image extraction failed"
    return None, "No image provided"


@app.errorhandler(413)
def _too_large(_e):
    return jsonify({"error": "Image too large (max 16 MB)."}), 413


def _vision_telemetry(source: str) -> dict:
    """Single source of truth for vision-backend labels in the event feed,
    cost dashboard, and SSE metadata. `source` is the raw VisionResult.source
    string emitted by vision_client (phi35_vision_ov_gpu / phi35_vision_ov_cpu
    / phi_silica / mock / ...). Returns {model, device, live, backend}.
    Keep this list in sync with vision_client.py and phi35_vision_client.py."""
    s = (source or "").lower()
    if s == "phi_silica":
        return {"model": "phi-silica-vision", "device": "npu",
                "live": True, "backend": "phi_silica"}
    if s.startswith("phi35_vision"):
        device = "gpu" if "gpu" in s else ("cpu" if "cpu" in s else "local")
        return {"model": "Phi-3.5-Vision-int4-ov", "device": device,
                "live": True, "backend": "openvino_genai"}
    if s in ("mock", ""):
        return {"model": "phi-silica-vision (mock)", "device": "mock",
                "live": False, "backend": "mock"}
    # Unknown but non-mock — treat as live so we don't silently relabel a new backend.
    return {"model": source, "device": "local", "live": True, "backend": "unknown"}


def _mock_vision_stream(industry: str, tab: str, cfg, tab_id: str):
    """SSE generator that returns the bundled MOCK_RESPONSES text for a vision
    tab without touching the NPU or vision microservice. Demo-resilient path."""
    module = cfg.module
    mock_text = ov_engine.MOCK_RESPONSES.get(module, ov_engine.MOCK_RESPONSES["general"])

    # Synthesize the same `vision` metadata block the live path emits.
    meta = {
        "type": "vision",
        "source": "mock",
        "latency_ms": 120,
        "description": "Mock vision description (Run Mock pressed — bypassed hardware).",
        "category": {"jobsite_hazard": "Structural Crack"}.get(module, ""),
        "severity": {"jobsite_hazard": "High"}.get(module, ""),
        "confidence": {"jobsite_hazard": 87}.get(module, 0),
    }
    yield f"data: {json.dumps(meta)}\n\n"

    cost_log.record(
        tab=tab_id, stage="vision", route="local",
        model="phi-silica-vision (mock)", device="mock",
        input_tokens=0, output_tokens=0,
        duration_ms=meta["latency_ms"],
        meta={"source": "mock", "kind": cfg.vision_kind, "forced_mock": True},
    )

    # Stream the bundled markdown in word chunks at a realistic cadence.
    words = mock_text.split(" ")
    buf_total = []
    t0 = time.time()
    for i, w in enumerate(words):
        chunk = w + (" " if i < len(words) - 1 else "")
        buf_total.append(chunk)
        yield f"data: {json.dumps({'type': 'text', 'text': chunk})}\n\n"
        time.sleep(0.012 if i > 8 else 0.04)

    cost_log.record(
        tab=tab_id, stage="vision-slm", route="local",
        model="phi-4-mini (mock)", device="mock",
        input_tokens=80, output_tokens=len(words),
        duration_ms=int((time.time() - t0) * 1000),
        meta={"module": module, "path": "mock", "forced_mock": True},
    )

    full_text = "".join(buf_total)
    if industry == "healthcare" and tab == "clinical_vision" and full_text.strip():
        with _VIS_LOCK:
            _LAST_VISION_ANALYSIS["healthcare"] = full_text

    yield "data: [DONE]\n\n"


@app.post("/industry/<industry>/vision/<tab>")
def vision_tab(industry: str, tab: str):
    cfg = vision_handlers.VISION_HANDLERS.get((industry, tab))
    if not cfg:
        return jsonify({"error": f"unknown vision tab: {industry}/{tab}"}), 404

    # Detect mock force: ?mock=1 OR multipart form field `mock=1` OR JSON body `mock: true`
    force_mock = (request.args.get("mock") == "1"
                  or (request.form and request.form.get("mock") == "1"))
    if not force_mock and request.is_json:
        force_mock = bool((request.get_json(silent=True) or {}).get("mock"))

    image_bytes, err = (None, None) if force_mock else _get_image_bytes(request)
    if not force_mock and not image_bytes:
        return jsonify({"error": err or "No image provided"}), 400

    tab_id = f"{industry}/{tab}"

    # ── Mock fast-path ─────────────────────────────────────────────
    if force_mock:
        return Response(_mock_vision_stream(industry, tab, cfg, tab_id),
                        mimetype="text/event-stream",
                        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # ── Live vision step ───────────────────────────────────────────
    if cfg.vision_kind == "classify":
        vision = vision_client.classify_image(image_bytes)
    else:
        vision = vision_client.describe_image(image_bytes, context=cfg.vision_context)

    # Record a vision sub-event so the cost dashboard counts it (0 tokens, real latency).
    tele = _vision_telemetry(vision.source)
    cost_log.record(
        tab=tab_id, stage="vision", route="local",
        model=tele["model"], device=tele["device"],
        input_tokens=0, output_tokens=0,
        duration_ms=int(vision.latency_ms),
        meta={"source": vision.source, "backend": tele["backend"],
              "live": tele["live"], "kind": cfg.vision_kind,
              "category": vision.category, "severity": vision.severity,
              "confidence": vision.confidence},
    )
    print(f"[Vision] {tab_id} source={vision.source} backend={tele['backend']} "
          f"device={tele['device']} live={tele['live']} latency={int(vision.latency_ms)}ms")

    prompt = cfg.prompt_template(vision)
    system = cfg.system
    module = cfg.module

    def gen():
        # First SSE message: vision metadata
        meta = {
            "type": "vision",
            "source": vision.source,
            "latency_ms": round(vision.latency_ms, 1),
            "description": vision.description,
            "category": vision.category,
            "severity": vision.severity,
            "confidence": vision.confidence,
        }
        yield f"data: {json.dumps(meta)}\n\n"

        # Then SLM tokens
        buf = []
        try:
            for chunk in ov_engine.query_stream(prompt, system, module, tab=tab_id):
                buf.append(chunk)
                yield f"data: {json.dumps({'type': 'text', 'text': chunk})}\n\n"
        except GeneratorExit:
            # Client disconnected mid-stream — bail quietly, do not log noise.
            return
        except Exception as e:
            print(f"[vision] SLM stream error: {e}", flush=True)
            yield f"data: {json.dumps({'type': 'error', 'message': 'Stream interrupted'})}\n\n"

        full_text = "".join(buf)
        if industry == "healthcare" and tab == "clinical_vision" and full_text.strip():
            with _VIS_LOCK:
                _LAST_VISION_ANALYSIS["healthcare"] = full_text

        yield "data: [DONE]\n\n"

    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/industry/healthcare/clinical_vision/chat")
def healthcare_clinical_vision_chat():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    context = (data.get("context") or "").strip()
    if not question:
        return jsonify({"error": "No question provided"}), 400
    if not context:
        with _VIS_LOCK:
            context = _LAST_VISION_ANALYSIS.get("healthcare", "")
    if not context:
        return jsonify({"error": "No prior analysis — run an imaging study first."}), 400

    prompt = vision_handlers.healthcare_chat_prompt(question, context)
    system = vision_handlers.HEALTHCARE_CHAT_SYSTEM

    def gen():
        try:
            for chunk in ov_engine.query_stream(prompt, system, "clinical_chat",
                                                tab="healthcare/clinical_vision_chat"):
                yield f"data: {json.dumps({'type': 'text', 'text': chunk})}\n\n"
        except GeneratorExit:
            return
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
        yield "data: [DONE]\n\n"

    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ─────────────────────────────────────────────────────────────────────────────
# Industry consumer tabs (single generic endpoint)
# ─────────────────────────────────────────────────────────────────────────────
@app.post("/industry/<industry>/<tab>")
def industry_tab(industry: str, tab: str):
    body = request.get_json(silent=True) or {}
    text = body.get("text") or ""
    force_mock = bool(body.get("mock")) or request.args.get("mock") == "1"
    sample_key = body.get("sample_key") or request.args.get("sample_key") or None
    if industry == "manufacturing":
        from manufacturing import handlers as manuf_handlers
        out = manuf_handlers.run_tab(tab, text, force_mock=force_mock)
    else:
        out = industry_handlers.run_tab(industry, tab, text, force_mock=force_mock, sample_key=sample_key)
    if "error" in out:
        status = 400 if "required" in out["error"] else 404 if "unknown" in out["error"] else 500
        return jsonify(out), status
    return jsonify(out)


# Sample-text endpoints (bundled demo inputs for quick "Use sample" buttons)
@app.get("/sample/<key>")
def sample(key: str):
    mapping = {
        # Markets / Trading Engineering
        "markets_tests_sample":      "markets/tests_sample.txt",
        "markets_tests_settlement":  "markets/tests_settlement.txt",
        "markets_docs_sample":       "markets/docs_sample.txt",
        "markets_review_sample":     "markets/review_sample.txt",
        # Risk & Compliance Engineering
        "risk_tests_sample":         "risk/tests_sample.txt",
        "risk_docs_sample":          "risk/docs_sample.txt",
        "risk_review_sample":        "risk/review_sample.txt",
        # Asset & Wealth Management Engineering
        "wealth_tests_sample":       "wealth/tests_sample.txt",
        "wealth_docs_sample":        "wealth/docs_sample.txt",
        "wealth_review_sample":      "wealth/review_sample.txt",
    }
    rel = mapping.get(key)
    if not rel:
        return jsonify({"error": "unknown sample key"}), 404
    p = DEMO_DIR / rel
    if not p.exists():
        return jsonify({"error": "sample missing"}), 404
    return Response(p.read_text(encoding="utf-8"), mimetype="text/plain")


# ─────────────────────────────────────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────────────────────────────────────
INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>[DEMO] Zava AI Code Platform</title>
<link rel="icon" type="image/svg+xml" href="/static/zava-mark.svg">
<style>
  :root {
    --ai-blue: #0A1F44;
    --ai-indigo: #14315A;
    --ai-purple: #5B7DB1;
    --zava-gold: #FFD200;
    --zava-amber: #FFCC00;
    --bg: #0B0F19;
    --panel: #131826;
    --panel-2: #1C2233;
    --muted: #8B98B5;
    --text: #ECEEF7;
    --ok: #22C55E;
    --warn: #F59E0B;
    --err: #EF4444;
    --cloud: #60A5FA;
    --local: #34D399;
    --accent: #FFD200;     /* default Zava yellow — overridden per domain */
    --accent-dim: rgba(255,210,0,0.15);
  }
  * { box-sizing: border-box; }
  .zava-code { background: #0c1322; border: 1px solid #232c44; border-radius: 8px;
    padding: 12px 14px; overflow-x: auto; white-space: pre;
    font-family: ui-monospace, "Cascadia Code", "Cascadia Mono", Consolas, monospace;
    font-size: 12.5px; line-height: 1.55; color: #dfe6f5; margin: 8px 0; }
  .zava-prose { margin: 8px 0; color: var(--text); }
  .zava-prose code { background: #0c1322; border-radius: 4px; padding: 1px 5px; font-size: 12.5px; }
  html, body { margin: 0; padding: 0; height: 100%; background: var(--bg); color: var(--text);
    font-family: -apple-system, "Segoe UI", system-ui, sans-serif; font-size: 16px; }
  a { color: var(--cloud); text-decoration: none; }
  button { font-family: inherit; }

  /* Expand mode: when the audience needs to read the demo from the back of
     the room. Activated automatically when one or both right-side panels
     are collapsed. The body class controls a typescale that ripples through
     every demo-relevant element. */
  body.expand-1 { font-size: 17.5px; }
  body.expand-1 .h1 { font-size: 30px; }
  body.expand-1 .sub { font-size: 17px; }
  body.expand-1 .resp { font-size: 16px; }
  body.expand-1 .files pre { font-size: 15px; }
  body.expand-1 .stage .name { font-size: 19px; }
  body.expand-1 textarea, body.expand-1 input[type=text],
  body.expand-1 input[type=number], body.expand-1 select { font-size: 16px; }
  body.expand-1 .vision-result { font-size: 16px; }

  body.expand-2 { font-size: 19px; }
  body.expand-2 .h1 { font-size: 34px; }
  body.expand-2 .sub { font-size: 18px; }
  body.expand-2 .resp { font-size: 18px; }
  body.expand-2 .files pre { font-size: 16px; }
  body.expand-2 .stage .name { font-size: 21px; }
  body.expand-2 textarea, body.expand-2 input[type=text],
  body.expand-2 input[type=number], body.expand-2 select { font-size: 17px; }
  body.expand-2 .vision-result { font-size: 17px; }
  body.expand-2 .btn { padding: 11px 18px; font-size: 16px; }

  .app { display: grid; grid-template-columns: 260px 1fr 360px; height: 100vh;
    transition: grid-template-columns 240ms cubic-bezier(.2,.7,.2,1); }
  body.rail-collapsed .app { grid-template-columns: 260px 1fr 44px; }
  .sidebar { background: linear-gradient(180deg, #0A2540 0%, #4338CA 100%);
    border-right: 1px solid #222; padding: 14px 12px; display: flex; flex-direction: column;
    gap: 4px; overflow-y: auto; }
  .demo-ribbon { background: var(--ai-blue); color: var(--zava-gold); text-align: center;
    font-weight: 800; letter-spacing: 4px; font-size: 11px; padding: 4px 0;
    margin: -14px -12px 12px; }
  .brand { display: flex; flex-direction: column; gap: 8px; padding: 4px 6px 14px;
    border-bottom: 1px solid rgba(255,255,255,0.10); margin-bottom: 12px; }
  .brand img { width: 100%; height: auto; max-height: 38px; object-fit: contain; }
  .brand .tag { font-size: 10px; letter-spacing: 1.5px; color: var(--zava-amber);
    text-transform: uppercase; font-weight: 700; }

  .sidebar h4 { color: var(--muted); font-size: 10px; letter-spacing: 1.5px;
    text-transform: uppercase; margin: 14px 6px 6px; font-weight: 600; }

  .ind-pick { display: flex; flex-direction: column; gap: 4px; }
  .ind-pick .ind { display: flex; align-items: center; gap: 10px; padding: 9px 10px;
    border-radius: 8px; cursor: pointer; user-select: none; color: var(--text);
    border: 1px solid transparent; background: rgba(255,255,255,0.03); }
  .ind-pick .ind:hover { background: rgba(255,255,255,0.07); }
  .ind-pick .ind.active { background: var(--accent-dim);
    border-color: var(--accent); color: #fff; box-shadow: 0 0 0 1px var(--accent) inset; }
  .ind-pick .ind .ico { font-size: 18px; }
  .ind-pick .ind .lbl { font-size: 13px; font-weight: 600; }

  .nav-item { display: flex; align-items: center; gap: 10px; padding: 9px 10px;
    border-radius: 8px; color: var(--text); cursor: pointer; user-select: none;
    border: 1px solid transparent; }
  .nav-item:hover { background: rgba(255,255,255,0.05); }
  .nav-item.active { background: var(--accent-dim); border-color: var(--accent);
    box-shadow: 0 0 0 1px var(--accent) inset; }
  .nav-item .badge { margin-left: auto; font-size: 10px; color: var(--zava-amber); font-weight: 700; }
  .nav-item .badge.preview { color: var(--ai-purple); border: 1px solid var(--ai-purple);
    padding: 2px 6px; border-radius: 4px; letter-spacing: 0.5px; font-size: 9.5px;
    background: rgba(124,58,237,0.10); }
  .nav-item .ico { width: 18px; text-align: center; }
  .nav-item .lbl { flex: 1; }

  .sidebar-foot { margin-top: auto; font-size: 10px; color: rgba(255,255,255,0.55); padding: 8px;
    line-height: 1.5; }
  .pill { display: inline-flex; align-items: center; gap: 6px; padding: 2px 8px;
    border-radius: 999px; font-size: 11px; font-weight: 600; background: rgba(0,0,0,0.3);
    border: 1px solid rgba(255,255,255,0.15); }
  .pill .dot { width: 6px; height: 6px; border-radius: 50%; background: var(--muted); }
  .pill.ok .dot { background: var(--ok); } .pill.warn .dot { background: var(--warn); }

  /* Main */
  .main { overflow: auto; padding: 22px 32px; }
  .tab { display: none; }
  .tab.active { display: block; }
  .h1 { font-size: 26px; font-weight: 700; margin: 0 0 6px; }
  .sub { color: var(--muted); margin: 0 0 18px; font-size: 15px; line-height: 1.5; }
  .card { background: var(--panel); border: 1px solid #232A3D; border-radius: 12px;
    padding: 16px; margin-bottom: 16px; }
  .card h3 { margin: 0 0 10px; font-size: 13px; letter-spacing: 0.3px; text-transform: uppercase; color: var(--muted); }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  .grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }
  .demo-badge { display: inline-block; vertical-align: middle; margin-left: 10px;
    background: var(--zava-gold); color: #0A1A2F; font-size: 11px; font-weight: 800;
    letter-spacing: 2px; padding: 3px 9px; border-radius: 4px;
    text-transform: uppercase; transform: translateY(-3px); }
  .demo-badge.preview { background: transparent; border: 2px solid var(--ai-purple);
    color: var(--ai-purple); letter-spacing: 3px; }

  /* Buttons */
  .btn { background: var(--accent); color: #06120A; border: none; padding: 9px 14px;
    border-radius: 8px; font-weight: 700; cursor: pointer; }
  .btn:disabled { opacity: 0.5; cursor: not-allowed; }
  .btn.secondary { background: var(--panel-2); color: var(--text); border: 1px solid #2A303A; }
  .live-warn { margin-top:10px; padding:10px 14px; background:#3A2A12; border:1px solid #6A4A1A;
               color:#F6C66E; font-size:13px; border-radius:8px; line-height:1.5; }
  .live-warn b { color:#F8D690; }
  .btn.cloud { background: var(--cloud); color: #001022; }
  .btn-row { display: flex; gap: 10px; flex-wrap: wrap; }

  /* Pipeline stages */
  .pipeline { display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; margin-bottom: 14px; }
  .stage { background: var(--panel-2); border: 1px solid #2A303A; border-radius: 10px; padding: 12px; min-height: 96px;
    display: flex; flex-direction: column; gap: 6px; position: relative; transition: border-color 0.3s; }
  .stage.active { border-color: var(--zava-amber); box-shadow: 0 0 0 1px var(--zava-amber) inset; }
  .stage.done   { border-color: var(--accent); }
  .stage .route { font-size: 10px; letter-spacing: 1.5px; font-weight: 800; text-transform: uppercase; }
  .stage .route.cloud { color: var(--cloud); }
  .stage .route.local { color: var(--local); }
  .stage .name { font-size: 15px; font-weight: 700; }
  .stage .meta { font-size: 11px; color: var(--muted); margin-top: auto; }
  .stage .spinner { display: none; width: 12px; height: 12px; border: 2px solid #2A303A; border-top-color: var(--zava-amber);
    border-radius: 50%; animation: spin 0.9s linear infinite; }
  .stage.active .spinner { display: inline-block; }
  @keyframes spin { to { transform: rotate(360deg); } }

  /* Files panel */
  .files { display: grid; grid-template-columns: 220px 1fr; gap: 0; border: 1px solid #2A303A; border-radius: 10px;
    overflow: hidden; min-height: 360px; }
  .files .list { background: #0B0F14; border-right: 1px solid #2A303A; overflow: auto; }
  .files .list .f { padding: 8px 12px; cursor: pointer; font-size: 12px; border-bottom: 1px solid #161B22; }
  .files .list .f:hover { background: rgba(255,255,255,0.04); }
  .files .list .f.sel { background: var(--accent-dim); color: var(--accent); }
  .files pre { margin: 0; padding: 14px; overflow: auto; font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 14px; line-height: 1.55; max-height: 520px; }

  /* Right rail */
  .rail { background: #0B0F19; border-left: 1px solid #222; padding: 18px 16px; overflow: auto;
    position: relative; transition: padding 200ms ease; }
  .rail-toggle { position: absolute; top: 10px; left: 6px; width: 28px; height: 28px;
    background: var(--panel-2); border: 1px solid #2A303A; color: var(--muted); border-radius: 6px;
    font-size: 16px; cursor: pointer; display: flex; align-items: center; justify-content: center;
    z-index: 2; transition: transform 200ms ease; }
  .rail-toggle:hover { color: var(--text); border-color: var(--accent); }
  body.rail-collapsed .rail { padding: 8px 4px; overflow: hidden; }
  body.rail-collapsed .rail > *:not(.rail-toggle) { display: none !important; }
  body.rail-collapsed .rail-toggle { left: 50%; transform: translateX(-50%); }
  .rail h2 { font-size: 12px; letter-spacing: 1.5px; color: var(--muted); text-transform: uppercase; margin: 0 0 10px; }
  .rail .savings { background: linear-gradient(135deg, rgba(34,197,94,0.08) 0%, rgba(124,58,237,0.10) 100%);
    border: 1px solid var(--accent); border-radius: 10px; padding: 14px; margin-bottom: 14px; margin-top: 32px; }
  .rail .savings .label { font-size: 12px; color: var(--accent); letter-spacing: 1px; text-transform: uppercase; }
  .rail .savings .amt { font-size: 34px; font-weight: 800; color: var(--accent); }
  .rail .row { display: flex; justify-content: space-between; padding: 7px 0; border-bottom: 1px dashed #1F2630; font-size: 13px; }
  .rail .row .k { color: var(--muted); }
  .rail .feed { max-height: 280px; overflow: auto; font-size: 12px; }
  .rail .feed .ev { padding: 6px 0; border-bottom: 1px dashed #1F2630; display: grid; grid-template-columns: 56px 1fr auto; gap: 8px; }
  .rail .feed .ev .r { font-weight: 700; font-size: 10px; }
  .rail .feed .ev .r.cloud { color: var(--cloud); }
  .rail .feed .ev .r.local { color: var(--local); }
  .rail .feed .ev .r.live  { color: var(--ok); margin-left: 6px; padding: 1px 6px; border:1px solid var(--ok); border-radius: 999px; font-size: 9px; }
  .rail .feed .ev .r.mock  { color: var(--warn); margin-left: 6px; padding: 1px 6px; border:1px solid var(--warn); border-radius: 999px; font-size: 9px; }

  /* Forms */
  textarea, input[type=text], input[type=number], select {
    width: 100%; background: #0B0F14; border: 1px solid #2A303A; color: var(--text);
    padding: 11px 13px; border-radius: 8px; font-family: inherit; font-size: 15px; resize: vertical; line-height: 1.5; }
  label { display: block; font-size: 12px; color: var(--muted); letter-spacing: 1px; text-transform: uppercase; margin: 8px 0 4px; }

  /* Generic tab response */
  .resp { background: #0B0F14; padding: 14px; border-radius: 8px; font-size: 14px;
    line-height: 1.55; min-height: 200px; white-space: pre-wrap; font-family: "Cascadia Mono", "Consolas", monospace; }
  /* Structured-form renderers — each tab gets a "dossier" look so the AI's
     output reads like a filled-in form, not a code dump. */
  .resp.formed { white-space: normal; font-family: -apple-system, "Segoe UI", Roboto, Inter, sans-serif; }
  .fcard { background: #11161D; border:1px solid #1F2630; border-radius:10px; padding:12px 14px; margin: 0 0 10px; position: relative; }
  .fcard.accent-blue   { border-left: 4px solid #4ea3ff; }
  .fcard.accent-purple { border-left: 4px solid #a78bfa; }
  .fcard.accent-green  { border-left: 4px solid #22C55E; }
  .fcard.accent-amber  { border-left: 4px solid #F59E0B; }
  .fcard.accent-red    { border-left: 4px solid #EF4444; }
  .fcard.accent-cyan   { border-left: 4px solid #22D3EE; }
  .fcard .flabel { font-size: 10.5px; letter-spacing: .08em; text-transform: uppercase;
    color: var(--muted); margin: 0 0 6px; font-weight: 700; display:flex; align-items:center; gap:6px; }
  .fcard .fbody { font-size: 14.5px; color: var(--fg); line-height: 1.55; }
  .fcard .fbody ul { margin: 6px 0 0; padding-left: 18px; }
  .fcard .fbody li { margin: 3px 0; }
  .fcard .fbody table { width:100%; border-collapse: collapse; margin-top: 6px; font-size: 13px; }
  .fcard .fbody th, .fcard .fbody td { text-align:left; padding: 6px 8px; border-bottom: 1px solid #1F2630; vertical-align: top; }
  .fcard .fbody th { color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; letter-spacing: .04em; }
  .fcard .fbody .kvgrid { display: grid; grid-template-columns: 130px 1fr; gap: 4px 12px; }
  .fcard .fbody .kvgrid .k { color: var(--muted); font-size: 12px; padding-top: 2px; }
  .fcard .fbody .kvgrid .v { font-size: 14px; }
  .pill { display:inline-block; padding: 2px 9px; border-radius: 999px; font-size: 11px; font-weight: 700;
    border:1px solid currentColor; margin-right: 4px; }
  .pill.high, .pill.critical, .pill.p1 { color: #EF4444; background: rgba(239,68,68,.08); }
  .pill.medium, .pill.watch, .pill.p2  { color: #F59E0B; background: rgba(245,158,11,.08); }
  .pill.low, .pill.healthy, .pill.p3   { color: #22C55E; background: rgba(34,197,94,.08); }
  .pill.p4, .pill.info, .pill.neutral  { color: #94A3B8; background: rgba(148,163,184,.08); }
  .pill.degrading { color: #F97316; background: rgba(249,115,22,.08); }
  .pill.rfi { color: #4ea3ff; background: rgba(78,163,255,.08); }
  .pill.punch_list { color: #a78bfa; background: rgba(167,139,250,.08); }
  .pill.change_order { color: #22D3EE; background: rgba(34,211,238,.08); }
  .fcard.signed { background: #0F1620; border:1px dashed #1F2630; }
  .fcard.signed .sig { font-family: "Cascadia Mono", monospace; color: var(--muted); font-size:11px; margin-top: 8px; }

  /* Vision tab — dropzone + sample tiles + streaming markdown panel */
  .dropzone { border: 2px dashed #2A303A; border-radius: 10px; padding: 24px 14px;
    text-align: center; background: #0B0F14; cursor: pointer; transition: border-color .2s, background .2s; }
  .dropzone.over { border-color: var(--accent); background: var(--accent-dim); }
  .dropzone .label { color: var(--muted); font-size: 13px; }
  .dropzone .hint { color: var(--muted); font-size: 11px; margin-top: 6px; }
  .preview-wrap { margin-top: 10px; }
  .preview-wrap img { max-width: 100%; max-height: 260px; border-radius: 8px; border: 1px solid #2A303A; display: block; margin: 0 auto; }
  .sample-tiles { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; }
  .sample-tile { border: 1px solid #2A303A; border-radius: 8px; padding: 6px; background: #0B0F14;
    cursor: pointer; display: flex; flex-direction: column; gap: 4px; width: 130px; transition: border-color .2s; }
  .sample-tile:hover { border-color: var(--accent); }
  .sample-tile img { width: 100%; height: 70px; object-fit: cover; border-radius: 4px; }
  .sample-tile .nm { font-size: 10px; color: var(--muted); line-height: 1.3; }
  .sample-chips { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 10px; }
  .sample-chip { font-size: 11px; padding: 5px 11px; border-radius: 999px;
    background: #0B0F14; border: 1px solid #2A303A; color: var(--muted);
    cursor: pointer; transition: border-color .15s, color .15s, background .15s;
    letter-spacing: 0.02em; user-select: none; }
  .sample-chip:hover { color: var(--text); border-color: var(--accent); }
  .sample-chip.active { color: var(--text); border-color: var(--accent);
    background: var(--accent-dim, rgba(124,58,237,0.18)); font-weight: 600; }
  .sample-chip-label { font-size: 10px; letter-spacing: 1px; color: var(--muted);
    text-transform: uppercase; margin-right: 4px; align-self: center; }
  .vision-pill { display: inline-flex; align-items: center; gap: 8px; padding: 4px 10px;
    border-radius: 999px; font-size: 11px; font-weight: 600; background: rgba(124,58,237,0.15);
    border: 1px solid var(--ai-purple); color: var(--text); margin-bottom: 10px; flex-wrap: wrap; }
  .vision-pill .k { color: var(--muted); margin-right: 4px; }
  .vision-pill .src.live { color: var(--ok); }
  .vision-pill .src.mock { color: var(--warn); }
  .md { background: #0B0F14; padding: 14px 16px; border-radius: 8px; font-size: 13px;
    line-height: 1.55; min-height: 200px; overflow: auto; max-height: 560px; }
  .md h1, .md h2, .md h3 { color: var(--text); margin: 14px 0 6px; }
  .md h1 { font-size: 17px; } .md h2 { font-size: 15px; } .md h3 { font-size: 13px; letter-spacing: .3px; text-transform: uppercase; color: var(--muted); }
  .md p { margin: 6px 0; }
  .md ul, .md ol { padding-left: 22px; margin: 6px 0; }
  .md table { border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 12px; }
  .md th, .md td { border: 1px solid #2A303A; padding: 6px 8px; text-align: left; }
  .md th { background: #131826; color: var(--muted); font-weight: 600; }
  .md code { background: #1C2233; padding: 1px 5px; border-radius: 4px; font-family: "Cascadia Mono", monospace; font-size: 12px; }
  .md blockquote { border-left: 3px solid var(--accent); margin: 8px 0; padding: 4px 12px;
    color: var(--muted); background: rgba(255,255,255,0.02); }
  .chat-card .chat-log { max-height: 260px; overflow: auto; background: #0B0F14; border-radius: 8px;
    padding: 8px 10px; font-size: 12px; line-height: 1.5; }
  .chat-card .chat-log .q { color: var(--accent); font-weight: 600; margin-top: 8px; }
  .chat-card .chat-log .a { color: var(--text); margin-top: 4px; white-space: pre-wrap; }
  .hidden { display: none !important; }

  /* Cost dashboard kpis */
  .kpi { background: var(--panel); border: 1px solid #232A3D; border-radius: 12px; padding: 18px; text-align: center; }
  .kpi .label { color: var(--muted); font-size: 11px; letter-spacing: 1.5px; text-transform: uppercase; }
  .kpi .val { font-size: 32px; font-weight: 800; margin-top: 6px; }
  .kpi.cloud .val { color: var(--cloud); }
  .kpi.local .val { color: var(--local); }
  .kpi.save .val { color: var(--accent); }
</style>
</head>
<body>
<div class="app">

  <!-- ── Sidebar ─────────────────────────────────────────────────────── -->
  <aside class="sidebar">
    <div class="demo-ribbon">DEMO · ZAVA AI CODE PLATFORM</div>
    <div class="brand">
      <img src="/static/zava-mark.svg" alt="Zava (placeholder mark)">
      <span class="tag" id="brand-tag">Zava AI Code Platform · Hybrid Code-Gen</span>
    </div>

    <h4>Engineering domain</h4>
    <div class="ind-pick" id="ind-pick"></div>

    <h4 id="ind-tabs-heading">On-device dev tools</h4>
    <div id="ind-tabs"></div>

    <h4>Hero demo</h4>
    <div class="nav-item" data-tab="codegen">
      <span class="ico">⚙️</span> <span class="lbl">Hybrid Code-Gen Factory</span><span class="badge preview">(PREVIEW)</span>
    </div>

    <h4>Cumulative</h4>
    <div class="nav-item" data-tab="dashboard">
      <span class="ico">📈</span> <span class="lbl">Cost Dashboard</span>
    </div>

    <div class="sidebar-foot">
      <div id="silicon-pill" class="pill"><span class="dot"></span><span>detecting silicon…</span></div>
      <div style="margin-top: 6px;">Zava is a fictional company used as sample-code branding — any resemblance to real companies is coincidental. Synthetic data; not investment advice.</div>
    </div>
  </aside>

  <!-- ── Main ────────────────────────────────────────────────────────── -->
  <main class="main">

    <!-- TAB: HYBRID CODE-GEN FACTORY -->
    <section class="tab" data-tab="codegen">
      <h1 class="h1">Hybrid Code-Gen Factory <span class="demo-badge">DEMO</span></h1>
      <p class="sub">
        The Zava AI Platform pattern: the Azure frontier is the <strong>control plane</strong>
        (mocked) that drafts the build plan; local SLMs on <strong>GPU and NPU</strong> do the
        heavy lifting (GPU writes scaffold + code, NPU writes tests + docs). Pick a
        financial-services service spec and generate it on-device — code never leaves the box.
        Augmentation, not automation: a human still reviews.
      </p>

      <div class="card">
        <h3>Spec</h3>
        <div style="display:flex; gap:10px; align-items:center; flex-wrap:wrap;">
          <label style="margin:0; color:var(--muted);">Sample spec</label>
          <select id="spec-select" style="max-width:340px;"></select>
          <label style="margin:0 0 0 10px; color:var(--muted);">Frontier model</label>
          <select id="frontier-select" style="max-width:200px;"></select>
        </div>
        <div id="spec-summary" style="padding:10px 0; color:var(--muted); font-size:13px;">Loading…</div>
        <div id="spec-projection" style="padding:0 0 10px; font-size:12px; color:var(--accent);"></div>
        <div class="btn-row">
          <button id="btn-run-hybrid" class="btn">▶ Run Live (Hybrid · NPU)</button>
          <button id="btn-run-mock" class="btn secondary" title="Bypass hardware — deterministic ~3s run">🎭 Run Mock</button>
          <button id="btn-run-cloud" class="btn cloud">☁ Replay as cloud-only</button>
          <button id="btn-reset" class="btn secondary">Reset cost ticker</button>
          <a id="dl-link" class="btn secondary" href="#" style="display:none;">⬇ Download project zip</a>
        </div>
        <div id="cg-live-warn" class="live-warn" style="display:none;"></div>
      </div>

      <div class="card">
        <h3>Pipeline</h3>
        <div class="pipeline" id="pipeline">
          <div class="stage" data-stage="plan">
            <span class="route cloud">☁ Azure (mocked)</span>
            <span class="name">Spec → Plan</span>
            <span class="meta"><span class="spinner"></span> <span class="status">idle</span></span>
          </div>
          <div class="stage" data-stage="scaffold">
            <span class="route local">🖥 Local GPU</span>
            <span class="name">Plan → Scaffold</span>
            <span class="meta"><span class="spinner"></span> <span class="status">idle</span></span>
          </div>
          <div class="stage" data-stage="code">
            <span class="route local">🖥 Local GPU</span>
            <span class="name">Scaffold → Code</span>
            <span class="meta"><span class="spinner"></span> <span class="status">idle</span></span>
          </div>
          <div class="stage" data-stage="tests">
            <span class="route local">🖥 Local NPU</span>
            <span class="name">Code → Tests</span>
            <span class="meta"><span class="spinner"></span> <span class="status">idle</span></span>
          </div>
          <div class="stage" data-stage="docs">
            <span class="route local">🖥 Local NPU</span>
            <span class="name">Tests → Docs</span>
            <span class="meta"><span class="spinner"></span> <span class="status">idle</span></span>
          </div>
        </div>
      </div>

      <div class="card">
        <h3>Generated Project</h3>
        <div class="files">
          <div class="list" id="file-list"><div class="f" style="color:var(--muted)">Run the pipeline to see files…</div></div>
          <pre id="file-view">// select a file</pre>
        </div>
      </div>
    </section>

    <!-- TAB: COST DASHBOARD -->
    <section class="tab" data-tab="dashboard">
      <h1 class="h1">Cost Dashboard <span class="demo-badge">DEMO</span></h1>
      <p class="sub">Cumulative across this session — on-device hybrid actual vs the projected cloud-only frontier spend. Illustrative figures only.</p>
      <div class="grid-3">
        <div class="kpi cloud"><div class="label">Cloud-only projection</div><div class="val" id="kpi-cloud">$0.00</div></div>
        <div class="kpi local"><div class="label">Hybrid actual</div><div class="val" id="kpi-local">$0.00</div></div>
        <div class="kpi save"><div class="label">Savings</div><div class="val" id="kpi-save">0%</div></div>
      </div>
      <div class="card" style="margin-top:16px;">
        <h3>By tab</h3>
        <div id="kpi-by-tab">No activity yet.</div>
      </div>
      <div class="card">
        <h3>Recent events</h3>
        <div id="kpi-events" class="feed" style="max-height:none;">No events yet.</div>
      </div>
    </section>

    <!-- TAB: GENERIC INDUSTRY (host for all industry tabs — text + vision) -->
    <section class="tab" data-tab="industry-tab">
      <h1 class="h1" id="it-title">Dev tool <span class="demo-badge">DEMO</span></h1>
      <p class="sub" id="it-blurb"></p>

      <!-- TEXT input flow (default) -->
      <div id="it-text-flow" class="grid-2">
        <div class="card">
          <h3 id="it-input-label">Input</h3>
          <textarea id="it-input" rows="14" placeholder=""></textarea>
          <div id="it-sample-chips" class="sample-chips" style="display:none;"></div>
          <div id="it-attached-photos" style="display:none; margin-top:14px;">
            <div style="font-size:11px; letter-spacing:1px; color:var(--muted); text-transform:uppercase; margin-bottom:6px;">
              📎 <span id="it-attached-label">Attached photos</span>
              <span style="color:var(--ai-purple); margin-left:6px;">multimodal input · vision SLM pre-extract</span>
            </div>
            <div id="it-attached-strip" style="display:flex; gap:8px; flex-wrap:wrap;"></div>
          </div>
          <div id="it-external-launch" style="display:none; margin-top:14px;"></div>
          <div id="it-capture" style="display:none; margin-top:14px;">
            <div style="font-size:11px; letter-spacing:1px; color:var(--muted); text-transform:uppercase; margin-bottom:6px;">
              🎙 <span>Encounter capture · audio stays on-device</span>
              <span style="color:var(--ai-purple); margin-left:6px;">whisper-base · OpenVINO · NPU/GPU</span>
            </div>
            <div class="btn-row" style="gap:8px; flex-wrap:wrap;">
              <button id="it-capture-btn" class="btn" style="background:var(--ai-purple); color:#fff;">🎙 Capture Transcription</button>
              <button id="it-translate-btn" class="btn secondary">🌐 Translate → Español</button>
              <span id="it-capture-status" style="font-size:12px; color:var(--muted); margin-left:6px; align-self:center;"></span>
            </div>
            <div id="it-translate-pane" style="display:none; margin-top:10px; background:#0B0F14; border:1px solid var(--ai-purple); border-radius:8px; padding:10px 12px;">
              <div style="font-size:11px; letter-spacing:1px; color:var(--ai-purple); text-transform:uppercase; margin-bottom:4px;">
                Translation (Phi-4-mini · on-device)
              </div>
              <div id="it-translate-text" style="font-size:14px; line-height:1.5; color:var(--text); white-space:pre-wrap;"></div>
            </div>
          </div>
          <div class="btn-row" style="margin-top:10px;">
            <button id="it-run" class="btn">▶ Run Live (NPU)</button>
            <button id="it-run-mock" class="btn secondary" title="Bypass hardware — guaranteed instant response">🎭 Run Mock</button>
            <button id="it-sample" class="btn secondary">📋 Use sample</button>
          </div>
          <div id="it-live-warn" class="live-warn" style="display:none;"></div>
        </div>
        <div class="card">
          <h3>Response</h3>
          <div id="it-resp" class="resp">Run to see output.</div>
        </div>
      </div>

      <!-- VISION input flow (output_kind === "vision") -->
      <div id="it-vision-flow" class="grid-2 hidden">
        <div class="card">
          <h3 id="it-vision-label">Image</h3>
          <div id="it-dropzone" class="dropzone">
            <div class="label">Drop an image here, or <u>click to browse</u></div>
            <div class="hint">PNG / JPG · processed on-device · stays on this device</div>
            <input type="file" id="it-file" accept="image/*" style="display:none;">
          </div>
          <div class="preview-wrap"><img id="it-preview" alt="" style="display:none;"></div>
          <div class="sample-tiles" id="it-samples"></div>
          <div class="btn-row" style="margin-top:14px;">
            <button id="it-vision-run" class="btn">▶ Analyze Live (NPU)</button>
            <button id="it-vision-run-mock" class="btn secondary" title="Bypass hardware — guaranteed instant response">🎭 Run Mock</button>
            <button id="it-vision-clear" class="btn secondary">Clear</button>
          </div>
          <div id="it-vision-warn" class="live-warn" style="display:none;"></div>
        </div>
        <div class="card">
          <h3>Analysis</h3>
          <div id="it-vision-pill" class="vision-pill" style="display:none;"></div>
          <div id="it-vision-md" class="md">Drop or pick an image to analyze.</div>
        </div>
      </div>

      <!-- HEALTHCARE follow-up chat (visible only when chat_enabled and after an analysis) -->
      <div id="it-chat" class="card chat-card hidden">
        <h3>Follow-up · Clinician chat</h3>
        <div class="chat-log" id="it-chat-log"><div style="color:var(--muted)">Ask a follow-up about the assessment — patient-friendly language, treatment implications, next imaging, etc.</div></div>
        <div style="display:flex; gap:8px; margin-top:10px;">
          <input type="text" id="it-chat-input" placeholder="Ask a follow-up…">
          <button id="it-chat-send" class="btn">Send</button>
        </div>
      </div>
    </section>

  </main>

  <!-- ── Right rail: cost ticker ─────────────────────────────────────── -->
  <aside class="rail">
    <button class="rail-toggle" id="btn-rail-toggle" title="Minimize / restore (M)">−</button>
    <div class="savings">
      <div class="label">Session savings</div>
      <div class="amt" id="rail-save">$0.00</div>
      <div style="font-size:11px; color:var(--muted); margin-top:4px;" id="rail-save-pct">0% vs cloud-only</div>
    </div>

    <h2>Live cost</h2>
    <div class="row"><span class="k">Hybrid actual</span><span id="rail-actual" style="font-size:14px;font-weight:700;color:var(--local)">$0.00</span></div>
    <div class="row"><span class="k">Cloud-only equiv.</span><span id="rail-cloud" style="font-size:14px;font-weight:700;color:var(--cloud)">$0.00</span></div>
    <div class="row"><span class="k">Events</span><span id="rail-events">0</span></div>

    <h2 style="margin-top:18px;">Hypothesis</h2>
    <div class="row"><span class="k">Cloud-only / project</span><span>$<span id="hyp-cloud">1.00</span></span></div>
    <div class="row"><span class="k">Hybrid / project</span><span>$<span id="hyp-hybrid">0.20</span></span></div>

    <h2 style="margin-top:18px;">Event feed</h2>
    <div class="feed" id="rail-feed"><div style="color:var(--muted)">Waiting for activity…</div></div>
  </aside>

</div>

<script>
// ────────────────────────────────────────────────────────────────────────
// State
// ────────────────────────────────────────────────────────────────────────
var INDUSTRIES = [];           // loaded from /industries
var CURRENT_INDUSTRY = null;   // id
var CURRENT_TAB = 'codegen';
var SPECS = [];                // loaded from /codegen/specs
var generatedFiles = {};

function ind() { return INDUSTRIES.find(i => i.id === CURRENT_INDUSTRY); }

// ────────────────────────────────────────────────────────────────────────
// Bootstrap
// ────────────────────────────────────────────────────────────────────────
var FRONTIERS = {};
var DEFAULT_FRONTIER = 'gpt-4.1';

async function refreshStatus() {
  try {
    const r = await fetch('/status'); const j = await r.json();
    const pill = document.getElementById('silicon-pill');
    pill.className = 'pill ok';
    pill.innerHTML = `<span class="dot"></span><span>${j.foundry.chip_label}</span>`;
    document.getElementById('hyp-cloud').textContent = j.pricing.hypothesis_cloud_only_usd.toFixed(2);
    document.getElementById('hyp-hybrid').textContent = j.pricing.hypothesis_hybrid_usd.toFixed(2);
    FRONTIERS = j.pricing.frontiers || {};
    DEFAULT_FRONTIER = j.pricing.default_frontier || 'gpt-4.1';
    renderFrontierSelect();
  } catch (e) {}
}

function renderFrontierSelect() {
  const sel = document.getElementById('frontier-select');
  if (!sel) return;
  const ids = Object.keys(FRONTIERS);
  if (!ids.length) return;
  sel.innerHTML = ids.map(id => `<option value="${id}">${FRONTIERS[id].label}</option>`).join('');
  sel.value = DEFAULT_FRONTIER;
  sel.onchange = refreshSpecProjection;
}

async function loadIndustries() {
  const r = await fetch('/industries'); const j = await r.json();
  INDUSTRIES = j.industries || [];
  CURRENT_INDUSTRY = localStorage.getItem('ai-tour-industry') || (INDUSTRIES[0] && INDUSTRIES[0].id);
  renderIndustryPicker();
  applyIndustry();
}

async function loadSpecs() {
  const r = await fetch('/codegen/specs'); const j = await r.json();
  SPECS = j.specs || [];
  renderSpecSelect();
}

function renderIndustryPicker() {
  const root = document.getElementById('ind-pick');
  root.innerHTML = INDUSTRIES.map(i =>
    `<div class="ind ${i.id===CURRENT_INDUSTRY?'active':''}" data-id="${i.id}">
       <span class="ico">${i.icon}</span><span class="lbl">${i.label}</span>
     </div>`).join('');
  root.querySelectorAll('.ind').forEach(el => el.onclick = () => {
    CURRENT_INDUSTRY = el.dataset.id;
    localStorage.setItem('ai-tour-industry', CURRENT_INDUSTRY);
    renderIndustryPicker();
    applyIndustry();
  });
}

function applyIndustry() {
  const i = ind(); if (!i) return;
  document.documentElement.style.setProperty('--accent', i.accent);
  document.documentElement.style.setProperty('--accent-dim', i.accent_dim);
  document.getElementById('brand-tag').textContent = i.tagline;
  document.getElementById('ind-tabs-heading').textContent = 'Dev tools · ' + i.label;
  // Render the industry tabs in the sidebar
  const root = document.getElementById('ind-tabs');
  root.innerHTML = i.tabs.map(t =>
    `<div class="nav-item" data-tab="industry-tab" data-ind-tab="${t.id}">
       <span class="ico">${t.icon}</span><span class="lbl">${t.label}</span>
     </div>`).join('');
  root.querySelectorAll('.nav-item').forEach(el => el.onclick = () => selectTab(el));
  // Codegen is now a generic closer — no per-industry spec selection.
  // Re-bind top-level nav (codegen/dashboard) too
  document.querySelectorAll('.sidebar > .nav-item').forEach(el => el.onclick = () => selectTab(el));
  // If nothing is currently active, default to the first industry tab.
  if (!document.querySelector('.sidebar .nav-item.active, .sidebar .ind.active') ||
      !document.querySelector('.tab.active')) {
    const first = root.querySelector('.nav-item');
    if (first) selectTab(first);
  }
}

function selectTab(el) {
  const t = el.dataset.tab;
  document.querySelectorAll('.sidebar .nav-item, .sidebar .ind').forEach(n => n.classList.remove('active'));
  el.classList.add('active');
  document.querySelectorAll('.tab').forEach(s => s.classList.toggle('active', s.dataset.tab === t));
  CURRENT_TAB = t;
  if (t === 'industry-tab') openIndustryTab(el.dataset.indTab);
}

// ────────────────────────────────────────────────────────────────────────
// Cost ticker
// ────────────────────────────────────────────────────────────────────────
function fmtUsd(n) { return '$' + (n || 0).toFixed(n < 1 ? 4 : 2); }
function applySummary(s) {
  document.getElementById('rail-actual').textContent = fmtUsd(s.actual_usd);
  document.getElementById('rail-cloud').textContent  = fmtUsd(s.cloud_only_usd);
  document.getElementById('rail-save').textContent   = fmtUsd(s.savings_usd);
  document.getElementById('rail-save-pct').textContent = (s.savings_pct || 0).toFixed(1) + '% vs cloud-only';
  document.getElementById('rail-events').textContent = s.events || 0;
  document.getElementById('kpi-cloud').textContent = fmtUsd(s.cloud_only_usd);
  document.getElementById('kpi-local').textContent = fmtUsd(s.actual_usd);
  document.getElementById('kpi-save').textContent  = (s.savings_pct || 0).toFixed(0) + '%';
  const byTab = s.by_tab || {};
  const keys = Object.keys(byTab);
  if (!keys.length) {
    document.getElementById('kpi-by-tab').textContent = 'No activity yet.';
  } else {
    document.getElementById('kpi-by-tab').innerHTML = keys.map(k =>
      `<div class="row"><span class="k">${k}</span>
        <span>${byTab[k].count} calls · ${fmtUsd(byTab[k].usd)} actual · ${fmtUsd(byTab[k].cloud_equiv_usd)} cloud-equiv</span></div>`
    ).join('');
  }
}
function appendEvent(ev) {
  const feed = document.getElementById('rail-feed');
  if (feed.firstChild && feed.firstChild.style && feed.firstChild.style.color === 'var(--muted)') feed.innerHTML = '';
  const row = document.createElement('div'); row.className = 'ev';
  const m = ev.meta || {};
  // Strong live/mock telemetry: derive from meta.live when present (vision),
  // else infer from model/device strings (covers SLM and legacy events).
  let isLive;
  if (typeof m.live === 'boolean') isLive = m.live;
  else isLive = !(/mock/i.test(ev.model) || ev.device === 'mock');
  const badge = isLive
    ? '<span class="r live" title="Ran on local accelerator">● LIVE</span>'
    : '<span class="r mock" title="Mock fallback — no inference ran">● MOCK</span>';
  row.innerHTML = `<span class="r ${ev.route}">${ev.route === 'cloud' ? '☁' : '🖥'} ${ev.route.toUpperCase()}</span>
    <span><b>${ev.tab}</b> · ${ev.stage} ${badge}<br><span style="color:var(--muted)">${ev.model} · ${ev.device}</span></span>
    <span style="text-align:right">${fmtUsd(ev.usd)}<br><span style="color:var(--muted)">${ev.input_tokens + ev.output_tokens} tok</span></span>`;
  feed.insertBefore(row, feed.firstChild);
  const dash = document.getElementById('kpi-events');
  if (dash.textContent === 'No events yet.') dash.innerHTML = '';
  dash.insertBefore(row.cloneNode(true), dash.firstChild);
}
async function loadCostSnapshot() {
  try {
    const r = await fetch('/cost/snapshot'); const j = await r.json();
    applySummary(j.summary || {});
  } catch (e) {}
}

// ────────────────────────────────────────────────────────────────────────
// Code-Gen factory
// ────────────────────────────────────────────────────────────────────────
function renderSpecSelect() {
  const sel = document.getElementById('spec-select');
  sel.innerHTML = SPECS.map(s => `<option value="${s.id}">${s.name}</option>`).join('');
  sel.onchange = refreshSpecSummary;
  refreshSpecSummary();
}
function refreshSpecSummary() {
  const id = document.getElementById('spec-select').value;
  const s = SPECS.find(x => x.id === id);
  document.getElementById('spec-summary').innerHTML = s ?
    `<b>${s.name}</b> — ${s.summary}` : 'No spec selected.';
  refreshSpecProjection();
}

function refreshSpecProjection() {
  const sid = document.getElementById('spec-select').value;
  const fid = document.getElementById('frontier-select').value;
  const s = SPECS.find(x => x.id === sid);
  const f = FRONTIERS[fid];
  if (!s || !f || !s.complexity) {
    document.getElementById('spec-projection').textContent = '';
    return;
  }
  function cost(tokens) {
    return tokens.in/1000 * f.in_per_1k + tokens.out/1000 * f.out_per_1k;
  }
  const planUsd = cost(s.complexity.plan_tokens || {in:0,out:0});
  const cloudOnlyUsd = cost(s.complexity.cloud_only_tokens || {in:0,out:0});
  const stagesUsd = Object.values(s.complexity.stage_equiv_tokens || {})
    .reduce((sum, t) => sum + cost(t), 0);
  const hybridProjUsd = planUsd;                         // planner is the only cloud call in hybrid
  const cloudEquivProjUsd = planUsd + stagesUsd;         // what the same work would cost cloud
  const savingsPct = cloudEquivProjUsd > 0 ? (1 - hybridProjUsd / cloudEquivProjUsd) * 100 : 0;
  document.getElementById('spec-projection').innerHTML =
    `Projection · cloud-only ≈ <b>$${cloudOnlyUsd.toFixed(2)}</b> · hybrid ≈ <b>$${hybridProjUsd.toFixed(2)}</b> · savings ≈ <b>${savingsPct.toFixed(0)}%</b> (tier: ${s.complexity.tier})`;
}
function setStage(name, status, costText='') {
  document.querySelectorAll('.stage').forEach(s => {
    if (s.dataset.stage !== name) return;
    s.classList.remove('active','done');
    if (status === 'active') s.classList.add('active');
    if (status === 'done') s.classList.add('done');
    s.querySelector('.status').textContent = status + (costText ? ' · ' + costText : '');
  });
}
function resetStages() {
  document.querySelectorAll('.stage').forEach(s => {
    s.classList.remove('active','done');
    s.querySelector('.status').textContent = 'idle';
  });
  document.getElementById('file-list').innerHTML = '<div class="f" style="color:var(--muted)">Generating…</div>';
  document.getElementById('file-view').textContent = '// running…';
  document.getElementById('dl-link').style.display = 'none';
}
function renderFiles(files) {
  generatedFiles = files;
  const names = Object.keys(files);
  const list = document.getElementById('file-list');
  list.innerHTML = '';
  names.forEach((n, i) => {
    const d = document.createElement('div'); d.className = 'f' + (i === 0 ? ' sel' : ''); d.textContent = n;
    d.onclick = () => {
      document.querySelectorAll('#file-list .f').forEach(x => x.classList.remove('sel'));
      d.classList.add('sel');
      document.getElementById('file-view').textContent = files[n];
    };
    list.appendChild(d);
  });
  if (names.length) document.getElementById('file-view').textContent = files[names[0]];
}
async function runPipeline(mode) {
  resetStages();
  ['btn-run-hybrid','btn-run-cloud','btn-run-mock'].forEach(id => document.getElementById(id).disabled = true);
  const warn = document.getElementById('cg-live-warn');
  warn.style.display = 'none';
  let warnTimer = null;
  if (mode === 'hybrid') {
    warnTimer = setTimeout(() => {
      warn.innerHTML = '<b>Still working…</b> hybrid pipeline taking >30 s. Click <b>🎭 Run Mock</b> for a guaranteed ~3 s demo.';
      warn.style.display = 'block';
    }, 30000);
  }
  const specId = document.getElementById('spec-select').value;
  const frontierId = document.getElementById('frontier-select').value;
  try {
    const r = await fetch('/codegen/run', {method:'POST', headers:{'content-type':'application/json'},
      body: JSON.stringify({spec_id: specId, mode, frontier_id: frontierId})});
    const reader = r.body.getReader(); const dec = new TextDecoder(); let buf = '';
    while (true) {
      const {value, done} = await reader.read(); if (done) break;
      buf += dec.decode(value, {stream:true});
      let idx;
      while ((idx = buf.indexOf('\n\n')) !== -1) {
        const chunk = buf.slice(0, idx); buf = buf.slice(idx + 2);
        const m = chunk.match(/^data: (.+)$/m); if (!m) continue;
        let upd; try { upd = JSON.parse(m[1]); } catch(_){ continue; }
        if (upd.event === 'stage-start') {
          setStage(upd.stage, 'active', upd.label || 'running…');
        } else if (upd.event === 'stage') {
          const cost = upd.cost ? '$'+(upd.cost.usd).toFixed(4) : '';
          const fb = (upd.cost && upd.cost.meta && upd.cost.meta.timed_out) ? ' · canned fallback' : '';
          setStage(upd.stage, 'done', cost + fb);
        } else if (upd.event === 'complete') {
          if (upd.files) renderFiles(upd.files);
          const dl = document.getElementById('dl-link');
          dl.style.display = 'inline-block';
          dl.href = '/codegen/download/' + specId;
        }
      }
    }
  } finally {
    if (warnTimer) clearTimeout(warnTimer);
    document.getElementById('cg-live-warn').style.display = 'none';
    ['btn-run-hybrid','btn-run-cloud','btn-run-mock'].forEach(id => document.getElementById(id).disabled = false);
  }
}
document.getElementById('btn-run-hybrid').onclick = () => runPipeline('hybrid');
document.getElementById('btn-run-mock').onclick   = () => runPipeline('mock');
document.getElementById('btn-run-cloud').onclick  = () => runPipeline('cloud_only');
document.getElementById('btn-reset').onclick = async () => {
  await fetch('/cost/reset', {method:'POST'});
  document.getElementById('rail-feed').innerHTML = '<div style="color:var(--muted)">Waiting for activity…</div>';
  document.getElementById('kpi-events').textContent = 'No events yet.';
  loadCostSnapshot();
  resetStages();
  document.getElementById('file-list').innerHTML = '<div class="f" style="color:var(--muted)">Run the pipeline to see files…</div>';
  document.getElementById('file-view').textContent = '// select a file';
};

// ────────────────────────────────────────────────────────────────────────
// Generic industry tab
// ────────────────────────────────────────────────────────────────────────
var CURRENT_IND_TAB = null;
var LAST_VISION_ANALYSIS = "";   // for healthcare chat context
var CURRENT_IMAGE_BLOB = null;   // File or Blob ready to upload
var CURRENT_IMAGE_SAMPLE = null; // {file: "...", industry: "..."} when picked from samples
var CURRENT_SAMPLE_KEY = null;   // active sample_key for variant mocks (text tabs)

function openIndustryTab(tabId) {
  const i = ind(); const t = i && i.tabs.find(x => x.id === tabId);
  if (!t) return;
  CURRENT_IND_TAB = t;
  document.getElementById('it-title').firstChild.nodeValue = i.icon + ' ' + t.label + ' ';
  document.getElementById('it-blurb').textContent = t.blurb;

  const isVision = (t.output_kind === 'vision');
  document.getElementById('it-text-flow').classList.toggle('hidden', isVision);
  document.getElementById('it-vision-flow').classList.toggle('hidden', !isVision);
  document.getElementById('it-chat').classList.add('hidden');

  if (!isVision) {
    document.getElementById('it-input-label').textContent = t.input_label || 'Input';
    const ta = document.getElementById('it-input');
    ta.value = '';
    ta.placeholder = t.input_placeholder || '';
    document.getElementById('it-resp').classList.remove('formed');
    document.getElementById('it-resp').textContent = 'Run to see output.';
    const sample = document.getElementById('it-sample');
    sample.style.display = 'inline-block';
    if (t.sample_key) {
      sample.onclick = async () => {
        try { const r = await fetch('/sample/' + t.sample_key); ta.value = await r.text(); }
        catch (e) { /* ignore */ }
      };
    } else {
      // Fallback: stuff the placeholder text into the textarea so demos
      // always have a one-click "populate input" experience.
      sample.onclick = () => { ta.value = t.input_placeholder || ''; };
    }

    // Multi-variant sample chips: one chip per bundled sample. Selecting a
    // chip both loads its text and remembers the active sample_key so that
    // the mock path can return a contextually-correct variant response.
    const chips = document.getElementById('it-sample-chips');
    chips.innerHTML = '';
    CURRENT_SAMPLE_KEY = null;
    const variants = Array.isArray(t.sample_keys) ? t.sample_keys : [];
    if (variants.length) {
      const lbl = document.createElement('div');
      lbl.className = 'sample-chip-label';
      lbl.textContent = 'Try a sample:';
      chips.appendChild(lbl);
      variants.forEach((v, idx) => {
        const chip = document.createElement('div');
        chip.className = 'sample-chip';
        chip.textContent = v.label || v.key;
        chip.onclick = async () => {
          chips.querySelectorAll('.sample-chip').forEach(c => c.classList.remove('active'));
          chip.classList.add('active');
          CURRENT_SAMPLE_KEY = v.key;
          try { const r = await fetch('/sample/' + v.key); ta.value = await r.text(); }
          catch (e) { /* ignore */ }
        };
        chips.appendChild(chip);
      });
      chips.style.display = 'flex';
      // Hide the legacy single "Use sample" button when chips are present —
      // the chip row replaces it as the populate-input UI.
      sample.style.display = 'none';
    } else {
      chips.style.display = 'none';
    }

    // Multimodal attached photos (e.g. RFI & Punch-list)
    const attached = document.getElementById('it-attached-photos');
    const strip = document.getElementById('it-attached-strip');
    strip.innerHTML = '';
    if (Array.isArray(t.attached_photos) && t.attached_photos.length) {
      document.getElementById('it-attached-label').textContent =
        t.attached_label || ('Attached photos (' + t.attached_photos.length + ')');
      t.attached_photos.forEach(ph => {
        const fig = document.createElement('figure');
        fig.style.cssText = 'margin:0; width:148px; background:#0B0F14; border:1px solid #2A303A;'
          + ' border-radius:8px; overflow:hidden; display:flex; flex-direction:column;';
        fig.innerHTML = '<img src="/static/demo_images/' + i.id + '/' + ph.file + '"'
          + ' style="width:100%; height:96px; object-fit:cover; display:block;" alt="' + (ph.caption||'') + '">'
          + '<figcaption style="font-size:11px; color:var(--muted); padding:6px 8px; line-height:1.35;">'
          + (ph.caption || ph.file) + '</figcaption>';
        strip.appendChild(fig);
      });
      attached.style.display = 'block';
    } else {
      attached.style.display = 'none';
    }

    // External launchers (e.g. Foundry Foresight for Predictive Maintenance)
    const ext = document.getElementById('it-external-launch');
    ext.innerHTML = '';
    if (t.external_launch && t.external_launch.url) {
      const box = document.createElement('div');
      box.style.cssText = 'background:linear-gradient(135deg, rgba(124,58,237,0.12), rgba(34,197,94,0.10));'
        + ' border:1px solid var(--ai-purple); border-radius:10px; padding:12px 14px;';
      box.innerHTML = '<div style="font-size:11px; letter-spacing:1px; color:var(--ai-purple); text-transform:uppercase; font-weight:700; margin-bottom:6px;">'
        + '🛰 Companion demo · runs locally</div>'
        + '<div style="font-size:14px; margin-bottom:10px; color:var(--text);">'
        + (t.external_launch.blurb || '') + '</div>'
        + '<div class="btn-row">'
        + '  <button id="it-ext-launch" class="btn" style="background:var(--ai-purple); color:#fff;">▶ '
        + (t.external_launch.label || 'Launch companion') + '</button>'
        + '  <button id="it-ext-start" class="btn secondary">⚡ Start companion</button>'
        + '</div>'
        + '<div id="it-ext-status" style="font-size:11px; color:var(--muted); margin-top:6px;"></div>';
      ext.appendChild(box);
      ext.style.display = 'block';
      document.getElementById('it-ext-launch').onclick = () => {
        window.open(t.external_launch.url, '_blank', 'noopener');
      };
      document.getElementById('it-ext-start').onclick = async () => {
        const stEl = document.getElementById('it-ext-status');
        stEl.textContent = 'Starting…';
        try {
          const r = await fetch('/companion/start/' + encodeURIComponent(t.external_launch.id || ''), { method: 'POST' });
          const j = await r.json();
          if (j.ok) { stEl.textContent = j.message || 'Companion is running. Click ▶ to open.'; }
          else { stEl.textContent = 'Could not start: ' + (j.error || 'unknown'); }
        } catch (e) { stEl.textContent = 'Network error: ' + e.message; }
      };
    } else {
      ext.style.display = 'none';
    }

    // Ambient clinical capture (Whisper + Translate)
    const cap = document.getElementById('it-capture');
    const transPane = document.getElementById('it-translate-pane');
    transPane.style.display = 'none';
    document.getElementById('it-translate-text').textContent = '';
    document.getElementById('it-capture-status').textContent = '';
    if (t.capture_enabled) {
      cap.style.display = 'block';
      const capBtn = document.getElementById('it-capture-btn');
      const trBtn = document.getElementById('it-translate-btn');
      const stEl = document.getElementById('it-capture-status');
      capBtn.onclick = async () => {
        capBtn.disabled = true; stEl.textContent = 'Listening… (Whisper on-device)';
        try {
          const r = await fetch('/whisper/transcribe', { method: 'POST' });
          const j = await r.json();
          if (j.ok) {
            ta.value = j.text;
            const tag = j.live ? ('Whisper on-device · ' + j.source + ' · ' + j.latency_ms + ' ms')
                               : ('Mock transcript · ' + j.latency_ms + ' ms (Whisper IR not cached)');
            stEl.textContent = '✔ ' + tag;
          } else {
            stEl.textContent = '✗ ' + (j.error || 'capture failed');
          }
        } catch (e) {
          stEl.textContent = '✗ ' + e.message;
        } finally { capBtn.disabled = false; }
      };
      trBtn.style.display = (t.translate_enabled ? '' : 'none');
      trBtn.onclick = async () => {
        const src = (ta.value || '').trim();
        if (!src) { stEl.textContent = 'Capture or paste a transcript first.'; return; }
        trBtn.disabled = true;
        transPane.style.display = 'block';
        const out = document.getElementById('it-translate-text');
        out.textContent = ''; stEl.textContent = 'Translating on-device (Phi-4-mini)…';
        let acc = '';
        try {
          const resp = await fetch('/translate', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: src, target: 'es' })
          });
          const reader = resp.body.getReader();
          const dec = new TextDecoder();
          let buf = '';
          while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            buf += dec.decode(value, { stream: true });
            const parts = buf.split('\n\n');
            buf = parts.pop();
            for (const p of parts) {
              const line = p.split('\n').find(x => x.startsWith('data:'));
              if (!line) continue;
              try {
                const ev = JSON.parse(line.slice(5).trim());
                if (ev.event === 'delta') { acc += ev.text; out.textContent = acc; }
                if (ev.event === 'complete') {
                  stEl.textContent = '✔ Translated · ' + ev.latency_ms + ' ms · Phi-4-mini on device';
                }
              } catch(_) {}
            }
          }
        } catch (e) {
          stEl.textContent = '✗ translate: ' + e.message;
        } finally { trBtn.disabled = false; }
      };
    } else {
      cap.style.display = 'none';
    }
    return;
  }

  // Vision flow setup
  CURRENT_IMAGE_BLOB = null;
  CURRENT_IMAGE_SAMPLE = null;
  LAST_VISION_ANALYSIS = "";
  const chatLog = document.getElementById('it-chat-log');
  if (chatLog) chatLog.innerHTML = '';
  const chatInput = document.getElementById('it-chat-input');
  if (chatInput) chatInput.value = '';
  document.getElementById('it-vision-label').textContent = t.input_label || 'Image';
  document.getElementById('it-preview').style.display = 'none';
  document.getElementById('it-preview').src = '';
  document.getElementById('it-vision-pill').style.display = 'none';
  document.getElementById('it-vision-md').innerHTML = '<span style="color:var(--muted)">Drop or pick an image to analyze.</span>';

  // Sample tiles
  const samplesEl = document.getElementById('it-samples');
  samplesEl.innerHTML = '';
  (t.sample_images || []).forEach(s => {
    const tile = document.createElement('div'); tile.className = 'sample-tile';
    tile.innerHTML = `<img src="/static/demo_images/${i.id}/${s.file}" alt="${s.name}"><div class="nm">${s.name}</div>`;
    tile.onclick = () => pickSampleImage(i.id, s);
    samplesEl.appendChild(tile);
  });
}

function pickSampleImage(industryId, s) {
  CURRENT_IMAGE_BLOB = null;
  CURRENT_IMAGE_SAMPLE = { industry: industryId, file: s.file, name: s.name };
  const prev = document.getElementById('it-preview');
  prev.src = `/static/demo_images/${industryId}/${s.file}`;
  prev.style.display = 'block';
}

// Drag-drop + click-to-browse + file selection
function bindDropzone() {
  const dz = document.getElementById('it-dropzone');
  const inp = document.getElementById('it-file');
  if (!dz || !inp) return;
  dz.onclick = () => inp.click();
  dz.ondragover = e => { e.preventDefault(); dz.classList.add('over'); };
  dz.ondragleave = () => dz.classList.remove('over');
  dz.ondrop = e => {
    e.preventDefault(); dz.classList.remove('over');
    const f = e.dataTransfer.files && e.dataTransfer.files[0]; if (f) setImageFile(f);
  };
  inp.onchange = () => { const f = inp.files && inp.files[0]; if (f) setImageFile(f); };
}

function setImageFile(file) {
  CURRENT_IMAGE_BLOB = file;
  CURRENT_IMAGE_SAMPLE = null;
  const prev = document.getElementById('it-preview');
  const reader = new FileReader();
  reader.onload = e => { prev.src = e.target.result; prev.style.display = 'block'; };
  reader.readAsDataURL(file);
}

document.getElementById('it-vision-clear').onclick = () => {
  CURRENT_IMAGE_BLOB = null;
  CURRENT_IMAGE_SAMPLE = null;
  document.getElementById('it-preview').style.display = 'none';
  document.getElementById('it-preview').src = '';
  document.getElementById('it-vision-pill').style.display = 'none';
  document.getElementById('it-vision-md').innerHTML = '<span style="color:var(--muted)">Drop or pick an image to analyze.</span>';
  document.getElementById('it-file').value = '';
};

// Minimal markdown renderer — enough for headers, bold/italic, code, lists,
// blockquotes, and pipe tables. No external CDN so this stays offline-safe.
function escapeHtml(s) {
  return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}
function renderMarkdown(src) {
  const lines = src.split(/\r?\n/);
  const out = [];
  let i = 0;
  while (i < lines.length) {
    let line = lines[i];
    // Tables
    if (/^\s*\|.+\|\s*$/.test(line) && i + 1 < lines.length && /^\s*\|?\s*[-:]+(\s*\|\s*[-:]+)+\s*\|?\s*$/.test(lines[i+1])) {
      const header = line.trim().replace(/^\||\|$/g,'').split('|').map(c => c.trim());
      i += 2;
      const rows = [];
      while (i < lines.length && /^\s*\|.+\|\s*$/.test(lines[i])) {
        rows.push(lines[i].trim().replace(/^\||\|$/g,'').split('|').map(c => c.trim()));
        i++;
      }
      let tbl = '<table><thead><tr>' + header.map(h => '<th>' + inline(h) + '</th>').join('') + '</tr></thead><tbody>';
      rows.forEach(r => tbl += '<tr>' + r.map(c => '<td>' + inline(c) + '</td>').join('') + '</tr>');
      tbl += '</tbody></table>';
      out.push(tbl); continue;
    }
    // Headings
    let m;
    if ((m = line.match(/^###\s+(.*)$/))) { out.push('<h3>' + inline(m[1]) + '</h3>'); i++; continue; }
    if ((m = line.match(/^##\s+(.*)$/)))  { out.push('<h2>' + inline(m[1]) + '</h2>'); i++; continue; }
    if ((m = line.match(/^#\s+(.*)$/)))   { out.push('<h1>' + inline(m[1]) + '</h1>'); i++; continue; }
    // Blockquote
    if (line.startsWith('> ')) {
      const buf = [];
      while (i < lines.length && lines[i].startsWith('> ')) { buf.push(lines[i].slice(2)); i++; }
      out.push('<blockquote>' + inline(buf.join(' ')) + '</blockquote>'); continue;
    }
    // Unordered list
    if (/^\s*[-*]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) { items.push(lines[i].replace(/^\s*[-*]\s+/, '')); i++; }
      out.push('<ul>' + items.map(x => '<li>' + inline(x) + '</li>').join('') + '</ul>'); continue;
    }
    // Ordered list
    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) { items.push(lines[i].replace(/^\s*\d+\.\s+/, '')); i++; }
      out.push('<ol>' + items.map(x => '<li>' + inline(x) + '</li>').join('') + '</ol>'); continue;
    }
    // Blank line
    if (line.trim() === '') { out.push(''); i++; continue; }
    // Paragraph
    const buf = [line];
    i++;
    while (i < lines.length && lines[i].trim() !== '' && !/^(#{1,3}\s|>\s|[-*]\s|\d+\.\s|\|)/.test(lines[i])) {
      buf.push(lines[i]); i++;
    }
    out.push('<p>' + inline(buf.join(' ')) + '</p>');
  }
  return out.join('\n');
  function inline(s) {
    s = escapeHtml(s);
    s = s.replace(/`([^`]+)`/g, '<code>$1</code>');
    s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    s = s.replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>');
    return s;
  }
}

function setVisionPill(meta) {
  const pill = document.getElementById('it-vision-pill');
  const src = meta.source || '';
  const isLive = src && src !== 'mock' && !src.includes('mock');
  const srcClass = isLive ? 'live' : 'mock';
  let srcLabel;
  if (src === 'phi_silica') srcLabel = 'Phi Silica · NPU';
  else if (src.startsWith('phi35_vision') && src.includes('gpu')) srcLabel = 'Phi-3.5-Vision · Arc GPU';
  else if (src.startsWith('phi35_vision') && src.includes('cpu')) srcLabel = 'Phi-3.5-Vision · CPU';
  else if (src.startsWith('phi35_vision')) srcLabel = 'Phi-3.5-Vision · Local';
  else if (isLive) srcLabel = src;
  else srcLabel = 'Mock (vision service offline)';
  let extras = '';
  if (meta.category) extras += `<span><span class="k">Category</span>${meta.category}</span>`;
  if (meta.severity) extras += `<span><span class="k">Severity</span>${meta.severity}</span>`;
  if (meta.confidence) extras += `<span><span class="k">Confidence</span>${meta.confidence}%</span>`;
  pill.innerHTML =
    `<span class="src ${srcClass}">● ${srcLabel}</span>` +
    `<span><span class="k">Latency</span>${meta.latency_ms} ms</span>` + extras;
  pill.style.display = 'inline-flex';
}

async function runVisionTab(forceMock) {
  const i = ind(); const t = CURRENT_IND_TAB; if (!i || !t) return;
  if (!forceMock && !CURRENT_IMAGE_BLOB && !CURRENT_IMAGE_SAMPLE) {
    document.getElementById('it-vision-md').innerHTML = '<span style="color:var(--err)">Pick an image first.</span>';
    return;
  }
  const runBtn  = document.getElementById('it-vision-run');
  const mockBtn = document.getElementById('it-vision-run-mock');
  const warn    = document.getElementById('it-vision-warn');
  warn.style.display = 'none';
  runBtn.disabled = true; mockBtn.disabled = true;
  const oldLabel = runBtn.textContent;
  runBtn.textContent  = forceMock ? '⏳ Mock…' : '⏳ Analyzing…';
  document.getElementById('it-vision-md').innerHTML =
    '<span style="color:var(--muted)">' + (forceMock ? '🎭 Running mock (bypassing hardware)…' : '⚡ Running live on NPU…') + '</span>';
  document.getElementById('it-vision-pill').style.display = 'none';

  let warnTimer = null;
  if (!forceMock) {
    warnTimer = setTimeout(() => {
      warn.innerHTML = '<b>Still working…</b> live vision is taking >25 s. Click <b>🎭 Run Mock</b> for a guaranteed fallback.';
      warn.style.display = 'block';
    }, 25000);
  }

  let resp;
  try {
    if (forceMock) {
      resp = await fetch(`/industry/${i.id}/vision/${t.id}?mock=1`, {
        method: 'POST', headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ mock: true })
      });
    } else if (CURRENT_IMAGE_BLOB) {
      const fd = new FormData();
      fd.append('image', CURRENT_IMAGE_BLOB, CURRENT_IMAGE_BLOB.name || 'photo.jpg');
      resp = await fetch(`/industry/${i.id}/vision/${t.id}`, { method: 'POST', body: fd });
    } else {
      resp = await fetch(`/industry/${i.id}/vision/${t.id}`, {
        method: 'POST', headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ sample: CURRENT_IMAGE_SAMPLE.file, industry: CURRENT_IMAGE_SAMPLE.industry })
      });
    }
    if (!resp.ok) {
      const j = await resp.json().catch(() => ({}));
      document.getElementById('it-vision-md').innerHTML =
        '<span style="color:var(--err)">Error: ' + (j.error || resp.statusText) + '</span>';
      return;
    }

    const reader = resp.body.getReader(); const dec = new TextDecoder(); let buf = '';
    let mdBuf = ''; let mdEl = document.getElementById('it-vision-md'); mdEl.innerHTML = '';
    while (true) {
      const { value, done } = await reader.read(); if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf('\n\n')) !== -1) {
        const chunk = buf.slice(0, idx); buf = buf.slice(idx + 2);
        const m = chunk.match(/^data: (.+)$/m); if (!m) continue;
        if (m[1] === '[DONE]') continue;
        let upd; try { upd = JSON.parse(m[1]); } catch (_) { continue; }
        if (upd.type === 'vision') {
          setVisionPill(upd);
          mdEl.innerHTML = '<span style="color:var(--muted)">📸 Vision done in ' + upd.latency_ms + ' ms · generating report…</span>';
        } else if (upd.type === 'text') {
          mdBuf += upd.text;
          mdEl.innerHTML = renderMarkdown(mdBuf);
          mdEl.scrollTop = mdEl.scrollHeight;
        } else if (upd.type === 'error') {
          mdEl.innerHTML += '<div style="color:var(--err)">' + upd.message + '</div>';
        }
      }
    }
    LAST_VISION_ANALYSIS = mdBuf;
    if (t.chat_enabled) {
      document.getElementById('it-chat').classList.remove('hidden');
      document.getElementById('it-chat-log').innerHTML =
        '<div style="color:var(--muted)">Ask a follow-up about the assessment — patient-friendly language, treatment implications, next imaging, etc.</div>';
    }
  } catch (e) {
    document.getElementById('it-vision-md').innerHTML =
      '<span style="color:var(--err)">Error: ' + e + '</span>';
  } finally {
    if (warnTimer) clearTimeout(warnTimer);
    warn.style.display = 'none';
    runBtn.disabled = false; mockBtn.disabled = false;
    runBtn.textContent = oldLabel;
  }
}

document.getElementById('it-vision-run').onclick      = () => runVisionTab(false);
document.getElementById('it-vision-run-mock').onclick = () => runVisionTab(true);

// Healthcare follow-up chat
async function sendChat() {
  const input = document.getElementById('it-chat-input');
  const q = input.value.trim();
  if (!q) return;
  if (!LAST_VISION_ANALYSIS) return;
  const log = document.getElementById('it-chat-log');
  if (log.firstChild && log.firstChild.style && log.firstChild.style.color === 'var(--muted)') log.innerHTML = '';
  const qEl = document.createElement('div'); qEl.className = 'q'; qEl.textContent = '🩺 ' + q;
  const aEl = document.createElement('div'); aEl.className = 'a'; aEl.textContent = '…';
  log.appendChild(qEl); log.appendChild(aEl);
  log.scrollTop = log.scrollHeight;
  input.value = '';

  try {
    const r = await fetch('/industry/healthcare/clinical_vision/chat', {
      method: 'POST', headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ question: q, context: LAST_VISION_ANALYSIS })
    });
    const reader = r.body.getReader(); const dec = new TextDecoder(); let buf = '';
    let acc = '';
    while (true) {
      const { value, done } = await reader.read(); if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf('\n\n')) !== -1) {
        const chunk = buf.slice(0, idx); buf = buf.slice(idx + 2);
        const m = chunk.match(/^data: (.+)$/m); if (!m) continue;
        if (m[1] === '[DONE]') continue;
        let upd; try { upd = JSON.parse(m[1]); } catch (_) { continue; }
        if (upd.type === 'text') { acc += upd.text; aEl.textContent = acc; }
      }
      log.scrollTop = log.scrollHeight;
    }
  } catch (e) {
    aEl.textContent = 'Error: ' + e;
  }
}
document.getElementById('it-chat-send').onclick = sendChat;
document.getElementById('it-chat-input').addEventListener('keydown', e => {
  if (e.key === 'Enter') sendChat();
});

// Bind dropzone once on boot
bindDropzone();

// ─────────────────────────────────────────────────────────────────
// Structured "form" renderers — each (industry, tab) produces a
// dossier-style card stack so the model output looks like it was
// extracted into specific fields rather than dumped as code/markdown.
// Returns an HTML string or null (caller falls back to plain text).
// ─────────────────────────────────────────────────────────────────
function _esc(s) {
  if (s === undefined || s === null) return '';
  return String(s)
    .replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
    .replace(/"/g,'&quot;').replace(/'/g,'&#39;');
}
function _pillClass(value) {
  if (!value) return 'neutral';
  const v = String(value).toLowerCase().replace(/[^a-z0-9_]/g,'_');
  return v;
}
function _card(label, body, accent) {
  return '<div class="fcard accent-' + (accent||'blue') + '">' +
    '<div class="flabel">' + label + '</div>' +
    '<div class="fbody">' + body + '</div></div>';
}
function _mdInline(s) {
  if (!s) return '';
  return _esc(s)
    .replace(/\*\*(.+?)\*\*/g, '<b>$1</b>')
    .replace(/\*(.+?)\*/g, '<i>$1</i>')
    .replace(/`([^`]+)`/g, '<code>$1</code>');
}
// Parse "## Header\nbody..." markdown into [{header, body}] sections.
function _splitMdSections(md) {
  if (!md) return [];
  const lines = md.split(/\r?\n/);
  const out = []; let cur = null;
  for (const ln of lines) {
    const m = ln.match(/^##+\s+(.+)$/);
    if (m) { if (cur) out.push(cur); cur = { header: m[1].trim(), lines: [] }; }
    else if (cur) cur.lines.push(ln);
    else if (ln.trim()) out.push({ header: '', lines: [ln] });
  }
  if (cur) out.push(cur);
  return out.map(s => ({
    header: s.header,
    body: (s.lines || []).join('\n').trim(),
  }));
}
function _renderBodyMd(body) {
  if (!body) return '<span style="color:var(--muted)">—</span>';
  const lines = body.split(/\r?\n/);
  let html = '', inUl = false, paraBuf = [];
  const flushPara = () => { if (paraBuf.length) { html += '<div>' + _mdInline(paraBuf.join(' ')) + '</div>'; paraBuf = []; } };
  for (const ln of lines) {
    if (/^\s*[-*]\s+/.test(ln)) {
      flushPara();
      if (!inUl) { html += '<ul>'; inUl = true; }
      html += '<li>' + _mdInline(ln.replace(/^\s*[-*]\s+/, '')) + '</li>';
    } else if (!ln.trim()) {
      if (inUl) { html += '</ul>'; inUl = false; }
      flushPara();
    } else {
      if (inUl) { html += '</ul>'; inUl = false; }
      paraBuf.push(ln.trim());
    }
  }
  if (inUl) html += '</ul>';
  flushPara();
  return html;
}

// Per-section colour: matches section header to an accent.
const _SECTION_ACCENT = {
  // healthcare/care_summary
  'one-liner': 'blue', 'active problems': 'amber', 'recent course': 'cyan',
  'meds & allergies': 'purple', 'watch / follow-up': 'green',
  // energy/well_log
  'headline': 'blue', 'anomalies detected': 'amber',
  'recommended next action': 'green', 'confidence': 'cyan',
  // Zava code-platform tabs (docs / review / tests)
  'purpose': 'blue', 'request': 'cyan', 'response': 'purple', 'example': 'blue',
  'findings': 'amber', 'verdict': 'green', 'covered': 'green', 'notes': 'blue',
};

// Zava code-platform output renderer: fenced ``` blocks become <pre> code
// cards; "## Header" sections become coloured cards; plain prose renders as
// markdown bullets/paragraphs. Used for the markets/risk/wealth dev tools so
// generated code + docs + review findings look developer-grade (and so the
// generic JSON fallback never hijacks a markdown body via a stray {...}).
function _renderCodeDoc(md) {
  if (!md) return null;
  const parts = String(md).split('```');
  let html = '';
  for (let idx = 0; idx < parts.length; idx++) {
    const seg = parts[idx];
    if (idx % 2 === 1) {
      const code = seg.replace(/^[a-zA-Z0-9_+\-]*\r?\n/, '').replace(/\s+$/, '');
      if (code) html += '<pre class="zava-code">' + _esc(code) + '</pre>';
    } else {
      const t = seg.trim();
      if (!t) continue;
      if (/^##\s+/m.test(t)) {
        for (const s of _splitMdSections(t)) {
          if (!s.header && !s.body) continue;
          html += _card(s.header || 'Notes', _renderBodyMd(s.body), _accentForSection(s.header));
        }
      } else {
        html += '<div class="zava-prose">' + _renderBodyMd(t) + '</div>';
      }
    }
  }
  return html || null;
}
function _accentForSection(header) {
  const k = (header || '').toLowerCase().replace(/[*_`]/g,'').trim();
  return _SECTION_ACCENT[k] || 'blue';
}

function renderTabStructured(industry, tab, output, parsed) {
  try {
    const key = industry + '/' + tab;
    // ── Zava code-platform tabs: render code / docs / review ────────
    if ((industry === 'markets' || industry === 'risk' || industry === 'wealth') &&
        (tab === 'tests' || tab === 'docs' || tab === 'review')) {
      return _renderCodeDoc(output);
    }
    if (key === 'healthcare/note_tidy' && parsed && typeof parsed === 'object') {
      const obj = parsed.objective || {};
      const plan = Array.isArray(parsed.plan) ? parsed.plan : [];
      let html = '';
      html += _card('S — Subjective', _mdInline(parsed.subjective || '—'), 'blue');
      const objBody =
        '<div class="kvgrid">' +
          '<div class="k">Vitals</div><div class="v">' + _mdInline(obj.vitals || '—') + '</div>' +
          '<div class="k">Exam</div><div class="v">' + _mdInline(obj.exam || '—') + '</div>' +
        '</div>';
      html += _card('O — Objective', objBody, 'cyan');
      html += _card('A — Assessment', _mdInline(parsed.assessment || '—'), 'amber');
      const planBody = plan.length
        ? '<ul>' + plan.map(p => '<li>' + _mdInline(p) + '</li>').join('') + '</ul>'
        : '<span style="color:var(--muted)">—</span>';
      html += _card('P — Plan', planBody, 'green');
      // Dr-signed footer
      html += '<div class="fcard signed"><div class="flabel">Signed</div>' +
        '<div class="fbody">Dr. M. Ortega · ' + new Date().toLocaleString() + '</div>' +
        '<div class="sig">Auto-drafted on-device · clinician review required</div></div>';
      return html;
    }

    // ── Energy: Predictive Maintenance (parsed JSON) ──────────────
    if (key === 'energy/predictive_maintenance' && parsed && typeof parsed === 'object') {
      let html = '';
      // Asset header card with risk score + health pill + priority
      const health = parsed.overall_health || '';
      const prio = parsed.work_order_priority || '';
      const score = parsed.risk_score;
      const header =
        '<div style="display:flex; flex-wrap:wrap; gap:8px; align-items:center;">' +
          '<span style="font-size:18px; font-weight:700;">' + _esc(parsed.asset || 'Asset') + '</span>' +
          (health ? '<span class="pill ' + _pillClass(health) + '">' + _esc(health) + '</span>' : '') +
          (prio ? '<span class="pill ' + _pillClass(prio) + '">' + _esc(prio) + '</span>' : '') +
          (typeof score === 'number'
            ? '<span style="margin-left:auto; font-size:13px; color:var(--muted)">Risk score <b style="color:var(--fg); font-size:18px;">' + score.toFixed(1) + '</b> / 10</span>'
            : '') +
        '</div>';
      const accent = (health === 'critical' || prio === 'P1') ? 'red'
                   : (health === 'degrading') ? 'amber'
                   : (health === 'watch') ? 'amber' : 'green';
      html += _card('Asset Health', header, accent);

      const findings = Array.isArray(parsed.primary_findings) ? parsed.primary_findings : [];
      if (findings.length) {
        let tbl = '<table><thead><tr><th>Channel</th><th>Observation</th><th>Deviation</th><th>Severity</th></tr></thead><tbody>';
        for (const f of findings) {
          tbl += '<tr>' +
            '<td><code>' + _esc(f.channel || '') + '</code></td>' +
            '<td>' + _mdInline(f.observation || '') + '</td>' +
            '<td>' + _mdInline(f.deviation_vs_baseline || '') + '</td>' +
            '<td><span class="pill ' + _pillClass(f.severity) + '">' + _esc(f.severity || '') + '</span></td>' +
            '</tr>';
        }
        tbl += '</tbody></table>';
        html += _card('Primary Findings', tbl, 'cyan');
      }
      const modes = Array.isArray(parsed.likely_failure_modes) ? parsed.likely_failure_modes : [];
      if (modes.length) {
        html += _card('Likely Failure Modes',
          '<ul>' + modes.map(m => '<li>' + _mdInline(m) + '</li>').join('') + '</ul>', 'purple');
      }
      const actBody =
        '<div class="kvgrid">' +
          '<div class="k">Action</div><div class="v">' + _mdInline(parsed.recommended_action || '—') + '</div>' +
          '<div class="k">Window</div><div class="v"><span class="pill ' + _pillClass(parsed.recommended_action_window) + '">' + _esc(parsed.recommended_action_window || '—') + '</span></div>' +
        '</div>';
      html += _card('Recommended Action', actBody, 'amber');
      return html;
    }

    // ── Construction: RFI / Punch-list triage (parsed JSON) ───────
    if (key === 'construction/rfi_triage' && parsed && typeof parsed === 'object') {
      let html = '';
      const head =
        '<div style="display:flex; flex-wrap:wrap; gap:8px; align-items:center;">' +
          '<span class="pill ' + _pillClass(parsed.item_type) + '">' + _esc(parsed.item_type || '—') + '</span>' +
          '<span class="pill ' + _pillClass(parsed.urgency) + '">' + _esc(parsed.urgency || '—') + ' urgency</span>' +
          '<span class="pill neutral">' + _esc(parsed.category || '—') + '</span>' +
          (parsed.requires_site_visit ? '<span class="pill medium">site visit</span>' : '') +
        '</div>' +
        '<div style="margin-top:8px; font-size:15px;">' + _mdInline(parsed.one_line_summary || '') + '</div>';
      const accent = (parsed.urgency === 'critical' || parsed.urgency === 'high') ? 'red'
                   : (parsed.urgency === 'medium') ? 'amber' : 'cyan';
      html += _card('Triage', head, accent);

      const meta =
        '<div class="kvgrid">' +
          '<div class="k">Respondent</div><div class="v">' + _esc(parsed.suggested_respondent || '—') + '</div>' +
          '<div class="k">Reference</div><div class="v"><code>' + _esc(parsed.location_or_drawing_ref || '—') + '</code></div>' +
          '<div class="k">Key dates</div><div class="v">' +
            ((parsed.key_dates_mentioned || []).map(d => '<span class="pill neutral">' + _esc(d) + '</span>').join(' ') || '<span style="color:var(--muted)">none</span>') +
          '</div>' +
        '</div>';
      html += _card('Routing', meta, 'blue');
      html += _card('Suggested Next Step', _mdInline(parsed.suggested_next_step || '—'), 'green');
      return html;
    }

    // ── Generic JSON fallback (any unknown parsed JSON) ───────────
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
      const keys = Object.keys(parsed);
      if (keys.length && keys.length <= 12) {
        const rows = keys.map(k => {
          const v = parsed[k];
          let body;
          if (Array.isArray(v)) body = '<ul>' + v.map(x => '<li>' + _mdInline(typeof x === 'string' ? x : JSON.stringify(x)) + '</li>').join('') + '</ul>';
          else if (typeof v === 'object' && v !== null) body = '<code>' + _esc(JSON.stringify(v)) + '</code>';
          else body = _mdInline(String(v));
          return _card(k.replace(/_/g, ' '), body, 'blue');
        });
        return rows.join('');
      }
    }

    // ── Markdown tabs: split on "## Headers" into colored cards ───
    const text = output || '';
    if (text && /^##\s+/m.test(text)) {
      const secs = _splitMdSections(text);
      if (secs.length >= 2) {
        let html = '';
        for (const s of secs) {
          if (!s.header && !s.body) continue;
          html += _card(s.header || 'Notes', _renderBodyMd(s.body), _accentForSection(s.header));
        }
        // construction/spec_qa is a 1-3 sentence answer — special case below
        return html;
      }
    }

    // construction/spec_qa: short prose — show as answer card with citations pill
    if (key === 'construction/spec_qa' && text) {
      const cite = (text.match(/(?:Section|§|Spec\s+Section|Per\s+section)\s*[A-Z0-9.\-]+/i) || [])[0];
      const citePill = cite ? '<span class="pill rfi" style="margin-left:8px;">' + _esc(cite) + '</span>' : '';
      return _card('Answer' + citePill, _mdInline(text), 'blue');
    }

    return null;
  } catch (e) {
    console.warn('renderTabStructured error', e);
    return null;
  }
}

async function runTextTab(forceMock) {
  const i = ind(); const t = CURRENT_IND_TAB; if (!i || !t) return;
  const txt = document.getElementById('it-input').value.trim();
  const resp = document.getElementById('it-resp');
  const warn = document.getElementById('it-live-warn');
  if (!txt) { resp.textContent = 'Input required.'; return; }
  warn.style.display = 'none';
  const liveBtn = document.getElementById('it-run');
  const mockBtn = document.getElementById('it-run-mock');
  liveBtn.disabled = true; mockBtn.disabled = true;
  const banner = forceMock
    ? '🎭 Running mock (bypassing hardware)…'
    : '⚡ Running live on NPU…';
  resp.textContent = banner;
  let warnTimer = null;
  if (!forceMock) {
    warnTimer = setTimeout(() => {
      warn.innerHTML = '<b>Still working…</b> live NPU is taking >25 s. Click <b>🎭 Run Mock</b> for a guaranteed fallback.';
      warn.style.display = 'block';
    }, 25000);
  }
  try {
    const r = await fetch('/industry/' + i.id + '/' + t.id, {method:'POST',
      headers:{'content-type':'application/json'},
      body: JSON.stringify({text: txt, mock: !!forceMock, sample_key: CURRENT_SAMPLE_KEY})});
    const j = await r.json();
    if (j.error) { resp.textContent = 'Error: ' + j.error; resp.classList.remove('formed'); return; }
    const formed = renderTabStructured(i.id, t.id, j.output, j.parsed);
    if (formed) {
      resp.classList.add('formed');
      resp.innerHTML = formed;
    } else if (t.output_kind === 'json' && j.parsed) {
      resp.classList.remove('formed');
      resp.textContent = JSON.stringify(j.parsed, null, 2);
    } else {
      resp.classList.remove('formed');
      resp.textContent = j.output || '(no output)';
    }
  } catch (e) { resp.textContent = 'Error: ' + e; }
  finally {
    if (warnTimer) clearTimeout(warnTimer);
    warn.style.display = 'none';
    liveBtn.disabled = false; mockBtn.disabled = false;
  }
}
document.getElementById('it-run').onclick      = () => runTextTab(false);
document.getElementById('it-run-mock').onclick = () => runTextTab(true);

// Presenter hotkeys
document.addEventListener('keydown', e => {
  if (e.target && /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) return;
  if (e.shiftKey && e.key === 'R') { document.getElementById('btn-reset').click(); return; }
  if (e.key === 's' || e.key === 'S') { toggleSiliconCollapsed(); }
  if (e.key === 'm' || e.key === 'M') { toggleRailCollapsed(); }
});

// Independent minimize/maximize for the two right-hand panels. The body
// classes drive a typescale that bumps every demo-relevant element so the
// back of the room can read the screen when panels are collapsed.
function _applyExpandClass() {
  var r = document.body.classList.contains('rail-collapsed');
  var s = document.body.classList.contains('silicon-collapsed');
  document.body.classList.remove('expand-1','expand-2');
  if (r && s) document.body.classList.add('expand-2');
  else if (r || s) document.body.classList.add('expand-1');
}
function toggleRailCollapsed() {
  document.body.classList.toggle('rail-collapsed');
  var btn = document.getElementById('btn-rail-toggle');
  if (btn) btn.textContent = document.body.classList.contains('rail-collapsed') ? '+' : '−';
  if (btn) btn.title = document.body.classList.contains('rail-collapsed')
    ? 'Restore Session savings (M)' : 'Minimize Session savings (M)';
  _applyExpandClass();
}
function toggleSiliconCollapsed() {
  var w = document.getElementById('silicon-widget');
  if (!w) return;
  w.classList.toggle('collapsed');
  document.body.classList.toggle('silicon-collapsed', w.classList.contains('collapsed'));
  var btn = document.getElementById('sw-mini-btn');
  if (btn) {
    var collapsed = w.classList.contains('collapsed');
    btn.textContent = collapsed ? '+' : '−';
    btn.title = collapsed ? 'Restore On-device Compute Utilization (S)'
                          : 'Minimize On-device Compute Utilization (S)';
  }
  _applyExpandClass();
}
document.addEventListener('DOMContentLoaded', function() {
  var rb = document.getElementById('btn-rail-toggle');
  if (rb) rb.addEventListener('click', toggleRailCollapsed);
  var sb = document.getElementById('sw-mini-btn');
  if (sb) sb.addEventListener('click', function(e) { e.stopPropagation(); toggleSiliconCollapsed(); });
});

// ────────────────────────────────────────────────────────────────────────
// Boot
// ────────────────────────────────────────────────────────────────────────
(async function boot() {
  await refreshStatus();
  await loadSpecs();
  await loadIndustries();
  loadCostSnapshot();
  const sse = new EventSource('/cost/stream');
  sse.addEventListener('hello', e => { try { applySummary(JSON.parse(e.data)); } catch(_){} });
  sse.onmessage = e => {
    try { const ev = JSON.parse(e.data); appendEvent(ev); loadCostSnapshot(); } catch(_){}
  };
})();
</script>

<!-- ── On-device silicon widget (bottom-right) ─────────────────────────── -->
<style>
  #silicon-widget {
    position: fixed; right: 16px; bottom: 16px; width: 340px;
    background: linear-gradient(180deg, rgba(11,15,25,0.96) 0%, rgba(15,20,32,0.96) 100%);
    border: 1px solid rgba(124,58,237,0.35);
    border-radius: 14px;
    box-shadow: 0 12px 40px rgba(0,0,0,0.55), 0 0 0 1px rgba(255,255,255,0.04) inset;
    padding: 12px 14px 10px;
    font-family: -apple-system, Segoe UI, sans-serif;
    color: #E6E8EE;
    z-index: 9999;
    backdrop-filter: blur(6px);
    transition: transform 260ms cubic-bezier(.2,.7,.2,1), opacity 200ms ease,
                width 240ms ease, height 240ms ease, padding 220ms ease;
    overflow: hidden;
  }
  #silicon-widget.collapsed {
    width: 220px; padding: 8px 12px;
  }
  #silicon-widget.collapsed .sw-body { display: none; }
  #silicon-widget.collapsed .sw-head { margin-bottom: 0; }
  #silicon-widget .sw-head {
    display: flex; align-items: center; justify-content: space-between;
    font-size: 11.5px; letter-spacing: 1.2px; text-transform: uppercase;
    color: #9CA3AF; margin-bottom: 8px; user-select: none; gap: 8px;
  }
  #silicon-widget .sw-title { color: #C4B5FD; font-weight: 700; flex: 1;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  #silicon-widget .sw-pill {
    display: inline-flex; align-items: center; gap: 5px;
    padding: 2px 8px; border-radius: 999px; font-size: 10px;
    border: 1px solid currentColor; letter-spacing: 0.5px; flex-shrink: 0;
  }
  #silicon-widget .sw-pill.live   { color: #22C55E; }
  #silicon-widget .sw-pill.mock   { color: #F59E0B; }
  #silicon-widget .sw-pill .dot   { width: 6px; height: 6px; border-radius: 50%; background: currentColor; }
  #silicon-widget .sw-mini {
    width: 22px; height: 22px; padding: 0; line-height: 1;
    background: transparent; border: 1px solid #2A303A; color: #9CA3AF;
    border-radius: 5px; cursor: pointer; font-size: 14px; font-weight: 700;
    display: flex; align-items: center; justify-content: center; flex-shrink: 0;
  }
  #silicon-widget .sw-mini:hover { color: #C4B5FD; border-color: #C4B5FD; }
  #silicon-widget .sw-row {
    display: grid; grid-template-columns: 32px 1fr 36px; gap: 8px;
    align-items: center; padding: 4px 0;
  }
  #silicon-widget .sw-label { font-size: 10px; font-weight: 700; letter-spacing: 1px; }
  #silicon-widget .sw-label.cpu { color: #60A5FA; }
  #silicon-widget .sw-label.gpu { color: #C4B5FD; }
  #silicon-widget .sw-label.npu { color: #34D399; }
  #silicon-widget .sw-label.mem { color: #9CA3AF; }
  #silicon-widget .sw-bar {
    position: relative; height: 16px; background: rgba(255,255,255,0.05);
    border-radius: 4px; overflow: hidden;
  }
  #silicon-widget .sw-fill {
    position: absolute; left:0; top:0; bottom:0;
    width: 0%; transition: width 220ms cubic-bezier(.2,.7,.2,1);
    border-radius: 4px;
  }
  #silicon-widget .sw-fill.cpu { background: linear-gradient(90deg, #1E40AF, #60A5FA); }
  #silicon-widget .sw-fill.gpu { background: linear-gradient(90deg, #6D28D9, #C4B5FD); }
  #silicon-widget .sw-fill.npu { background: linear-gradient(90deg, #047857, #34D399); }
  #silicon-widget .sw-fill.mem { background: linear-gradient(90deg, #374151, #9CA3AF); }
  #silicon-widget .sw-pct {
    font-size: 11px; font-weight: 700; text-align: right; font-variant-numeric: tabular-nums;
  }
  #silicon-widget canvas { display: block; width: 100%; height: 28px; margin-top: 4px; }
  #silicon-widget .sw-foot {
    margin-top: 6px; font-size: 9.5px; color: #6B7280; letter-spacing: 0.3px;
    display: flex; justify-content: space-between;
  }
  #silicon-widget .sw-foot .sw-link { color: #9CA3AF; cursor: pointer; }
  #silicon-widget .sw-foot .sw-link:hover { color: #C4B5FD; }
</style>
<div id="silicon-widget" title="On-device Compute Utilization">
  <div class="sw-head">
    <span class="sw-title">On-device Compute Utilization</span>
    <span class="sw-pill mock" id="sw-pill"><span class="dot"></span><span id="sw-pill-text">init</span></span>
    <button class="sw-mini" id="sw-mini-btn" title="Minimize (S)">−</button>
  </div>
  <div class="sw-body">
  <div class="sw-row">
    <span class="sw-label cpu">CPU</span>
    <div class="sw-bar"><div class="sw-fill cpu" id="sw-cpu-fill"></div></div>
    <span class="sw-pct" id="sw-cpu-pct">0%</span>
  </div>
  <div class="sw-row">
    <span class="sw-label gpu">GPU</span>
    <div class="sw-bar"><div class="sw-fill gpu" id="sw-gpu-fill"></div></div>
    <span class="sw-pct" id="sw-gpu-pct">0%</span>
  </div>
  <div class="sw-row">
    <span class="sw-label npu">NPU</span>
    <div class="sw-bar"><div class="sw-fill npu" id="sw-npu-fill"></div></div>
    <span class="sw-pct" id="sw-npu-pct">0%</span>
  </div>
  <canvas id="sw-spark" width="320" height="48"></canvas>
  <div class="sw-row" style="margin-top:2px;">
    <span class="sw-label mem">MEM</span>
    <div class="sw-bar"><div class="sw-fill mem" id="sw-mem-fill"></div></div>
    <span class="sw-pct" id="sw-mem-pct">0%</span>
  </div>
  <div class="sw-foot">
    <span id="sw-source">—</span>
    <span class="sw-link" id="sw-toggle-mock" title="Force mock for rehearsal">force mock</span>
  </div>
  </div>
</div>
<script>
(function siliconWidget() {
  var forceMock = false;
  var lastSeries = { cpu: [], gpu: [], npu: [] };
  var pollMs = 600;
  var canvas = document.getElementById('sw-spark');
  var ctx = canvas.getContext('2d');

  function drawSpark() {
    var W = canvas.width, H = canvas.height;
    ctx.clearRect(0,0,W,H);
    function line(arr, color) {
      if (!arr || !arr.length) return;
      var n = arr.length, max = 100;
      ctx.beginPath();
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = color;
      for (var i=0; i<n; i++) {
        var x = (i / (n-1 || 1)) * W;
        var y = H - (arr[i]/max) * (H - 2) - 1;
        if (i===0) ctx.moveTo(x,y); else ctx.lineTo(x,y);
      }
      ctx.stroke();
    }
    // Soft fill for NPU (the hero line)
    var n = lastSeries.npu.length;
    if (n) {
      ctx.beginPath();
      ctx.moveTo(0, H);
      for (var i=0; i<n; i++) {
        var x = (i / (n-1 || 1)) * W;
        var y = H - (lastSeries.npu[i]/100) * (H - 2) - 1;
        ctx.lineTo(x, y);
      }
      ctx.lineTo(W, H); ctx.closePath();
      ctx.fillStyle = 'rgba(52,211,153,0.18)';
      ctx.fill();
    }
    line(lastSeries.cpu, '#60A5FA');
    line(lastSeries.gpu, '#C4B5FD');
    line(lastSeries.npu, '#34D399');
  }

  function setFill(id, pct) {
    var el = document.getElementById(id);
    if (el) el.style.width = Math.max(0, Math.min(100, pct||0)) + '%';
  }
  function setText(id, t) {
    var el = document.getElementById(id);
    if (el) el.textContent = t;
  }

  async function poll() {
    try {
      var url = '/silicon/metrics' + (forceMock ? '?mock=1' : '');
      var r = await fetch(url, { cache: 'no-store' });
      if (!r.ok) throw new Error('http '+r.status);
      var m = await r.json();
      var cpu = (m.cpu && m.cpu.percent) || 0;
      var gpu = (m.gpu && m.gpu.percent) || 0;
      var npu = (m.npu && m.npu.percent) || 0;
      var mem = (m.memory && m.memory.percent) || 0;
      setFill('sw-cpu-fill', cpu); setText('sw-cpu-pct', cpu.toFixed(0)+'%');
      setFill('sw-gpu-fill', gpu); setText('sw-gpu-pct', gpu.toFixed(0)+'%');
      setFill('sw-npu-fill', npu); setText('sw-npu-pct', npu.toFixed(0)+'%');
      setFill('sw-mem-fill', mem); setText('sw-mem-pct', mem.toFixed(0)+'%');
      lastSeries.cpu = (m.cpu && m.cpu.history) || [];
      lastSeries.gpu = (m.gpu && m.gpu.history) || [];
      lastSeries.npu = (m.npu && m.npu.history) || [];
      drawSpark();
      var pill = document.getElementById('sw-pill');
      var pillText = document.getElementById('sw-pill-text');
      if (m.source === 'live') {
        pill.classList.remove('mock'); pill.classList.add('live');
        pillText.textContent = 'live';
      } else {
        pill.classList.remove('live'); pill.classList.add('mock');
        pillText.textContent = forceMock ? 'mock (forced)' : 'mock';
      }
      var foot = document.getElementById('sw-source');
      if (m.source === 'live' && m.endpoint) {
        foot.textContent = 'PCMonitor @ ' + m.endpoint.replace('http://','');
      } else {
        foot.textContent = 'synthetic · driven by cost_log';
      }
    } catch (err) {
      var pill = document.getElementById('sw-pill');
      pill.classList.remove('live'); pill.classList.add('mock');
      setText('sw-pill-text', 'offline');
    }
  }

  document.getElementById('sw-toggle-mock').addEventListener('click', function() {
    forceMock = !forceMock;
    this.textContent = forceMock ? 'allow live' : 'force mock';
    poll();
  });

  poll();
  setInterval(poll, pollMs);
})();
</script>
</body>
</html>
"""


@app.get("/")
def index():
    return Response(INDEX_HTML, mimetype="text/html")


if __name__ == "__main__":
    _port = int(_os.environ.get("PORT", "5000"))
    print("Zava AI Code Platform (Hybrid Code-Gen Factory)", flush=True)
    print(f"  silicon: {foundry_client.SILICON}  ({foundry_client.CHIP_LABEL})", flush=True)
    print(f"  coder role: {foundry_client.CODER_ALIAS}", flush=True)
    print(f"  small role: {foundry_client.SMALL_ALIAS}", flush=True)
    print(f"  → http://127.0.0.1:{_port}", flush=True)
    app.run(host="127.0.0.1", port=_port, debug=False, threaded=True)
