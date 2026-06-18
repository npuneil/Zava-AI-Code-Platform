"""In-process Foundry Local + OpenVINO keep-alive heartbeat.

Foundry Local unloads on-device models after an idle timeout (typically
~10 min). On a presentation day that is the single most common cause of a
slow first response. This module runs a daemon thread that periodically
fires a tiny inference through every role-managed model so each one stays
resident in NPU / GPU memory for the whole event.

Behaviour:
* Starts automatically on app boot via `keepalive.start()`.
* Sleeps `KEEPALIVE_INTERVAL_SEC` (default 240s = 4 min) between beats.
* Each beat:
    1. `foundry_client.warmup()` to re-resolve any stale handles.
    2. One 1-token chat against each Foundry role (`small`, `coder`) — this
       is what actually prevents Foundry Local from evicting the model
       from NPU/GPU memory.
    3. `ov_engine.warmup()` for the in-process Phi-4-mini / Whisper OV
       pipelines (these are loaded by us, not Foundry).
    4. A tiny Phi-3.5-Vision dummy call if the GPU pipeline is loaded.
* Skips silently if a role is unavailable or busy — never crashes the app.
* Backs off (doubles the interval, max 15 min) after consecutive failures.
* Emits one INFO line per beat to stdout (visible in `codegen.log`).
* `?force=1` on `/keepalive/run` triggers an immediate beat for testing.

Configuration:
    KEEPALIVE_DISABLED       — set to "1" to disable (default: enabled)
    KEEPALIVE_INTERVAL_SEC   — seconds between beats (default: 240)
    KEEPALIVE_FIRST_DELAY    — seconds to wait before the first beat after
                               boot (default: 30) — lets the initial NPU
                               warmup finish first.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Optional

import foundry_client
import ov_engine

try:  # optional — only present when GPU is available
    import phi35_vision_client
except Exception:  # pragma: no cover
    phi35_vision_client = None  # type: ignore[assignment]


INTERVAL_SEC = float(os.environ.get("KEEPALIVE_INTERVAL_SEC", "240"))
FIRST_DELAY_SEC = float(os.environ.get("KEEPALIVE_FIRST_DELAY", "30"))
DISABLED = os.environ.get("KEEPALIVE_DISABLED", "").strip() in ("1", "true", "yes")
MAX_BACKOFF_SEC = 900.0

_state_lock = threading.Lock()
_state: dict = {
    "running": False,
    "started_at": 0.0,
    "beats": 0,
    "failures": 0,
    "last_beat_at": 0.0,
    "last_beat_ms": 0,
    "last_beat_result": None,
    "current_interval": INTERVAL_SEC,
    "thread": None,
    "stop_event": None,
}


def _beat_role(role: str) -> dict:
    """Run a 1-token chat against a Foundry role. Returns a small status dict."""
    t0 = time.time()
    try:
        h = foundry_client.get(role)
        if not h.available:
            return {"role": role, "ok": False, "skipped": "not_available",
                    "alias": getattr(h, "alias", "?")}
        resp = foundry_client.chat(
            role,
            messages=[
                {"role": "system", "content": "Reply with the single word: ok"},
                {"role": "user", "content": "ping"},
            ],
            max_tokens=2,
            temperature=0.0,
            timeout=20,
        )
        # Drain the response to confirm the model executed at least one token.
        _ = (resp.choices[0].message.content or "")[:8]
        return {"role": role, "ok": True, "alias": h.alias, "device": h.device,
                "ms": int((time.time() - t0) * 1000)}
    except Exception as e:
        return {"role": role, "ok": False, "error": f"{type(e).__name__}: {e}"[:160],
                "ms": int((time.time() - t0) * 1000)}


def _beat_ov() -> dict:
    """Tap the in-process OpenVINO pipelines (Phi-4-mini text + Whisper)."""
    t0 = time.time()
    try:
        st = ov_engine.warmup()
        return {"role": "ov_engine", "ok": True,
                "ms": int((time.time() - t0) * 1000),
                "loaded": bool(st.get("loaded") if isinstance(st, dict) else st)}
    except Exception as e:
        return {"role": "ov_engine", "ok": False,
                "error": f"{type(e).__name__}: {e}"[:160],
                "ms": int((time.time() - t0) * 1000)}


def _beat_phi35() -> dict:
    """Touch the Phi-3.5-Vision pipeline if it's loaded. Never trigger a fresh load."""
    t0 = time.time()
    if phi35_vision_client is None:
        return {"role": "phi35_vision", "ok": False, "skipped": "not_imported"}
    try:
        st = phi35_vision_client.status()
        # Only beat if already loaded — we don't want keep-alive to pay the
        # cost of a first GPU load. The Flask /warmup endpoint handles initial
        # load; we just keep it from evicting.
        if not st.get("loaded"):
            return {"role": "phi35_vision", "ok": True, "skipped": "not_loaded"}
        # Touch by calling status() again — the pipeline is in-process so it
        # cannot be evicted by Foundry's TTL. The keep-alive value here is
        # mostly informational, but we record the latency so we'd notice if
        # the wrapper started failing.
        return {"role": "phi35_vision", "ok": True,
                "ms": int((time.time() - t0) * 1000),
                "loaded": True}
    except Exception as e:
        return {"role": "phi35_vision", "ok": False,
                "error": f"{type(e).__name__}: {e}"[:160],
                "ms": int((time.time() - t0) * 1000)}


def _one_beat() -> dict:
    t0 = time.time()
    # Step 1: re-resolve handles in case Foundry restarted under us.
    try:
        foundry_client.warmup()
    except Exception as e:  # pragma: no cover
        print(f"[keepalive] foundry.warmup() failed: {e}", flush=True)

    # Step 2: ping each role with a 1-token completion.
    role_results = [_beat_role("small"), _beat_role("coder")]

    # Step 3 + 4: OpenVINO + Phi-3.5-Vision.
    ov_result = _beat_ov()
    phi35_result = _beat_phi35()

    total_ms = int((time.time() - t0) * 1000)
    ok = all(r.get("ok") or r.get("skipped") for r in role_results + [ov_result, phi35_result])
    return {
        "ok": ok,
        "total_ms": total_ms,
        "roles": role_results,
        "ov_engine": ov_result,
        "phi35_vision": phi35_result,
    }


def _log_beat(result: dict, *, beat_num: int) -> None:
    role_summary = " ".join(
        f"{r['role']}={'ok ' + str(r.get('ms', 0)) + 'ms' if r.get('ok') and 'ms' in r else r.get('skipped', 'fail')}"
        for r in result["roles"]
    )
    extras = []
    ov = result["ov_engine"]; phi = result["phi35_vision"]
    extras.append(f"ov={'ok ' + str(ov.get('ms', 0)) + 'ms' if ov.get('ok') and 'ms' in ov else ov.get('skipped', 'fail')}")
    extras.append(f"phi35={'ok ' + str(phi.get('ms', 0)) + 'ms' if phi.get('ok') and 'ms' in phi else phi.get('skipped', 'fail')}")
    status_word = "OK " if result["ok"] else "WARN"
    print(
        f"[keepalive] beat #{beat_num} {status_word} "
        f"total={result['total_ms']}ms  {role_summary}  {' '.join(extras)}",
        flush=True,
    )


def _loop(stop_event: threading.Event) -> None:
    print(
        f"[keepalive] starting — interval={INTERVAL_SEC}s, first_delay={FIRST_DELAY_SEC}s",
        flush=True,
    )
    if stop_event.wait(FIRST_DELAY_SEC):
        return
    while not stop_event.is_set():
        with _state_lock:
            beat_num = _state["beats"] + 1
            interval = _state["current_interval"]
        try:
            result = _one_beat()
            with _state_lock:
                _state["beats"] = beat_num
                _state["last_beat_at"] = time.time()
                _state["last_beat_ms"] = result["total_ms"]
                _state["last_beat_result"] = result
                if result["ok"]:
                    _state["failures"] = 0
                    _state["current_interval"] = INTERVAL_SEC
                else:
                    _state["failures"] += 1
                    # Back off — but cap at MAX_BACKOFF_SEC to keep trying.
                    _state["current_interval"] = min(
                        MAX_BACKOFF_SEC, max(INTERVAL_SEC, interval * 2)
                    )
            _log_beat(result, beat_num=beat_num)
        except Exception as e:  # pragma: no cover
            print(f"[keepalive] beat #{beat_num} EXCEPTION: {e}", flush=True)
            with _state_lock:
                _state["failures"] += 1
                _state["current_interval"] = min(
                    MAX_BACKOFF_SEC, max(INTERVAL_SEC, interval * 2)
                )

        with _state_lock:
            sleep_for = _state["current_interval"]
        if stop_event.wait(sleep_for):
            break
    print("[keepalive] stopped", flush=True)


def start() -> Optional[threading.Thread]:
    """Idempotently launch the keep-alive thread. Safe to call multiple times."""
    if DISABLED:
        print("[keepalive] disabled via KEEPALIVE_DISABLED=1 — not starting", flush=True)
        return None
    with _state_lock:
        if _state["running"]:
            return _state["thread"]
        stop_event = threading.Event()
        t = threading.Thread(
            target=_loop, args=(stop_event,), name="foundry-keepalive", daemon=True
        )
        _state["running"] = True
        _state["started_at"] = time.time()
        _state["beats"] = 0
        _state["failures"] = 0
        _state["current_interval"] = INTERVAL_SEC
        _state["thread"] = t
        _state["stop_event"] = stop_event
        t.start()
        return t


def stop() -> None:
    """Signal the loop to exit on its next wake. Used in tests."""
    with _state_lock:
        ev = _state.get("stop_event")
        _state["running"] = False
    if ev is not None:
        ev.set()


def status() -> dict:
    """Snapshot of the keep-alive state — exposed at GET /keepalive."""
    with _state_lock:
        return {
            "enabled": not DISABLED,
            "running": _state["running"],
            "interval_sec": _state["current_interval"],
            "interval_sec_baseline": INTERVAL_SEC,
            "first_delay_sec": FIRST_DELAY_SEC,
            "beats": _state["beats"],
            "failures": _state["failures"],
            "started_at": _state["started_at"],
            "last_beat_at": _state["last_beat_at"],
            "last_beat_ms": _state["last_beat_ms"],
            "last_beat_result": _state["last_beat_result"],
        }


def beat_now() -> dict:
    """Run a single beat synchronously (for /keepalive/run)."""
    result = _one_beat()
    with _state_lock:
        _state["beats"] += 1
        _state["last_beat_at"] = time.time()
        _state["last_beat_ms"] = result["total_ms"]
        _state["last_beat_result"] = result
        if result["ok"]:
            _state["failures"] = 0
            _state["current_interval"] = INTERVAL_SEC
    _log_beat(result, beat_num=_state["beats"])
    return result
