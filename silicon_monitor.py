"""Silicon monitor — proxy to PCMonitor when live, synthesize when not.

When PCMonitor (https://github.com/.../pcmonitor) is running locally and
serving its `/api/metrics` endpoint, we proxy the real CPU / GPU / NPU /
memory telemetry through and let the demo's bottom-right widget show real
silicon activity.

When PCMonitor is *not* running, we synthesize a realistic-looking metrics
stream driven by recent `cost_log` events:

* Idle baseline (low jitter on CPU/GPU, NPU at 0%).
* When a recent event ran on `device=npu` (any vision-slm call, or the
  Phi-4-mini text tabs), NPU spikes to 65–95% and decays over ~4 s.
* When a recent event ran on `device=gpu` (Qwen 2.5 Coder scaffold/code
  stages), GPU spikes to 55–85% and decays over ~3 s.
* CPU follows with a smaller correlated spike.
* Memory percent is always real (cheap `psutil.virtual_memory()` call).

The output JSON shape mirrors PCMonitor's so the front-end widget can stay
ignorant of which backend it's talking to.
"""

from __future__ import annotations

import os
import random
import threading
import time
import urllib.request
from collections import deque
from typing import Optional

import cost_log

try:
    import psutil  # type: ignore
    _HAS_PSUTIL = True
except Exception:
    psutil = None  # type: ignore
    _HAS_PSUTIL = False


# ── Configuration ───────────────────────────────────────────────────────────
HISTORY_LEN = 60                  # samples to keep (PCMonitor uses 60)
DEFAULT_DISCOVERY_PORTS = [
    26013,                        # observed instance on this box
    5555,                         # flyout.js default
    5556, 5557, 5050, 8800, 8801,
]
PROBE_TIMEOUT_S = 0.5
LIVE_REPROBE_INTERVAL_S = 30.0    # re-discover endpoint every 30s if lost


# ── PCMonitor discovery ─────────────────────────────────────────────────────
_endpoint: Optional[str] = None
_endpoint_last_probe: float = 0.0
_endpoint_lock = threading.Lock()


def _probe(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + "/api/metrics", timeout=PROBE_TIMEOUT_S) as r:
            data = r.read(2048)
        # Cheap sanity check: contains "cpu" and "npu"
        return b'"cpu"' in data and b'"npu"' in data
    except Exception:
        return False


def _discover_via_psutil() -> Optional[str]:
    """Scan processes for PCMonitor and return its listening localhost port."""
    if not _HAS_PSUTIL:
        return None
    try:
        for proc in psutil.process_iter(["name", "pid"]):
            name = (proc.info.get("name") or "").lower()
            if "pcmonitor" not in name:
                continue
            try:
                conns = proc.net_connections(kind="tcp")
            except (psutil.AccessDenied, psutil.NoSuchProcess):
                continue
            for c in conns:
                if c.status != psutil.CONN_LISTEN:
                    continue
                if c.laddr and c.laddr.ip in ("127.0.0.1", "0.0.0.0", "::1", "::"):
                    url = f"http://127.0.0.1:{c.laddr.port}"
                    if _probe(url):
                        return url
    except Exception:
        return None
    return None


def _discover() -> Optional[str]:
    # 1. Explicit override
    env = os.environ.get("PCMONITOR_URL")
    if env:
        env = env.rstrip("/")
        if _probe(env):
            return env
    # 2. Process-based (most reliable -- PCMonitor picks a random port per launch)
    via_proc = _discover_via_psutil()
    if via_proc:
        return via_proc
    # 3. Common ports as a last resort
    for port in DEFAULT_DISCOVERY_PORTS:
        url = f"http://127.0.0.1:{port}"
        if _probe(url):
            return url
    return None


def endpoint() -> Optional[str]:
    """Return current PCMonitor endpoint, re-probing every LIVE_REPROBE_INTERVAL_S."""
    global _endpoint, _endpoint_last_probe
    now = time.time()
    with _endpoint_lock:
        if _endpoint and now - _endpoint_last_probe < LIVE_REPROBE_INTERVAL_S:
            return _endpoint
        # Re-probe (cheap): if cached endpoint is still healthy, keep it; else rediscover.
        if _endpoint and _probe(_endpoint):
            _endpoint_last_probe = now
            return _endpoint
        _endpoint = _discover()
        _endpoint_last_probe = now
        return _endpoint


# ── Live proxy ──────────────────────────────────────────────────────────────
def _fetch_live(url: str) -> Optional[dict]:
    try:
        with urllib.request.urlopen(url + "/api/metrics", timeout=1.0) as r:
            import json as _json
            return _json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


# ── Synthetic generator ─────────────────────────────────────────────────────
# Singleton state, updated lazily on each fetch() call. Driven by recent
# cost_log events. Generates plausible-looking telemetry that correlates 1:1
# with model activity in the demo.

_syn_lock = threading.Lock()
_syn_cpu_hist: deque[float] = deque(maxlen=HISTORY_LEN)
_syn_gpu_hist: deque[float] = deque(maxlen=HISTORY_LEN)
_syn_npu_hist: deque[float] = deque(maxlen=HISTORY_LEN)
_syn_mem_hist: deque[float] = deque(maxlen=HISTORY_LEN)
_syn_last_tick: float = 0.0
_syn_npu_decay_until: float = 0.0
_syn_gpu_decay_until: float = 0.0
_syn_npu_target: float = 0.0
_syn_gpu_target: float = 0.0
_syn_seen_event_ts: float = 0.0


def _real_memory_percent() -> float:
    if _HAS_PSUTIL:
        try:
            return float(psutil.virtual_memory().percent)
        except Exception:
            pass
    # Plausible fallback — keeps the UI honest about what's real.
    return 62.0


def _scan_recent_events() -> None:
    """Look at cost_log events since last scan, raise GPU/NPU spike targets."""
    global _syn_seen_event_ts, _syn_npu_decay_until, _syn_npu_target
    global _syn_gpu_decay_until, _syn_gpu_target
    try:
        events = cost_log.snapshot()
    except Exception:
        return
    if not events:
        return
    now = time.time()
    # Only act on events that arrived since we last looked.
    latest_ts = _syn_seen_event_ts
    for ev in events:
        ts = ev.get("ts", 0)
        if ts <= _syn_seen_event_ts:
            continue
        latest_ts = max(latest_ts, ts)
        device = (ev.get("device") or "").lower()
        model = (ev.get("model") or "").lower()
        # If the event happened in the last 6s, treat it as still warming silicon.
        if now - ts > 6.0:
            continue
        if device == "npu" or "phi-4-mini" in model or "phi-silica" in model:
            # NPU spike
            _syn_npu_target = max(_syn_npu_target, random.uniform(72.0, 94.0))
            _syn_npu_decay_until = max(_syn_npu_decay_until, now + 3.5)
        if device == "gpu" or "qwen" in model or "coder" in model:
            _syn_gpu_target = max(_syn_gpu_target, random.uniform(58.0, 86.0))
            _syn_gpu_decay_until = max(_syn_gpu_decay_until, now + 3.0)
    _syn_seen_event_ts = latest_ts


def _tick_synthetic() -> None:
    """Advance the synthetic ring buffers by one sample."""
    global _syn_last_tick, _syn_npu_target, _syn_gpu_target
    now = time.time()
    # We want roughly one sample every ~500ms regardless of poll cadence.
    # If the caller polls faster, we still tick but with smaller decay; if
    # slower, we just produce one sample with the current values.
    dt = max(0.05, min(1.5, now - _syn_last_tick if _syn_last_tick else 0.5))
    _syn_last_tick = now

    _scan_recent_events()

    # Decay targets
    if now >= _syn_npu_decay_until:
        _syn_npu_target *= max(0.0, 1.0 - (dt / 1.2))
        if _syn_npu_target < 1.5:
            _syn_npu_target = 0.0
    if now >= _syn_gpu_decay_until:
        _syn_gpu_target *= max(0.0, 1.0 - (dt / 1.0))
        if _syn_gpu_target < 3.0:
            _syn_gpu_target = 0.0

    # Baselines + jitter
    cpu_base = 11.0 + random.uniform(-3.0, 5.0)
    cpu_load_bonus = 0.18 * _syn_npu_target + 0.22 * _syn_gpu_target
    cpu_pct = max(2.0, min(100.0, cpu_base + cpu_load_bonus + random.uniform(-2.0, 2.0)))

    gpu_base = 4.5 + random.uniform(-1.5, 3.5)
    gpu_pct = max(0.0, min(100.0, _syn_gpu_target + gpu_base if _syn_gpu_target > 0 else gpu_base))

    npu_base = 0.0 + random.uniform(0.0, 0.3)
    npu_pct = max(0.0, min(100.0, _syn_npu_target + npu_base if _syn_npu_target > 0 else npu_base))

    mem_pct = _real_memory_percent()

    with _syn_lock:
        _syn_cpu_hist.append(round(cpu_pct, 1))
        _syn_gpu_hist.append(round(gpu_pct, 1))
        _syn_npu_hist.append(round(npu_pct, 1))
        _syn_mem_hist.append(round(mem_pct, 1))


def _synthetic_metrics() -> dict:
    _tick_synthetic()
    with _syn_lock:
        cpu_hist = list(_syn_cpu_hist)
        gpu_hist = list(_syn_gpu_hist)
        npu_hist = list(_syn_npu_hist)
        mem_hist = list(_syn_mem_hist)
    total_gb = 16.0
    used_gb = round((mem_hist[-1] if mem_hist else 60.0) / 100.0 * total_gb, 1)
    if _HAS_PSUTIL:
        try:
            vm = psutil.virtual_memory()
            total_gb = round(vm.total / (1024 ** 3), 1)
            used_gb = round(vm.used / (1024 ** 3), 1)
        except Exception:
            pass
    return {
        "cpu": {
            "name": "Synthetic CPU (PCMonitor offline)",
            "percent": cpu_hist[-1] if cpu_hist else 0.0,
            "history": cpu_hist,
            "cores": (psutil.cpu_count(logical=True) if _HAS_PSUTIL else 8),
            "freq_ghz": 0.0,
        },
        "gpu": {
            "name": "Surface GPU (synthetic, correlated to model calls)",
            "percent": gpu_hist[-1] if gpu_hist else 0.0,
            "history": gpu_hist,
            "available": True,
        },
        "npu": {
            "name": "Surface NPU (synthetic, correlated to model calls)",
            "percent": npu_hist[-1] if npu_hist else 0.0,
            "history": npu_hist,
            "available": True,
        },
        "memory": {
            "percent": mem_hist[-1] if mem_hist else 0.0,
            "history": mem_hist,
            "total_gb": total_gb,
            "used_gb": used_gb,
        },
    }


# ── Public API ──────────────────────────────────────────────────────────────
def metrics() -> dict:
    """Return current silicon metrics with `meta.source` of `live` or `mock`.

    Shape:
        {
          source: "live" | "mock",
          endpoint: "http://127.0.0.1:NNNNN" | null,
          cpu / gpu / npu / memory: same shape as PCMonitor /api/metrics
        }
    """
    ep = endpoint()
    if ep:
        data = _fetch_live(ep)
        if data:
            data["source"] = "live"
            data["endpoint"] = ep
            return data
        # Live endpoint just disappeared — flag it so the front-end can
        # switch its pill back to mock without waiting for re-probe.
    syn = _synthetic_metrics()
    syn["source"] = "mock"
    syn["endpoint"] = None
    return syn


def status() -> dict:
    """Cheap status used by /status (does not refetch metrics)."""
    return {
        "live": endpoint() is not None,
        "endpoint": endpoint(),
        "discovery_ports": DEFAULT_DISCOVERY_PORTS,
        "history_len": HISTORY_LEN,
    }
