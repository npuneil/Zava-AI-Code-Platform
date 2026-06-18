"""Sensor simulation for the Connected Factory demo.

Background thread emits one set of readings per machine every 3 seconds,
with slow degradation and occasional anomaly spikes — the same recipe as
Foundry-Foresight, ported in so the showcase has a single launchable app.
"""
from __future__ import annotations

import random
import threading
import time
from datetime import datetime, timezone
from typing import Optional


# ── Machine catalog ────────────────────────────────────────────────────────
MACHINES: dict[str, dict] = {
    "cnc-mill-01": {
        "id": "cnc-mill-01",
        "name": "CNC Milling Machine",
        "type": "cnc_mill",
        "location": "Bay A · Machining Center",
        "icon": "⚙️",
        "sensors": {
            "spindle_temp":  {"unit": "°C",   "min": 35.0,  "max": 65.0},
            "vibration":     {"unit": "mm/s", "min": 0.1,   "max": 2.0},
            "rpm":           {"unit": "RPM",  "min": 8000,  "max": 12000},
            "power_draw":    {"unit": "kW",   "min": 3.0,   "max": 7.5},
        },
        "degradation_factor": 0.0,
    },
    "hyd-press-01": {
        "id": "hyd-press-01",
        "name": "Hydraulic Press",
        "type": "hydraulic_press",
        "location": "Bay B · Forming Area",
        "icon": "🛢️",
        "sensors": {
            "pressure_psi":  {"unit": "PSI",  "min": 1500,  "max": 3000},
            "oil_temp":      {"unit": "°C",   "min": 40.0,  "max": 70.0},
            "cycle_count":   {"unit": "cycles","min": 0,    "max": 999999},
            "oil_level_pct": {"unit": "%",    "min": 70.0,  "max": 100.0},
        },
        "degradation_factor": 0.0,
    },
    "robot-arm-01": {
        "id": "robot-arm-01",
        "name": "Assembly Robot Arm",
        "type": "robot_arm",
        "location": "Bay C · Assembly Line",
        "icon": "🤖",
        "sensors": {
            "motor_temp":     {"unit": "°C",  "min": 30.0,  "max": 55.0},
            "joint_torque":   {"unit": "Nm",  "min": 10.0,  "max": 50.0},
            "cycle_time_sec": {"unit": "s",   "min": 4.0,   "max": 8.0},
            "error_rate":     {"unit": "%",   "min": 0.0,   "max": 2.0},
        },
        "degradation_factor": 0.0,
    },
    "conveyor-01": {
        "id": "conveyor-01",
        "name": "Conveyor System",
        "type": "conveyor",
        "location": "Bay D · Material Handling",
        "icon": "🚚",
        "sensors": {
            "belt_speed":       {"unit": "m/s", "min": 0.5,  "max": 2.0},
            "tension":          {"unit": "N",   "min": 100,  "max": 300},
            "motor_current":    {"unit": "A",   "min": 5.0,  "max": 15.0},
            "alignment_offset": {"unit": "mm",  "min": 0.0,  "max": 3.0},
        },
        "degradation_factor": 0.0,
    },
}

# Per-machine recent history (capped) and a shared cycle accumulator.
sensor_history: dict[str, list[dict]] = {mid: [] for mid in MACHINES}
_cycle_count_accumulator: int = 0

_state_lock = threading.Lock()
_started = False
_stop = threading.Event()


# ── Health scoring ─────────────────────────────────────────────────────────
def _calculate_health(machine_id: str, readings: dict[str, float]) -> float:
    machine = MACHINES[machine_id]
    penalty = 0.0
    for sensor_name, value in readings.items():
        spec = machine["sensors"].get(sensor_name)
        if spec is None or sensor_name == "cycle_count":
            continue
        lo, hi = spec["min"], spec["max"]
        span = hi - lo if hi != lo else 1.0
        if value < lo:
            penalty += ((lo - value) / span) ** 2 * 100
        elif value > hi:
            penalty += ((value - hi) / span) ** 2 * 100
    return round(max(0.0, min(100.0, 100.0 - penalty)), 1)


# ── Reading generator ──────────────────────────────────────────────────────
def _generate_reading(machine_id: str) -> dict:
    global _cycle_count_accumulator
    machine = MACHINES[machine_id]
    degradation = machine["degradation_factor"]
    readings: dict[str, float] = {}

    for sensor_name, spec in machine["sensors"].items():
        if sensor_name == "cycle_count":
            _cycle_count_accumulator += random.randint(1, 5)
            readings[sensor_name] = _cycle_count_accumulator
            continue
        lo, hi = spec["min"], spec["max"]
        span = hi - lo
        mid = (lo + hi) / 2.0
        noise = random.gauss(0, span * 0.08)
        drift = degradation * span * 0.6
        value = mid + noise + drift
        if random.random() < 0.10:
            value += random.choice([-1, 1]) * span * random.uniform(0.3, 0.7)
        readings[sensor_name] = round(value, 2)

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "machine_id": machine_id,
        "readings": readings,
        "sensors": readings,
        "health_score": _calculate_health(machine_id, readings),
    }


# ── Background loop ────────────────────────────────────────────────────────
def _loop() -> None:
    while not _stop.is_set():
        with _state_lock:
            for mid in MACHINES:
                reading = _generate_reading(mid)
                history = sensor_history.setdefault(mid, [])
                history.append(reading)
                if len(history) > 50:
                    sensor_history[mid] = history[-50:]
                MACHINES[mid]["degradation_factor"] = min(
                    0.7, MACHINES[mid]["degradation_factor"] + 0.0008)
        if _stop.wait(3):
            return


def start() -> None:
    """Idempotently launch the sensor sim thread."""
    global _started
    with _state_lock:
        if _started:
            return
        _started = True
        # Pre-seed varied degradation so the floor snapshot always tells a
        # demo story (one healthy, one warning, one critical, one creeping).
        seed = {
            "cnc-mill-01":  0.38,
            "hyd-press-01": 0.55,
            "robot-arm-01": 0.20,
            "conveyor-01":  0.06,
        }
        for mid, deg in seed.items():
            if mid in MACHINES:
                MACHINES[mid]["degradation_factor"] = deg
    # Seed history immediately so first /sensors call returns data.
    with _state_lock:
        for mid in MACHINES:
            reading = _generate_reading(mid)
            sensor_history[mid].append(reading)
    threading.Thread(target=_loop, name="factory-sim", daemon=True).start()
    print("[manufacturing.sim] sensor simulator started — 3s interval", flush=True)


def snapshot() -> dict:
    """Return the most recent reading per machine + their definitions."""
    out = []
    with _state_lock:
        for mid, mdef in MACHINES.items():
            history = sensor_history.get(mid, [])
            latest = history[-1] if history else None
            out.append({
                "id": mdef["id"],
                "name": mdef["name"],
                "icon": mdef["icon"],
                "type": mdef["type"],
                "location": mdef["location"],
                "sensors": latest["readings"] if latest else {},
                "normal_ranges": {
                    k: [v["min"], v["max"], v["unit"]]
                    for k, v in mdef["sensors"].items()},
                "health_score": latest["health_score"] if latest else 100,
                "degradation_factor": round(mdef["degradation_factor"], 4),
            })
    return {"machines": out, "ts": datetime.now(timezone.utc).isoformat()}


def history_for(machine_id: str, n: int = 30) -> list[dict]:
    with _state_lock:
        h = list(sensor_history.get(machine_id, []))
    return h[-n:]


def latest_for(machine_id: str) -> Optional[dict]:
    with _state_lock:
        h = sensor_history.get(machine_id, [])
        return h[-1] if h else None


def machine_def(machine_id: str) -> Optional[dict]:
    return MACHINES.get(machine_id)
