"""Mock-data fallbacks for Foundry-Foresight.

Used when:
  - Foundry Local is not ready (the NPU service didn't discover, the model
    didn't load, or the chat call errored), or
  - the caller passes `mock=1` / `mock=true` to force a deterministic demo.

Each helper takes the same live inputs the LLM would have seen (machine
metadata + latest readings + computed health) and returns the same payload
shape the route normally returns — so the UI cannot tell the difference.

The text is hand-written from real predictive-maintenance scenarios so the
demo lands credibly even when the NPU is cold.
"""
from __future__ import annotations

import random
import uuid
from datetime import datetime, timezone

# ── Per-machine analysis blurbs ────────────────────────────────────────────
# Three flavors per machine, indexed by severity band — picked from the live
# health score so the mock visibly reacts to the simulated degradation.

_MACHINE_ANALYSIS: dict[str, dict[str, list[str]]] = {
    "cnc-mill-01": {
        "healthy": [
            "• All four channels within nominal window — spindle thermal "
            "trend flat over last 5 reads.",
            "• Vibration RMS holding at low end of spec; tool wear pattern "
            "consistent with budgeted life.",
            "• Power draw tracking commanded feed/speed — no parasitic load "
            "from bearing friction.",
            "• Risk: **LOW** — no action required this shift.",
            "• Next inspection: routine tool-life check at end of run.",
        ],
        "watch": [
            "• Spindle temperature creeping 3–5 °C above 24 h baseline — "
            "watch coolant flow at the manifold.",
            "• Vibration trending up but still inside band; suggests early "
            "tool wear or minor imbalance.",
            "• Power draw spiking briefly on rapid moves — likely Z-axis "
            "ballscrew preload drifting.",
            "• Risk: **MEDIUM** — schedule a 15-min inspection at next "
            "tool change.",
            "• Capture a spindle-runout reading before the next op.",
        ],
        "critical": [
            "• Vibration **above 1.8 mm/s** with rising slope — bearing "
            "race spalling is the leading hypothesis.",
            "• Spindle temp rise correlates with vibration — frictional "
            "heating, not coolant loss.",
            "• Power draw oscillation suggests the spindle motor is "
            "fighting load asymmetry.",
            "• Risk: **CRITICAL** — stop on next part complete; do not "
            "start a new toolpath.",
            "• Replace front spindle bearing pack; inspect tool holder "
            "taper for fretting before re-cut.",
        ],
    },
    "hyd-press-01": {
        "healthy": [
            "• Pressure curve clean and repeatable cycle-to-cycle.",
            "• Oil temperature ~5 °C above ambient, well inside the "
            "thermal window.",
            "• Oil level steady — no creep, no aeration in the sight glass.",
            "• Risk: **LOW** — no maintenance action this shift.",
            "• Continue scheduled fluid sample at 10k-cycle interval.",
        ],
        "watch": [
            "• Oil temperature trending up ~6 °C across the last 30 min — "
            "check the heat exchanger fan and inlet screen.",
            "• Pressure peak shows a small overshoot on the down-stroke — "
            "relief valve seat may be wearing.",
            "• Oil level dropped 1.5 % since last fill — confirm no rod "
            "seal weep at the lower gland.",
            "• Risk: **MEDIUM** — work order recommended this shift.",
            "• Plan: pull a fluid sample for varnish/water content.",
        ],
        "critical": [
            "• Oil temp >68 °C with continued rise — thermal cutout is "
            "imminent.",
            "• Pressure regulation degraded: peaks unstable, dwell pressure "
            "decaying mid-cycle. Likely **internal leak** past the main "
            "spool.",
            "• Oil level decline of >5 % consistent with rod-seal failure.",
            "• Risk: **CRITICAL** — take the press out of service before "
            "next cycle.",
            "• Replace main spool seals, top up oil, re-run pressure-decay "
            "test before returning to production.",
        ],
    },
    "robot-arm-01": {
        "healthy": [
            "• Motor temperatures stable across all 6 joints.",
            "• Joint torque envelope matches teach pendant baseline.",
            "• Cycle time inside ±0.2 s of nominal — path planner happy.",
            "• Error rate at floor — zero correction packets this hour.",
            "• Risk: **LOW** — no action.",
        ],
        "watch": [
            "• Motor temp at J3 climbing — common precursor to harmonic "
            "drive grease starvation.",
            "• Joint torque on J3 trending up; effort cost rising 8 % "
            "for the same payload.",
            "• Cycle time drifted +0.4 s; controller is sneaking in "
            "extra blend time.",
            "• Risk: **MEDIUM** — schedule a J3 grease service.",
            "• If unaddressed within 200 cycles, expect a controller-fault "
            "amber alarm.",
        ],
        "critical": [
            "• J3 motor temp + torque combo indicates **harmonic-drive "
            "lubrication failure** in progress.",
            "• Error rate above 1.5 % — controller is masking position "
            "errors with re-tries.",
            "• Cycle-time variance broadening; next failure mode is a "
            "tracking error E-stop.",
            "• Risk: **CRITICAL** — pull the arm before end of shift.",
            "• Replace J3 harmonic drive; verify gearbox grease lot and "
            "torque the output bolts to spec.",
        ],
    },
    "conveyor-01": {
        "healthy": [
            "• Belt speed steady, tension dead-center in spec.",
            "• Motor current within nominal band — no slip.",
            "• Alignment offset <0.5 mm — tracking is good.",
            "• Risk: **LOW** — no maintenance this shift.",
            "• Next belt inspection at scheduled 500-hour mark.",
        ],
        "watch": [
            "• Alignment offset drifting toward 2 mm — head pulley likely "
            "stepping out of square.",
            "• Motor current up modestly — suggests belt fines build-up at "
            "the take-up.",
            "• Tension within band but cycling more than baseline.",
            "• Risk: **MEDIUM** — flag for next planned downtime.",
            "• Plan: clean take-up, re-square head pulley, re-tension.",
        ],
        "critical": [
            "• Alignment offset >2.7 mm — belt is rubbing the frame; "
            "expect carcass damage if not stopped.",
            "• Motor current spike pattern consistent with intermittent "
            "stall — bearing seizure possible.",
            "• Tension dropping under load — splice may be opening.",
            "• Risk: **CRITICAL** — stop the line; do not restart.",
            "• Inspect splice, re-track belt, replace head-pulley bearing "
            "before returning to service.",
        ],
    },
}


def _band(health: float) -> str:
    if health >= 80:
        return "healthy"
    if health >= 60:
        return "watch"
    return "critical"


def _risk_from(health: float) -> str:
    if health < 40:
        return "critical"
    if health < 60:
        return "high"
    if health < 80:
        return "medium"
    return "low"


# ── Per-route mock generators ──────────────────────────────────────────────

def mock_analyze(machine_id: str, machine_name: str, health: float,
                 readings: dict[str, float]) -> dict:
    """Return the same payload shape as /api/machine/<id>/analyze."""
    band = _band(health)
    bullets = _MACHINE_ANALYSIS.get(machine_id, {}).get(band) or [
        "• Sensor data inside nominal envelope.",
        "• Risk: **LOW** — no action required.",
    ]
    analysis = "\n".join(bullets)
    return {
        "machine_id": machine_id,
        "machine_name": machine_name,
        "health_score": health,
        "sections": [
            {"heading": "Health Score", "content": f"{health}%"},
            {"heading": "NPU Analysis (mock fallback)", "content": analysis},
        ],
        "analyzed_at": datetime.now(timezone.utc).isoformat(),
        "mock": True,
    }


_PRIORITY_WINDOWS = {
    "critical": "≤ 8 hours",
    "high":     "24–48 hours",
    "medium":   "this week",
    "low":      "next planned window",
}


def mock_predict(machine_summaries: list[dict]) -> dict:
    """Return the same payload shape as /api/predict.

    `machine_summaries` is a list of dicts:
       { id, name, health, readings: { sensor: value, ... } }
    """
    rows = []
    for m in machine_summaries:
        rstr = ", ".join(f"{k}={v}" for k, v in m["readings"].items())
        rows.append(f"- {m['name']} (health {m['health']}): {rstr}")
    fleet_status = "\n".join(rows) if rows else "(no machines reporting yet)"

    # Prioritized maintenance schedule.
    schedule_lines: list[str] = []
    by_priority = sorted(
        machine_summaries,
        key=lambda m: m["health"],
    )
    for m in by_priority:
        pri = _risk_from(m["health"])
        window = _PRIORITY_WINDOWS[pri]
        recipe = _MOCK_ACTIONS.get(m["id"], {}).get(pri,
                  "Inspect during next planned window.")
        schedule_lines.append(
            f"**{m['name']}** — priority **{pri.upper()}**, predicted "
            f"failure window: {window}.\n"
            f"  Recommended action: {recipe}"
        )

    return {
        "sections": [
            {"heading": f"Fleet Status ({len(machine_summaries)} machines)",
             "content": fleet_status},
            {"heading": "Maintenance Predictions (mock fallback)",
             "content": "\n\n".join(schedule_lines)},
        ],
        "machine_count": len(machine_summaries),
        "predicted_at": datetime.now(timezone.utc).isoformat(),
        "mock": True,
    }


_MOCK_ACTIONS = {
    "cnc-mill-01": {
        "critical": "Stop on next part; replace front spindle bearing pack and "
                    "inspect tool taper for fretting before re-cut.",
        "high":     "Schedule a spindle-runout check and grease service in the "
                    "next 24 h.",
        "medium":   "Inspect coolant manifold flow and verify Z-axis ballscrew "
                    "preload this week.",
        "low":      "Continue routine tool-life monitoring.",
    },
    "hyd-press-01": {
        "critical": "Take out of service; replace main spool seals and run a "
                    "pressure-decay test before return.",
        "high":     "Pull a fluid sample for varnish/water content within 24 h "
                    "and verify relief-valve seat.",
        "medium":   "Clean heat-exchanger inlet screen and confirm no rod-seal "
                    "weep this week.",
        "low":      "Routine fluid sample at next 10k-cycle interval.",
    },
    "robot-arm-01": {
        "critical": "Pull the arm before end of shift; replace J3 harmonic "
                    "drive and verify output torque-to-spec.",
        "high":     "Schedule J3 grease service in the next 24 h; review the "
                    "controller error log for masked tracking errors.",
        "medium":   "Plan a J3 grease service at next planned downtime.",
        "low":      "Continue scheduled lube interval.",
    },
    "conveyor-01": {
        "critical": "Stop the line; inspect splice, re-track belt, replace "
                    "head-pulley bearing before restart.",
        "high":     "Clean take-up, re-square head pulley, re-tension within "
                    "24 h.",
        "medium":   "Flag for next planned downtime — clean and re-track.",
        "low":      "Routine inspection at 500-hour mark.",
    },
}


# Title + description templates for work-order generation.
_WO_TEMPLATES = {
    "cnc-mill-01": {
        "critical": ("CRITICAL: CNC mill spindle bearing failure imminent",
                     "Vibration RMS has crossed 1.8 mm/s with a rising slope and "
                     "is correlated with a spindle thermal rise — front bearing "
                     "race spalling is the leading hypothesis. Stop on next part "
                     "complete. Replace the front spindle bearing pack, inspect "
                     "the tool holder taper for fretting, and re-verify runout "
                     "before resuming production."),
        "high":     ("HIGH: CNC mill — schedule spindle service this shift",
                     "Spindle vibration is trending above its 24-hour baseline "
                     "and coolant-line temperature is creeping up. Perform a "
                     "15-minute inspection at the next tool change: check "
                     "coolant flow at the manifold, capture a spindle-runout "
                     "reading, and tighten the toolholder retention bolts."),
        "medium":   ("MEDIUM: CNC mill — coolant manifold inspection",
                     "Spindle temperature trending 3–5 °C above baseline with "
                     "minor vibration drift. Verify coolant flow at the "
                     "manifold; clean the inlet screen; check Z-axis ballscrew "
                     "preload before next program run."),
    },
    "hyd-press-01": {
        "critical": ("CRITICAL: Hydraulic press — internal leak / seal failure",
                     "Oil temperature >68 °C and rising, dwell pressure decay "
                     "mid-cycle, and >5 % oil loss together indicate an "
                     "internal leak past the main spool plus rod-seal failure. "
                     "Take the press out of service before the next cycle. "
                     "Replace main spool seals, top up the reservoir, and run a "
                     "pressure-decay test before returning to production."),
        "high":     ("HIGH: Hydraulic press — pull a fluid sample today",
                     "Pressure peak shows small overshoot on the down-stroke "
                     "and oil temperature is climbing. Pull a fluid sample for "
                     "varnish/water content within 24 hours and verify the "
                     "relief-valve seat condition."),
        "medium":   ("MEDIUM: Hydraulic press — heat exchanger cleaning",
                     "Oil temperature trending up ~6 °C across the last 30 min. "
                     "Inspect the heat-exchanger fan and clean the inlet "
                     "screen this week. Confirm no rod-seal weep at the lower "
                     "gland."),
    },
    "robot-arm-01": {
        "critical": ("CRITICAL: Robot arm — J3 harmonic-drive lubrication failure",
                     "J3 motor temperature and torque combination indicate a "
                     "harmonic-drive lubrication failure in progress; error "
                     "rate above 1.5 % is masking position errors with retries. "
                     "Pull the arm before end of shift. Replace the J3 "
                     "harmonic drive, verify the gearbox grease lot, and torque "
                     "the output bolts to spec."),
        "high":     ("HIGH: Robot arm — J3 grease service in next 24 h",
                     "J3 motor temperature and joint torque are climbing on "
                     "the same payload — early grease starvation. Schedule a "
                     "J3 grease service and review the controller error log "
                     "for masked tracking errors before next production run."),
        "medium":   ("MEDIUM: Robot arm — plan J3 grease service",
                     "Subtle uptick in J3 motor temperature and a small "
                     "cycle-time drift. Plan a J3 grease service at the next "
                     "planned downtime; no immediate action required."),
    },
    "conveyor-01": {
        "critical": ("CRITICAL: Conveyor — belt mistracking, possible splice failure",
                     "Alignment offset >2.7 mm and intermittent motor-current "
                     "stalls indicate the belt is rubbing the frame and the "
                     "splice may be opening. Stop the line; do not restart. "
                     "Inspect the splice, re-track the belt, and replace the "
                     "head-pulley bearing before returning to service."),
        "high":     ("HIGH: Conveyor — clean take-up and re-tension",
                     "Alignment drift and elevated motor current suggest fines "
                     "build-up at the take-up and a head-pulley out of square. "
                     "Clean the take-up, re-square the head pulley, and "
                     "re-tension within 24 hours."),
        "medium":   ("MEDIUM: Conveyor — re-track at next planned downtime",
                     "Alignment offset drifting toward 2 mm. Flag for the next "
                     "planned downtime: clean the take-up area and re-track "
                     "the belt; verify tension after."),
    },
}


def mock_workorder(machine_id: str, machine_name: str, health: float,
                   readings: dict[str, float]) -> dict | None:
    """Return a work-order dict matching the live shape, or None if the
    machine is healthy enough to skip.
    """
    pri = _risk_from(health)
    if pri == "low":
        return None
    tmpl = _WO_TEMPLATES.get(machine_id, {}).get(pri)
    if tmpl is None:
        title = f"Maintenance required: {machine_name}"
        desc = (f"Health is {health}% ({pri}). Latest readings: "
                + ", ".join(f"{k}={v}" for k, v in readings.items()))
    else:
        title, desc = tmpl
    return {
        "id": str(uuid.uuid4())[:8],
        "machine_id": machine_id,
        "machine_name": machine_name,
        "priority": pri,
        "title": title,
        "description": desc,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "open",
        "mock": True,
    }


# ── Analytics fallback ─────────────────────────────────────────────────────
# Compact "rolled-up" analytics the UI can show when the LLM rollup fails.

def mock_analytics(machine_summaries: list[dict]) -> dict:
    """Aggregate KPIs computed purely from the live readings — no LLM."""
    if not machine_summaries:
        return {"sections": [], "mock": True}
    healths = [m["health"] for m in machine_summaries]
    fleet_avg = round(sum(healths) / len(healths), 1)
    critical = [m for m in machine_summaries if m["health"] < 40]
    high     = [m for m in machine_summaries if 40 <= m["health"] < 60]
    medium   = [m for m in machine_summaries if 60 <= m["health"] < 80]
    healthy  = [m for m in machine_summaries if m["health"] >= 80]
    weakest  = min(machine_summaries, key=lambda m: m["health"])

    breakdown = (
        f"Critical  ({len(critical)}): " + (", ".join(m['name'] for m in critical) or "—") + "\n"
        f"High      ({len(high)}): "     + (", ".join(m['name'] for m in high) or "—") + "\n"
        f"Medium    ({len(medium)}): "   + (", ".join(m['name'] for m in medium) or "—") + "\n"
        f"Healthy   ({len(healthy)}): "  + (", ".join(m['name'] for m in healthy) or "—")
    )
    return {
        "sections": [
            {"heading": "Fleet Health (rollup)",
             "content": f"Average health: **{fleet_avg}%** across "
                        f"{len(machine_summaries)} machines."},
            {"heading": "Risk Distribution", "content": breakdown},
            {"heading": "Weakest Link",
             "content": f"**{weakest['name']}** at {weakest['health']}% — "
                        f"address first."},
        ],
        "fleet_avg_health": fleet_avg,
        "buckets": {
            "critical": len(critical),
            "high":     len(high),
            "medium":   len(medium),
            "healthy":  len(healthy),
        },
        "weakest": {"id": weakest["id"], "name": weakest["name"],
                    "health": weakest["health"]},
        "predicted_at": datetime.now(timezone.utc).isoformat(),
        "mock": True,
    }
