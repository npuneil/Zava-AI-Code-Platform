"""Manufacturing tab handlers — Local-AI + D365 mock layer.

Tabs in `industries.json` map onto these handlers via app.py:

  manufacturing/machine_health   → analyze a single machine
  manufacturing/fleet_outlook    → prioritize across the whole fleet
  manufacturing/work_orders      → generate a work order + push to D365 mock
  manufacturing/field_tech       → multi-turn troubleshooting co-pilot

Each handler returns the same `{output, parsed}` shape that the existing
`run_tab` plumbing already understands, so the JS render path doesn't need
any new code.

`force_mock=True` makes every handler return a deterministic, presenter-safe
fallback so the demo never breaks.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Optional

import foundry_client

from . import sim, d365
from . import foresight_mocks as fmock


# ── Tunable inference budgets (kept tight for fast UX) ─────────────────────
MAX_TOKENS_ANALYZE  = 240
MAX_TOKENS_FLEET    = 280
MAX_TOKENS_WORKORDER = 200
MAX_TOKENS_FIELDTECH = 280


def _safe_parse_json(text: str) -> Optional[dict]:
    if not text:
        return None
    cleaned = re.sub(r"```json\s*", "", text)
    cleaned = re.sub(r"```\s*", "", cleaned).strip()
    # Object form
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    # Array form — wrap into the expected envelope so callers stay consistent
    a = re.search(r"\[.*\]", cleaned, re.DOTALL)
    if a:
        try:
            arr = json.loads(a.group(0))
            if isinstance(arr, list):
                return {"ranked": arr}
        except Exception:
            pass
    return None


def _risk_band(health: float) -> str:
    if health < 40: return "critical"
    if health < 60: return "high"
    if health < 80: return "medium"
    return "low"


def _resolve_target(user_text: str) -> tuple[str, dict]:
    """Find a machine id anywhere in the user text.

    Falls back to the lowest-health machine so the demo always has something
    interesting to show even with a blank input.
    """
    text = (user_text or "").lower()
    for mid in sim.MACHINES:
        if mid in text:
            return mid, sim.machine_def(mid)
    # default — pick the most stressed asset
    snap = sim.snapshot()["machines"]
    if snap:
        worst = sorted(snap, key=lambda m: m["health_score"])[0]
        return worst["id"], sim.machine_def(worst["id"])
    return "cnc-mill-01", sim.machine_def("cnc-mill-01")


# ── 1. Machine Health (single-asset NPU analysis) ──────────────────────────
def machine_health(user_text: str, *, force_mock: bool = False) -> dict:
    target_id, mdef = _resolve_target(user_text)
    latest = sim.latest_for(target_id)
    if latest is None:
        return {"error": "sensor sim not warm yet — retry in 3s"}

    if force_mock:
        m = fmock.mock_analyze(target_id, mdef["name"],
                               latest["health_score"], latest["readings"])
        return {
            "output": _render_analyze_markdown(m, target_id, mdef, latest),
            "parsed": {"machine_id": target_id, "health": latest["health_score"],
                       "sections": m.get("sections", []), "mock": True},
            "mock": True,
        }

    h = foundry_client.get("small")
    if not h.available:
        m = fmock.mock_analyze(target_id, mdef["name"],
                               latest["health_score"], latest["readings"])
        return {
            "output": _render_analyze_markdown(m, target_id, mdef, latest),
            "parsed": {"machine_id": target_id, "health": latest["health_score"],
                       "sections": m.get("sections", []), "mock": True},
            "mock": True, "stub": True,
        }

    recent = sim.history_for(target_id, 5)
    range_ref = ", ".join(
        f"{k}: {v['min']}-{v['max']} {v['unit']}"
        for k, v in mdef["sensors"].items() if k != "cycle_count")
    rows = []
    for r in recent:
        parts = [f"{k}={v}" for k, v in r["readings"].items()]
        rows.append(f"  [{r['timestamp'][-12:-1]}] health={r['health_score']} | {', '.join(parts)}")

    sys_prompt = (
        "You are a manufacturing predictive-maintenance AI running on-device. "
        "Analyze sensor data concisely. Respond as JSON ONLY (no fences):\n"
        '{ "headline": "1-sentence summary", '
        '"risk": "low"|"medium"|"high"|"critical", '
        '"observations": ["3-5 short bullets about what the readings show"], '
        '"recommended_actions": ["2-4 short bullets, action verbs"], '
        '"confidence": "low"|"medium"|"high" }'
        "\nBe specific to the channel names provided. Do not invent readings."
    )
    user_prompt = (
        f"Machine: {mdef['name']} ({target_id})\n"
        f"Normal ranges: {range_ref}\n"
        f"Recent readings (newest last):\n" + "\n".join(rows)
    )
    try:
        resp = foundry_client.chat(
            "small",
            messages=[{"role": "system", "content": sys_prompt},
                      {"role": "user", "content": user_prompt}],
            max_tokens=MAX_TOKENS_ANALYZE,
            temperature=0.0,
            timeout=60,
        )
        raw = resp.choices[0].message.content or ""
    except Exception as e:
        m = fmock.mock_analyze(target_id, mdef["name"],
                               latest["health_score"], latest["readings"])
        return {
            "output": _render_analyze_markdown(m, target_id, mdef, latest),
            "parsed": {"machine_id": target_id, "health": latest["health_score"],
                       "sections": m.get("sections", []), "mock": True,
                       "fallback_reason": f"{type(e).__name__}: {e}"[:160]},
            "mock": True, "fallback": True,
        }

    parsed = _safe_parse_json(raw)
    if not parsed:
        # Fall back to mock but keep raw text visible.
        m = fmock.mock_analyze(target_id, mdef["name"],
                               latest["health_score"], latest["readings"])
        return {
            "output": raw.strip() or _render_analyze_markdown(m, target_id, mdef, latest),
            "parsed": {"machine_id": target_id, "health": latest["health_score"],
                       "sections": m.get("sections", []), "mock": True,
                       "fallback_reason": "json-parse failed"},
            "mock": True, "fallback": True,
        }
    parsed["machine_id"] = target_id
    parsed["machine_name"] = mdef["name"]
    parsed["health_score"] = latest["health_score"]
    parsed["readings"] = latest["readings"]
    return {
        "output": _render_parsed_analyze_markdown(parsed, mdef, latest),
        "parsed": parsed,
    }


def _render_analyze_markdown(mock_payload: dict, mid: str, mdef: dict, latest: dict) -> str:
    sections = mock_payload.get("sections", [])
    body = "\n\n".join(f"### {s['heading']}\n{s['content']}" for s in sections)
    return f"## {mdef['name']}  · health {latest['health_score']}%\n\n{body}"


def _render_parsed_analyze_markdown(p: dict, mdef: dict, latest: dict) -> str:
    obs = "\n".join(f"- {o}" for o in p.get("observations", []))
    acts = "\n".join(f"- {a}" for a in p.get("recommended_actions", []))
    return (
        f"## {mdef['name']}  · health {latest['health_score']}%\n\n"
        f"**{p.get('headline','')}**\n\n"
        f"**Risk:** {str(p.get('risk','')).upper()}  ·  "
        f"**Confidence:** {p.get('confidence','')}\n\n"
        f"### Observations\n{obs}\n\n"
        f"### Recommended actions\n{acts}\n"
    )


# ── 2. Fleet Outlook (cross-machine prioritization) ────────────────────────
def fleet_outlook(user_text: str, *, force_mock: bool = False) -> dict:
    snap = sim.snapshot()["machines"]
    summaries = [
        {"id": m["id"], "name": m["name"], "health": m["health_score"],
         "readings": m["sensors"]}
        for m in snap
    ]
    if force_mock or not foundry_client.get("small").available:
        m = fmock.mock_predict(summaries)
        return {
            "output": _render_predict_markdown(m, summaries),
            "parsed": {"machines": summaries, "sections": m.get("sections", []),
                       "mock": True},
            "mock": True,
        }

    line_strs = []
    for s in summaries:
        rs = ", ".join(f"{k}={v}" for k, v in s["readings"].items())
        line_strs.append(f"- {s['name']} (id={s['id']}, health={s['health']}): {rs}")

    sys_prompt = (
        "You are a factory maintenance scheduler AI running on-device. "
        "Given fleet health + sensor data, return JSON ONLY (no fences):\n"
        '{ "ranked": [ { "machine_id": "string", "priority": "critical|high|medium|low", '
        '"window": "string e.g. \\"24h\\", \\"this week\\"", '
        '"action": "1-sentence imperative", '
        '"reason": "1 short sentence" } ] }'
        "\nRank lowest-health first. One entry per machine."
    )
    user_prompt = "Fleet status:\n" + "\n".join(line_strs)
    try:
        resp = foundry_client.chat(
            "small",
            messages=[{"role": "system", "content": sys_prompt},
                      {"role": "user", "content": user_prompt}],
            max_tokens=MAX_TOKENS_FLEET, temperature=0.0, timeout=60,
        )
        raw = resp.choices[0].message.content or ""
    except Exception as e:
        m = fmock.mock_predict(summaries)
        return {
            "output": _render_predict_markdown(m, summaries),
            "parsed": {"machines": summaries, "sections": m.get("sections", []),
                       "mock": True, "fallback_reason": str(e)[:160]},
            "mock": True, "fallback": True,
        }
    parsed = _safe_parse_json(raw)
    if not parsed or "ranked" not in parsed:
        m = fmock.mock_predict(summaries)
        return {
            "output": raw.strip() or _render_predict_markdown(m, summaries),
            "parsed": {"machines": summaries, "sections": m.get("sections", []),
                       "mock": True, "fallback_reason": "json-parse failed"},
            "mock": True, "fallback": True,
        }
    return {
        "output": _render_ranked_markdown(parsed, summaries),
        "parsed": {**parsed, "machines": summaries},
    }


def _render_predict_markdown(mock_payload: dict, summaries: list[dict]) -> str:
    sections = mock_payload.get("sections", [])
    return "\n\n".join(f"### {s['heading']}\n{s['content']}" for s in sections)


def _render_ranked_markdown(p: dict, summaries: list[dict]) -> str:
    by_id = {s["id"]: s for s in summaries}
    body_lines = []
    for r in p.get("ranked", []):
        mid = r.get("machine_id", "")
        s = by_id.get(mid, {})
        body_lines.append(
            f"**{s.get('name','?')}** — priority **{str(r.get('priority','')).upper()}**, "
            f"window: {r.get('window','')}\n"
            f"  Action: {r.get('action','')}\n"
            f"  Why: {r.get('reason','')}"
        )
    return ("### Fleet Predictions\n\n" + "\n\n".join(body_lines)) if body_lines else ""


# ── 3. Work Orders + Dynamics 365 mock sync ────────────────────────────────
def work_orders(user_text: str, *, force_mock: bool = False) -> dict:
    target_id, mdef = _resolve_target(user_text)
    latest = sim.latest_for(target_id)
    if latest is None:
        return {"error": "sensor sim not warm yet — retry in 3s"}

    health = latest["health_score"]
    priority = _risk_band(health)

    if force_mock or not foundry_client.get("small").available:
        order = fmock.mock_workorder(target_id, mdef["name"], health, latest["readings"])
        if order is None:
            order = _stub_work_order(target_id, mdef["name"], health, latest["readings"])
        d365_sync = d365.sync_work_order(order, simulate_latency=False)
        return {
            "output": _render_workorder_markdown(order, d365_sync, mdef),
            "parsed": {"work_order": order, "d365": d365_sync, "mock": True},
            "mock": True,
        }

    readings_str = ", ".join(
        f"{k}={v}{mdef['sensors'][k]['unit']}"
        for k, v in latest["readings"].items() if k in mdef["sensors"]
    )
    sys_prompt = (
        "You are a maintenance work-order writer running on-device. "
        "Return JSON ONLY (no fences): "
        '{ "title": "1-sentence", "description": "2-3 sentences", '
        '"safety_note": "short imperative", '
        '"parts_needed": ["1-3 short item names"] }'
    )
    user_prompt = (
        f"Machine: {mdef['name']} ({target_id})\n"
        f"Health: {health}%, Priority: {priority}\n"
        f"Readings: {readings_str}\n"
        f"Site: {mdef['location']}"
    )
    try:
        resp = foundry_client.chat(
            "small",
            messages=[{"role": "system", "content": sys_prompt},
                      {"role": "user", "content": user_prompt}],
            max_tokens=MAX_TOKENS_WORKORDER, temperature=0.0, timeout=60,
        )
        raw = resp.choices[0].message.content or ""
    except Exception as e:
        order = fmock.mock_workorder(target_id, mdef["name"], health, latest["readings"]) \
                or _stub_work_order(target_id, mdef["name"], health, latest["readings"])
        d365_sync = d365.sync_work_order(order, simulate_latency=False)
        return {
            "output": _render_workorder_markdown(order, d365_sync, mdef),
            "parsed": {"work_order": order, "d365": d365_sync, "mock": True,
                       "fallback_reason": str(e)[:160]},
            "mock": True, "fallback": True,
        }
    parsed = _safe_parse_json(raw)
    if not parsed or "title" not in parsed:
        order = fmock.mock_workorder(target_id, mdef["name"], health, latest["readings"]) \
                or _stub_work_order(target_id, mdef["name"], health, latest["readings"])
    else:
        order = {
            "id": str(uuid.uuid4())[:8],
            "machine_id": target_id,
            "machine_name": mdef["name"],
            "priority": priority,
            "title": parsed.get("title", f"Maintenance required: {mdef['name']}"),
            "description": parsed.get("description", "")[:1200],
            "safety_note": parsed.get("safety_note", ""),
            "parts_needed": parsed.get("parts_needed", []),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "open",
            "health_at_creation": health,
            "readings_at_creation": latest["readings"],
        }
    d365_sync = d365.sync_work_order(order, simulate_latency=False)
    return {
        "output": _render_workorder_markdown(order, d365_sync, mdef),
        "parsed": {"work_order": order, "d365": d365_sync},
    }


def _stub_work_order(mid: str, name: str, health: float, readings: dict) -> dict:
    return {
        "id": str(uuid.uuid4())[:8],
        "machine_id": mid,
        "machine_name": name,
        "priority": _risk_band(health),
        "title": f"Inspect {name} — health {health}% trending down",
        "description": (
            f"{name} is currently reporting {health}% health. Latest readings: " +
            ", ".join(f"{k}={v}" for k, v in readings.items()) + ". "
            "Walk-down and verify sensor integrity before raising parts request."),
        "safety_note": "Follow site LOTO procedure before opening any enclosure.",
        "parts_needed": [],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "open",
        "health_at_creation": health,
        "readings_at_creation": readings,
    }


def _render_workorder_markdown(order: dict, d365_sync: dict, mdef: dict) -> str:
    parts = order.get("parts_needed") or []
    parts_md = "\n".join(f"- {p}" for p in parts) if parts else "_(none specified)_"
    steps = d365_sync.get("steps", [])
    step_md = "\n".join(
        f"- ✓ {s['name']} — {s['ms']}ms" +
        (f"  (id: `{s['id']}`)" if s.get("id") else "")
        for s in steps)
    cust = d365_sync.get("customer") or {}
    return (
        f"## Work Order  ·  {order['priority'].upper()}\n\n"
        f"**Asset:** {order['machine_name']} ({order['machine_id']}) — "
        f"health {order.get('health_at_creation','?')}%\n\n"
        f"### Title\n{order['title']}\n\n"
        f"### Description\n{order['description']}\n\n"
        f"### Safety note\n{order.get('safety_note','—')}\n\n"
        f"### Parts needed\n{parts_md}\n\n"
        f"---\n\n"
        f"### Dynamics 365 sync (mocked locally)\n"
        f"{step_md}\n\n"
        f"**Field Service record:** `{d365_sync.get('field_service_id','—')}`  "
        f"·  **Customer Service case:** `{d365_sync.get('customer_service_case_id','—')}`\n\n"
        f"**Customer:** {cust.get('customer_name','—')} ({cust.get('customer_id','—')})  "
        f"·  Contract: {cust.get('contract','—')}\n"
    )


# ── 4. Field Technician Co-pilot (multi-turn troubleshooting chat) ─────────
FIELD_TECH_SYSTEM = (
    "You are a Field Technician Co-pilot running on a Surface tablet at the "
    "jobsite. You help maintenance technicians troubleshoot equipment in plain "
    "language. Be concise (3-6 short bullets max). When asked for a procedure, "
    "produce numbered steps. Include a SAFETY note if relevant (LOTO, "
    "live-voltage, stored-energy, fall, hot-work). If you genuinely don't "
    "know, say so plainly and suggest the right resource (manual section, "
    "OEM hotline, RFI). Never invent torque specs, part numbers, or "
    "calibration values that aren't in the prompt."
)


def field_tech(user_text: str, *, force_mock: bool = False) -> dict:
    if not user_text or not user_text.strip():
        # Be demo-friendly: empty Run still produces a useful generic answer.
        user_text = "Walk me through a generic diagnostic flow for a stressed asset on the floor."

    # Inject the most-recently-degraded machine as soft context so the
    # assistant can be specific without the tech typing it out.
    snap = sim.snapshot()["machines"]
    if snap:
        worst = sorted(snap, key=lambda m: m["health_score"])[0]
        ctx = (f"\n(Floor context: {worst['name']} is currently at "
               f"{worst['health_score']}% health.)")
    else:
        ctx = ""

    if force_mock or not foundry_client.get("small").available:
        return {
            "output": _mock_field_tech_reply(user_text),
            "parsed": {"answer_kind": "co-pilot", "mock": True},
            "mock": True,
        }
    try:
        resp = foundry_client.chat(
            "small",
            messages=[
                {"role": "system", "content": FIELD_TECH_SYSTEM},
                {"role": "user", "content": (user_text + ctx)[:2500]},
            ],
            max_tokens=MAX_TOKENS_FIELDTECH, temperature=0.0, timeout=60,
        )
        out = resp.choices[0].message.content or ""
    except Exception as e:
        return {
            "output": _mock_field_tech_reply(user_text),
            "parsed": {"answer_kind": "co-pilot", "mock": True,
                       "fallback_reason": str(e)[:160]},
            "mock": True, "fallback": True,
        }
    return {"output": out.strip(), "parsed": {"answer_kind": "co-pilot"}}


_FIELD_TECH_MOCKS = {
    "spindle": (
        "**Likely cause:** spindle bearing wear; vibration RMS climbing while "
        "thermal rise correlates 1:1.\n\n"
        "**Steps:**\n"
        "1. Stop on next part complete. Do NOT start a new toolpath.\n"
        "2. LOTO the spindle drive; verify zero energy at the disconnect.\n"
        "3. Pull the spindle cartridge; inspect front bearing race for spalling.\n"
        "4. Replace bearing pack; re-verify runout within 0.0005\" before re-cut.\n\n"
        "**Safety:** LOTO + verify zero. Spindle holds residual rotational energy "
        "for ~30s after stop — let it coast."),
    "press": (
        "**Likely cause:** internal leak past the main spool + rod-seal wear.\n\n"
        "**Steps:**\n"
        "1. Take the press out of service before the next cycle.\n"
        "2. Bleed system pressure to zero; verify on the gauge AND the rod cylinder.\n"
        "3. Pull a fluid sample for varnish/water before tear-down (baseline data).\n"
        "4. Replace main spool seals; refill with ISO 46; pressure-decay test.\n\n"
        "**Safety:** Stored hydraulic energy is the #1 risk — confirm zero on two "
        "indicators, not one."),
    "robot": (
        "**Likely cause:** J3 harmonic-drive grease starvation; torque and temp climb together.\n\n"
        "**Steps:**\n"
        "1. Move robot to home; isolate at the controller.\n"
        "2. LOTO the servo drives; verify with a tug-test on the arm.\n"
        "3. Inspect J3 grease port; expect dry or contaminated grease.\n"
        "4. Service or replace J3 harmonic drive; review controller error log for masked tracking errors.\n\n"
        "**Safety:** Robot arms can move under residual energy — always verify "
        "with the tug-test, not just the controller status."),
    "conveyor": (
        "**Likely cause:** belt mistracking; head-pulley bearing failure may be next.\n\n"
        "**Steps:**\n"
        "1. Stop the line; do NOT restart until inspected.\n"
        "2. LOTO the drive motor.\n"
        "3. Visually inspect the splice for opening / lacing damage.\n"
        "4. Re-square the head pulley; re-tension; replace head-pulley bearing if rough.\n\n"
        "**Safety:** Belt tension is stored energy — release at the take-up before "
        "touching the splice."),
}


def _mock_field_tech_reply(user_text: str) -> str:
    t = (user_text or "").lower()
    for kw, reply in _FIELD_TECH_MOCKS.items():
        if kw in t:
            return reply
    return (
        "**Diagnostic flow:**\n\n"
        "1. Capture last 5 minutes of sensor history — note which channels "
        "trend together (e.g. temp + vibration = bearing wear).\n"
        "2. Pull the asset's last 3 work orders — repeating items are diagnostic.\n"
        "3. Walk down the asset; check the OBVIOUS first (loose guarding, fluid "
        "stains, audible bearing noise) before instrumented diagnostics.\n"
        "4. If still ambiguous, raise an RFI to the OEM hotline with sensor "
        "snapshot + work-order history attached.\n\n"
        "**Safety:** Apply LOTO before opening any guarded enclosure."
    )


# ── Router used by app.py ──────────────────────────────────────────────────
TAB_HANDLERS = {
    "machine_health": machine_health,
    "fleet_outlook":  fleet_outlook,
    "work_orders":    work_orders,
    "field_tech":     field_tech,
}


def run_tab(tab: str, user_text: str, *, force_mock: bool = False) -> dict:
    fn = TAB_HANDLERS.get(tab)
    if fn is None:
        return {"error": f"unknown manufacturing tab: {tab}"}
    return fn(user_text, force_mock=force_mock)
