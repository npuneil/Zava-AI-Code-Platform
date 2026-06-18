"""Dynamics 365 mock layer — pure local fixtures.

The Houston AI Tour showcase is a Local-AI demo, so all cloud paths are
mocked. This module pretends to call:

  • Dynamics 365 Field Service — sync work orders
  • Dynamics 365 Customer Service — open service cases
  • Dynamics 365 Supply Chain (D365 F&O) — check spare-parts inventory
  • Customer 360 — lookup of the asset owner

Each call returns realistic-looking data with a small artificial latency so
the UI animation feels right, but nothing leaves the device.
"""
from __future__ import annotations

import random
import time
import uuid
from datetime import datetime, timezone, timedelta


# ── Customer 360 fixtures (asset → customer mapping) ──────────────────────
ASSET_CUSTOMER_MAP: dict[str, dict] = {
    "cnc-mill-01": {
        "customer_id":   "ACC-HOUS-04211",
        "customer_name": "Houston Industrial Manufacturing Co.",
        "contract":      "Premium Service Plan · 24/7 NBD",
        "contract_until": "2027-06-30",
        "site":          "Plant 3 — Pasadena, TX",
        "primary_contact": {
            "name":  "Marcus Reyes",
            "title": "VP, Plant Operations",
            "email": "mreyes@houstonind.example",
            "phone": "+1 713-555-0142",
        },
        "lifetime_value_usd": 4_820_000,
        "open_cases": 1,
        "csat_30d": 4.6,
    },
    "hyd-press-01": {
        "customer_id":   "ACC-HOUS-04211",
        "customer_name": "Houston Industrial Manufacturing Co.",
        "contract":      "Premium Service Plan · 24/7 NBD",
        "contract_until": "2027-06-30",
        "site":          "Plant 3 — Pasadena, TX",
        "primary_contact": {
            "name":  "Marcus Reyes",
            "title": "VP, Plant Operations",
            "email": "mreyes@houstonind.example",
            "phone": "+1 713-555-0142",
        },
        "lifetime_value_usd": 4_820_000,
        "open_cases": 1,
        "csat_30d": 4.6,
    },
    "robot-arm-01": {
        "customer_id":   "ACC-DAL-07740",
        "customer_name": "Lone Star Robotics Group",
        "contract":      "Standard Service · 8x5 NBD",
        "contract_until": "2026-12-31",
        "site":          "Assembly Plant 1 — Garland, TX",
        "primary_contact": {
            "name":  "Priya Shah",
            "title": "Director of Manufacturing Engineering",
            "email": "p.shah@lonestarrobotics.example",
            "phone": "+1 214-555-0188",
        },
        "lifetime_value_usd": 1_980_000,
        "open_cases": 0,
        "csat_30d": 4.8,
    },
    "conveyor-01": {
        "customer_id":   "ACC-CC-09812",
        "customer_name": "Gulf Coast Logistics Partners",
        "contract":      "Standard Service · 8x5 NBD",
        "contract_until": "2026-09-30",
        "site":          "Distribution Center 2 — Corpus Christi, TX",
        "primary_contact": {
            "name":  "Devon Carter",
            "title": "Operations Manager, DC2",
            "email": "devon.carter@gclogistics.example",
            "phone": "+1 361-555-0117",
        },
        "lifetime_value_usd": 2_340_000,
        "open_cases": 2,
        "csat_30d": 4.2,
    },
}


# ── Service order fixtures (D365 F&O recent orders) ────────────────────────
SAMPLE_ORDERS: list[dict] = [
    {
        "order_id": "SO-2026-008451",
        "asset_id": "cnc-mill-01",
        "customer_id": "ACC-HOUS-04211",
        "type": "Field Service Visit",
        "status": "Completed",
        "scheduled": "2026-04-14",
        "amount_usd": 4_280.00,
        "technician": "Reyna Ortiz",
        "summary": "Spindle bearing pack replaced + coolant manifold flush.",
    },
    {
        "order_id": "SO-2026-008603",
        "asset_id": "cnc-mill-01",
        "customer_id": "ACC-HOUS-04211",
        "type": "Parts + Labor",
        "status": "Completed",
        "scheduled": "2026-05-02",
        "amount_usd": 1_115.00,
        "technician": "Ben Tovar",
        "summary": "Z-axis ballscrew preload adjustment.",
    },
    {
        "order_id": "SO-2026-008711",
        "asset_id": "hyd-press-01",
        "customer_id": "ACC-HOUS-04211",
        "type": "Preventive Maintenance",
        "status": "Completed",
        "scheduled": "2026-05-09",
        "amount_usd": 980.00,
        "technician": "Reyna Ortiz",
        "summary": "Hydraulic fluid sample (varnish ISO 4406 18/15/12 — clean).",
    },
    {
        "order_id": "SO-2026-009108",
        "asset_id": "robot-arm-01",
        "customer_id": "ACC-DAL-07740",
        "type": "Field Service Visit",
        "status": "Completed",
        "scheduled": "2026-05-18",
        "amount_usd": 3_410.00,
        "technician": "Marcus Lee",
        "summary": "J3 harmonic-drive grease service + controller log review.",
    },
    {
        "order_id": "SO-2026-009244",
        "asset_id": "conveyor-01",
        "customer_id": "ACC-CC-09812",
        "type": "Emergency Field Visit",
        "status": "Closed — billed",
        "scheduled": "2026-05-21",
        "amount_usd": 6_245.00,
        "technician": "Aaron Whitfield",
        "summary": "Belt splice rebuild + head-pulley bearing R&R after mistrack.",
    },
    {
        "order_id": "SO-2026-009287",
        "asset_id": "conveyor-01",
        "customer_id": "ACC-CC-09812",
        "type": "Parts (drop-ship)",
        "status": "In Transit",
        "scheduled": "2026-05-26",
        "amount_usd": 712.00,
        "technician": "(parts only)",
        "summary": "2× idler rollers (P/N 44820-2) — direct to DC2.",
    },
    {
        "order_id": "SO-2026-009305",
        "asset_id": "cnc-mill-01",
        "customer_id": "ACC-HOUS-04211",
        "type": "Preventive Maintenance",
        "status": "Scheduled",
        "scheduled": "2026-06-04",
        "amount_usd": 1_280.00,
        "technician": "Reyna Ortiz",
        "summary": "Quarterly spindle health audit (vibration + thermal sweep).",
    },
]


# ── Spare parts catalog (D365 Supply Chain mock inventory) ─────────────────
PARTS_CATALOG: list[dict] = [
    {"sku": "SBP-CNC-7200",  "name": "Spindle Bearing Pack — CNC Mill",        "on_hand": 3, "lead_days": 4,  "unit_cost": 1_240.00, "tied_assets": ["cnc-mill-01"]},
    {"sku": "TBH-CNC-3110",  "name": "Tool Holder Taper Service Kit",          "on_hand": 6, "lead_days": 2,  "unit_cost":   320.00, "tied_assets": ["cnc-mill-01"]},
    {"sku": "HYD-SLS-9921",  "name": "Main Spool Seal Set — Hydraulic Press",  "on_hand": 1, "lead_days": 7,  "unit_cost":   880.00, "tied_assets": ["hyd-press-01"]},
    {"sku": "HYD-OIL-46",    "name": "ISO 46 Hydraulic Oil — 55 gal",          "on_hand": 8, "lead_days": 1,  "unit_cost":   410.00, "tied_assets": ["hyd-press-01"]},
    {"sku": "HD-J3-2200",    "name": "J3 Harmonic Drive — Robot Arm",          "on_hand": 0, "lead_days": 14, "unit_cost": 2_950.00, "tied_assets": ["robot-arm-01"]},
    {"sku": "ROB-GR-007",    "name": "J-axis Grease Cartridge (4-pack)",       "on_hand": 12,"lead_days": 1,  "unit_cost":    62.00, "tied_assets": ["robot-arm-01"]},
    {"sku": "CON-BSPL-12",   "name": "Belt Splice Kit — 1200 mm",              "on_hand": 2, "lead_days": 3,  "unit_cost":   485.00, "tied_assets": ["conveyor-01"]},
    {"sku": "CON-IDL-44820", "name": "Idler Roller — 44820-2",                 "on_hand": 4, "lead_days": 5,  "unit_cost":   178.00, "tied_assets": ["conveyor-01"]},
    {"sku": "CON-BRG-HP",    "name": "Head-Pulley Bearing — Conveyor",         "on_hand": 1, "lead_days": 6,  "unit_cost":   640.00, "tied_assets": ["conveyor-01"]},
]


# ── Sync action (mocked Field Service push) ────────────────────────────────
def sync_work_order(work_order: dict, *, simulate_latency: bool = True) -> dict:
    """Pretend to push the work order into D365 Field Service.

    Returns the synthetic Field Service record ID and the Customer 360 card
    that an actual ERP would link back.
    """
    asset_id = work_order.get("machine_id", "")
    customer = ASSET_CUSTOMER_MAP.get(asset_id)
    if simulate_latency:
        time.sleep(random.uniform(0.6, 1.0))  # cosmetic only
    fs_id = f"FS-{datetime.now().strftime('%Y%m')}-{str(uuid.uuid4())[:6].upper()}"
    case_id = f"CASE-{datetime.now().strftime('%Y')}-{random.randint(1000, 9999)}"
    sync_steps = [
        {"name": "Authenticate", "status": "ok", "ms": random.randint(40, 90)},
        {"name": "Validate work-order schema", "status": "ok", "ms": random.randint(15, 40)},
        {"name": "Resolve asset → customer", "status": "ok", "ms": random.randint(80, 140)},
        {"name": "Create Field Service record", "status": "ok", "ms": random.randint(180, 320), "id": fs_id},
        {"name": "Open Customer Service case", "status": "ok", "ms": random.randint(110, 200), "id": case_id},
        {"name": "Notify primary contact (email)", "status": "ok", "ms": random.randint(60, 110)},
    ]
    return {
        "ok": True,
        "synced_at": datetime.now(timezone.utc).isoformat(),
        "field_service_id": fs_id,
        "customer_service_case_id": case_id,
        "asset_id": asset_id,
        "customer": customer,
        "steps": sync_steps,
        "total_ms": sum(s["ms"] for s in sync_steps),
        "note": "All fields mocked locally — no real Dynamics 365 tenant was contacted.",
    }


def orders_for(asset_id: str | None = None) -> list[dict]:
    if asset_id:
        return [o for o in SAMPLE_ORDERS if o["asset_id"] == asset_id]
    return list(SAMPLE_ORDERS)


def customer_for(asset_id: str) -> dict | None:
    return ASSET_CUSTOMER_MAP.get(asset_id)


def parts_for(asset_id: str | None = None) -> list[dict]:
    if asset_id is None:
        return list(PARTS_CATALOG)
    return [p for p in PARTS_CATALOG if asset_id in p["tied_assets"]]


def forecast_parts(machine_summaries: list[dict]) -> dict:
    """Toy proactive-parts forecast — rules of thumb on health bands.

    Returns a ranked list of SKUs the user should pre-order this week + a
    rationale tied to a specific asset's degradation.
    """
    forecast = []
    for m in machine_summaries:
        h = m["health"]
        if h >= 95:
            continue
        urgency = (
            "stock_now" if h < 50 else
            "order_this_week" if h < 75 else
            "watchlist")
        for p in parts_for(m["id"]):
            window = (
                "0-7 days" if urgency == "stock_now" else
                "1-3 weeks" if urgency == "order_this_week" else
                "30-60 days")
            forecast.append({
                "sku": p["sku"],
                "name": p["name"],
                "asset_id": m["id"],
                "asset_name": m["name"],
                "health": h,
                "urgency": urgency,
                "consumption_window": window,
                "on_hand": p["on_hand"],
                "lead_days": p["lead_days"],
                "unit_cost": p["unit_cost"],
                "rationale": _rationale_for(m["id"], h, p["sku"]),
            })
    forecast.sort(key=lambda r: (
        {"stock_now": 0, "order_this_week": 1, "watchlist": 2}[r["urgency"]],
        r["health"],
        -r["unit_cost"]))
    return {
        "items": forecast,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": "Local AI · forecast generated on-device",
    }


def _rationale_for(asset_id: str, health: float, sku: str) -> str:
    if asset_id == "cnc-mill-01":
        if "SBP" in sku:
            return f"Vibration trend at health {health}% raises bearing-pack replacement probability in next 0–14 days."
        return f"Routine consumable tied to upcoming spindle service."
    if asset_id == "hyd-press-01":
        if "SLS" in sku:
            return f"Pressure-decay signal at health {health}% points to spool seal R&R inside next service window."
        return f"Fluid replenishment is the dominant variable cost on this asset."
    if asset_id == "robot-arm-01":
        if "J3" in sku:
            return f"J3 motor temp + torque trend at health {health}% justifies pulling 1 unit forward."
        return f"Grease cartridges are routinely consumed during J3 service."
    if asset_id == "conveyor-01":
        if "BSPL" in sku:
            return f"Alignment drift at health {health}% raises splice-failure probability — pre-stage 1 kit."
        return f"Recurring failure mode on belt-tracking events."
    return "Tied to predicted maintenance event."
