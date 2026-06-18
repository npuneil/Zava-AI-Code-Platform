"""In-memory cost/event log + SSE stream for the live cost ticker.

Every model call (real local SLM or mocked Azure) emits an Event. The web UI
subscribes to /cost/stream and renders the ticker + dashboard from these
events. Kept in-process and simple — this is a single-user demo.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field, asdict
from typing import Optional

from pricing import CostBreakdown, cost_for, cloud_equivalent_for, cloud_equiv_for_stage


@dataclass
class Event:
    ts: float
    tab: str
    stage: str
    route: str
    model: str
    device: str
    input_tokens: int
    output_tokens: int
    usd: float
    cloud_equiv_usd: float
    duration_ms: int
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


_LOCK = threading.Lock()
_EVENTS: deque[Event] = deque(maxlen=500)
_SUBSCRIBERS: list[queue.Queue] = []


def record(*, tab: str, stage: str, route: str, model: str, device: str,
           input_tokens: int, output_tokens: int, duration_ms: int,
           meta: Optional[dict] = None,
           frontier_id: Optional[str] = None,
           cloud_equiv_usd: Optional[float] = None) -> Event:
    """Record a model call and fan it out to SSE subscribers. Returns the Event.

    `frontier_id` selects the per-frontier pricing for cloud-route cost and the
    cloud-equivalent projection. `cloud_equiv_usd` (when provided) overrides
    the computed cloud-equivalent — used by the pipeline to inject per-stage
    estimates from the spec's complexity block.
    """
    cb: CostBreakdown = cost_for(route, input_tokens, output_tokens, frontier_id)
    if cloud_equiv_usd is not None:
        cloud_equiv = float(cloud_equiv_usd)
    elif route == "local":
        # Fallback: tokens-equivalent at the selected frontier's price.
        cloud_equiv = cloud_equivalent_for(cb, frontier_id).usd
    else:
        cloud_equiv = cb.usd

    ev = Event(
        ts=time.time(),
        tab=tab, stage=stage, route=route, model=model, device=device,
        input_tokens=input_tokens, output_tokens=output_tokens,
        usd=round(cb.usd, 6), cloud_equiv_usd=round(cloud_equiv, 6),
        duration_ms=duration_ms, meta=meta or {},
    )
    with _LOCK:
        _EVENTS.append(ev)
        dead = []
        for q in _SUBSCRIBERS:
            try:
                q.put_nowait(ev)
            except queue.Full:
                dead.append(q)
        for q in dead:
            try:
                _SUBSCRIBERS.remove(q)
            except ValueError:
                pass
    return ev


def reset() -> None:
    """Clear the event buffer (presenter-mode hotkey calls this)."""
    with _LOCK:
        _EVENTS.clear()


def snapshot() -> list[dict]:
    with _LOCK:
        return [ev.to_dict() for ev in _EVENTS]


def summary() -> dict:
    """Aggregate totals used by the dashboard and ticker headline."""
    actual_usd = 0.0
    cloud_only_usd = 0.0
    by_route = {"cloud": 0, "local": 0}
    by_tab: dict[str, dict] = {}
    with _LOCK:
        events = list(_EVENTS)
    for ev in events:
        actual_usd += ev.usd
        cloud_only_usd += ev.cloud_equiv_usd
        by_route[ev.route] = by_route.get(ev.route, 0) + 1
        bt = by_tab.setdefault(ev.tab, {"count": 0, "usd": 0.0, "cloud_equiv_usd": 0.0})
        bt["count"] += 1
        bt["usd"] += ev.usd
        bt["cloud_equiv_usd"] += ev.cloud_equiv_usd
    savings = cloud_only_usd - actual_usd
    savings_pct = (savings / cloud_only_usd * 100.0) if cloud_only_usd > 0 else 0.0
    return {
        "events": len(events),
        "by_route": by_route,
        "by_tab": {k: {"count": v["count"],
                       "usd": round(v["usd"], 6),
                       "cloud_equiv_usd": round(v["cloud_equiv_usd"], 6)}
                   for k, v in by_tab.items()},
        "actual_usd": round(actual_usd, 6),
        "cloud_only_usd": round(cloud_only_usd, 6),
        "savings_usd": round(savings, 6),
        "savings_pct": round(savings_pct, 2),
    }


def subscribe() -> queue.Queue:
    q: queue.Queue = queue.Queue(maxsize=200)
    with _LOCK:
        _SUBSCRIBERS.append(q)
    return q


def unsubscribe(q: queue.Queue) -> None:
    with _LOCK:
        try:
            _SUBSCRIBERS.remove(q)
        except ValueError:
            pass


def sse_format(ev: Event) -> str:
    return f"data: {json.dumps(ev.to_dict())}\n\n"
