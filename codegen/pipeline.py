"""Hybrid code-gen pipeline orchestrator.

Stage flow (happy path):
  1. plan       (mocked Azure frontier)    -> JSON build plan
  2. scaffold   (local Qwen2.5-Coder GPU)  -> file skeletons
  3. code       (local Qwen2.5-Coder GPU)  -> implementations
  4. tests      (local Phi-4 Mini / Qwen)  -> pytest files
  5. docs       (local Phi-4 Mini / Qwen)  -> README.md

Each stage records a cost_log Event. The pipeline yields dict updates the
Flask layer fans out via SSE so the UI can animate stages live.
"""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutTimeout
from pathlib import Path
from typing import Iterator

import mock_azure
import foundry_client
import cost_log
import pricing
from codegen import prompts


# Hard per-stage budget for the hybrid pipeline. If a single _local_chat call
# doesn't return inside this window we drop in the canned fallback so the demo
# never appears stuck. The underlying SLM call keeps running in its thread
# (Python can't kill it cleanly) but the pipeline moves on. Override with the
# CODEGEN_STAGE_BUDGET_SEC env var if you want longer live runs.
STAGE_BUDGET_SEC = float(os.environ.get("CODEGEN_STAGE_BUDGET_SEC", "25"))
_STAGE_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="codegen-stage")


def _local_chat_budgeted(role: str, system: str, user: str, *,
                          max_tokens: int = 1500, temperature: float = 0.2,
                          budget_sec: float | None = None
                          ) -> tuple[str, int, int, str, str, bool]:
    """_local_chat with a hard wall-clock budget. Returns the same tuple plus
    a `timed_out` flag. On timeout returns ("", in_t, 0, "<alias> (timeout)",
    "timeout", True) so callers can fall back to canned content."""
    budget = budget_sec if budget_sec is not None else STAGE_BUDGET_SEC
    in_t_approx = _approx_tokens(system) + _approx_tokens(user)
    fut = _STAGE_EXECUTOR.submit(
        _local_chat, role, system, user,
        max_tokens=max_tokens, temperature=temperature,
    )
    try:
        text, in_t, out_t, label, device = fut.result(timeout=budget)
        return text, in_t, out_t, label, device, False
    except FutTimeout:
        h = foundry_client.get(role)
        return "", in_t_approx, 0, f"{h.alias} (timeout)", "timeout", True



def _safe_parse_json(text: str) -> dict | None:
    """Try hard to extract a JSON object from a model response."""
    if not text:
        return None
    text = text.strip()
    # Strip ```json fences if present
    fence = re.match(r"^```(?:json)?\s*(.+?)\s*```$", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    # Try direct parse
    try:
        return json.loads(text)
    except Exception:
        pass
    # Find first balanced { ... }
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except Exception:
                    break
    return None


def _approx_tokens(s: str) -> int:
    return max(1, len(s) // 4)


def _local_chat(role: str, system: str, user: str, *, max_tokens: int = 1500,
                temperature: float = 0.2) -> tuple[str, int, int, str, str]:
    """Call a local SLM, return (text, in_tokens, out_tokens, model_label, device).

    Falls back to a deterministic stub if the Foundry handle isn't available
    so the demo can be storyboarded without GPU.
    """
    h = foundry_client.get(role)
    in_t = _approx_tokens(system) + _approx_tokens(user)
    if not h.available:
        # Stubbed response so the pipeline keeps narrating.
        stub = json.dumps({"files": {"_stub.txt": "(Foundry Local unavailable — stubbed output)"}})
        return stub, in_t, _approx_tokens(stub), f"{h.alias} (stub)", "stub"
    try:
        resp = foundry_client.chat(
            role,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        text = resp.choices[0].message.content or ""
        # Prefer real usage if present
        try:
            in_t = resp.usage.prompt_tokens or in_t
            out_t = resp.usage.completion_tokens or _approx_tokens(text)
        except Exception:
            out_t = _approx_tokens(text)
        label = h.alias
        return text, in_t, out_t, label, h.device
    except Exception as e:
        err = json.dumps({"files": {"_error.txt": f"(SLM error: {type(e).__name__}: {e})"}})
        return err, in_t, _approx_tokens(err), f"{h.alias} (error)", h.device


def _fallback_trade_booking() -> dict[str, str]:
    return {
        "app.py": '''from flask import Flask, jsonify, request
from booking import build_booking, SINGLE_TICKET_LIMIT
from validation import validate_trade
from store import Store

app = Flask(__name__)
store = Store()
DISCLAIMER = ('Synthetic sample code. Not a Zava system. '
              'Not investment, trading, or settlement advice.')


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.post('/book')
def book():
    body = request.get_json(force=True) or {}
    err = validate_trade(body)
    if err:
        return jsonify({'error': err, 'disclaimer': DISCLAIMER}), 400
    out = build_booking(body)
    out['disclaimer'] = DISCLAIMER
    store.add(out)
    return jsonify(out)


@app.get('/trades')
def trades():
    return jsonify({'trades': store.list()})


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5050)
''',
        "booking.py": '''import uuid
from datetime import date, timedelta

SINGLE_TICKET_LIMIT = 25_000_000


def notional(quantity, price):
    return round(quantity * price, 2)


def add_business_days(start, n):
    cur, added = start, 0
    while added < n:
        cur += timedelta(days=1)
        if cur.weekday() < 5:
            added += 1
    return cur


def settlement_date(trade_date_str):
    y, m, d = (int(x) for x in trade_date_str.split('-'))
    return add_business_days(date(y, m, d), 2).isoformat()


def build_booking(body):
    nt = notional(body['quantity'], body['price'])
    if nt > SINGLE_TICKET_LIMIT:
        return {
            'booking_id': None, 'notional': nt, 'settlement_date': None,
            'status': 'REJECTED',
            'reason': f'notional {nt} exceeds single-ticket limit {SINGLE_TICKET_LIMIT}',
        }
    return {
        'booking_id': 'BK-' + uuid.uuid4().hex[:8].upper(),
        'symbol': body['symbol'], 'side': body['side'],
        'quantity': body['quantity'], 'price': body['price'],
        'notional': nt, 'counterparty': body['counterparty'],
        'trade_date': body['trade_date'],
        'settlement_date': settlement_date(body['trade_date']),
        'status': 'BOOKED',
    }
''',
        "validation.py": '''def validate_trade(body):
    if not body:
        return 'request body required'
    if not body.get('symbol'):
        return 'symbol required'
    if not body.get('counterparty'):
        return 'counterparty required'
    if body.get('side') not in ('BUY', 'SELL'):
        return 'side must be BUY or SELL'
    q = body.get('quantity')
    if not isinstance(q, int) or isinstance(q, bool) or q <= 0:
        return 'quantity must be a positive integer'
    p = body.get('price')
    if not isinstance(p, (int, float)) or isinstance(p, bool) or p <= 0:
        return 'price must be a positive number'
    td = body.get('trade_date')
    if not td or not isinstance(td, str):
        return 'trade_date (YYYY-MM-DD) required'
    return None
''',
        "store.py": '''from collections import deque


class Store:
    def __init__(self, cap=200):
        self.items = deque(maxlen=cap)

    def add(self, booking):
        self.items.appendleft(booking)

    def list(self):
        return list(self.items)
''',
        "tests/test_booking.py": '''from datetime import date
from booking import notional, settlement_date, build_booking


def test_notional():
    assert notional(100, 12.5) == 1250.0


def test_settlement_lands_on_business_day():
    s = settlement_date('2026-05-22')
    y, m, d = (int(x) for x in s.split('-'))
    assert date(y, m, d).weekday() < 5


def test_notional_limit_rejected():
    out = build_booking({'symbol': 'ACME', 'side': 'BUY', 'quantity': 1_000_000,
                         'price': 100, 'counterparty': 'CP1', 'trade_date': '2026-05-20'})
    assert out['status'] == 'REJECTED'


def test_happy_booking():
    out = build_booking({'symbol': 'ACME', 'side': 'BUY', 'quantity': 100,
                         'price': 12.5, 'counterparty': 'CP1', 'trade_date': '2026-05-20'})
    assert out['status'] == 'BOOKED'
    assert out['booking_id'].startswith('BK-')
''',
        "tests/test_app.py": '''from app import app


def test_health():
    assert app.test_client().get('/health').json == {'status': 'ok'}


def test_book_happy():
    r = app.test_client().post('/book', json={
        'symbol': 'ACME', 'side': 'BUY', 'quantity': 100, 'price': 12.5,
        'counterparty': 'CP1', 'trade_date': '2026-05-20'})
    assert r.status_code == 200
    assert r.json['status'] == 'BOOKED'
    assert 'disclaimer' in r.json


def test_book_rejects_bad_side():
    r = app.test_client().post('/book', json={
        'symbol': 'ACME', 'side': 'HOLD', 'quantity': 100, 'price': 12.5,
        'counterparty': 'CP1', 'trade_date': '2026-05-20'})
    assert r.status_code == 400
''',
        "README.md": '''# Trade Booking & Settlement API (Markets)

**SYNTHETIC SAMPLE CODE — not a Zava system. Not investment, trading, or settlement advice.**

Small Flask service that validates and books a trade, enforces a single-ticket
notional limit, and computes a T+2 settlement date.

## Setup
```
pip install Flask pytest
```

## Run
```
python app.py
```

## Examples
```
curl http://127.0.0.1:5050/health
curl -X POST http://127.0.0.1:5050/book \\
  -H 'content-type: application/json' \\
  -d '{"symbol":"ACME","side":"BUY","quantity":100,"price":12.5,"counterparty":"Northwind Fund","trade_date":"2026-05-20"}'
curl http://127.0.0.1:5050/trades
```
''',
    }


def _fallback_counterparty_limit() -> dict[str, str]:
    return {
        "app.py": '''from flask import Flask, jsonify, request
from limits import LIMIT_BOOK, check
from validation import validate_check

app = Flask(__name__)
DISCLAIMER = ('Synthetic sample code. Not a Zava system. '
              'Not risk, credit, or investment advice.')


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.get('/limits')
def limits():
    return jsonify(LIMIT_BOOK)


@app.post('/check')
def check_route():
    body = request.get_json(force=True) or {}
    err = validate_check(body)
    if err:
        return jsonify({'error': err, 'disclaimer': DISCLAIMER}), 400
    out = check(body['counterparty'], body['amount'])
    out['disclaimer'] = DISCLAIMER
    return jsonify(out)


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5050)
''',
        "limits.py": '''LIMIT_BOOK = {
    'ACME Capital':      {'limit': 50_000_000, 'current_exposure': 41_000_000},
    'Northwind Fund':    {'limit': 20_000_000, 'current_exposure':  8_500_000},
    'Vertex Partners':   {'limit': 75_000_000, 'current_exposure': 60_000_000},
    'Briarwood Pension': {'limit': 30_000_000, 'current_exposure':  2_000_000},
}


def known(counterparty):
    return counterparty in LIMIT_BOOK


def check(counterparty, amount):
    book = LIMIT_BOOK[counterparty]
    limit = book['limit']
    current = book['current_exposure']
    post = current + amount
    decision = 'APPROVE' if post <= limit else 'REJECT'
    return {
        'decision': decision,
        'counterparty': counterparty,
        'limit': limit,
        'current_exposure': current,
        'post_trade_exposure': post,
        'utilisation_pct': round(100.0 * post / limit, 1),
        'headroom': max(0.0, limit - post),
    }
''',
        "validation.py": '''from limits import known


def validate_check(body):
    if not body:
        return 'request body required'
    cp = body.get('counterparty')
    if not cp or not isinstance(cp, str):
        return 'counterparty required'
    if not known(cp):
        return f'unknown counterparty: {cp}'
    amt = body.get('amount')
    if not isinstance(amt, (int, float)) or isinstance(amt, bool) or amt <= 0:
        return 'amount must be a positive number'
    return None
''',
        "tests/test_limits.py": '''from limits import check


def test_within_limit_approves():
    out = check('Briarwood Pension', 1_000_000)
    assert out['decision'] == 'APPROVE'


def test_breach_rejects():
    out = check('Vertex Partners', 20_000_000)
    assert out['decision'] == 'REJECT'


def test_utilisation_rounding():
    out = check('ACME Capital', 4_000_000)
    assert out['utilisation_pct'] == 90.0
''',
        "tests/test_app.py": '''from app import app


def test_health():
    assert app.test_client().get('/health').json == {'status': 'ok'}


def test_check_happy():
    r = app.test_client().post('/check', json={'counterparty': 'Briarwood Pension', 'amount': 1_000_000})
    assert r.status_code == 200
    assert r.json['decision'] in ('APPROVE', 'REJECT')
    assert 'disclaimer' in r.json


def test_unknown_counterparty():
    r = app.test_client().post('/check', json={'counterparty': 'Nobody Inc', 'amount': 100})
    assert r.status_code == 400
''',
        "README.md": '''# Counterparty Limit & Exposure Check API (Risk)

**SYNTHETIC SAMPLE CODE — not a Zava system. Not risk, credit, or investment advice.**

Small Flask service for pre-trade risk: checks a proposed trade against a
counterparty's remaining credit limit and returns an APPROVE/REJECT decision.

## Setup
```
pip install Flask pytest
```

## Run
```
python app.py
```

## Examples
```
curl http://127.0.0.1:5050/health
curl http://127.0.0.1:5050/limits
curl -X POST http://127.0.0.1:5050/check \\
  -H 'content-type: application/json' \\
  -d '{"counterparty":"ACME Capital","amount":4000000}'
```
''',
    }


def _fallback_portfolio_rebalance() -> dict[str, str]:
    return {
        "app.py": '''from flask import Flask, jsonify, request
from models import MODELS, DEFAULT_TOLERANCE
from rebalance import rebalance
from validation import validate_rebalance

app = Flask(__name__)
DISCLAIMER = ('Synthetic sample code. Not a Zava system. '
              'Not investment advice.')


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.get('/models')
def models():
    return jsonify(MODELS)


@app.post('/rebalance')
def rebalance_route():
    body = request.get_json(force=True) or {}
    err = validate_rebalance(body)
    if err:
        return jsonify({'error': err, 'disclaimer': DISCLAIMER}), 400
    tol = body.get('tolerance', DEFAULT_TOLERANCE)
    out = rebalance(body['model_id'], body['holdings'], tol)
    out['disclaimer'] = DISCLAIMER
    return jsonify(out)


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5050)
''',
        "models.py": '''MODELS = {
    'balanced_60_40': {
        'name': 'Balanced 60/40',
        'targets': {'EQ': 0.60, 'FI': 0.40},
    },
    'growth_80_20': {
        'name': 'Growth 80/20',
        'targets': {'EQ': 0.80, 'FI': 0.15, 'CASH': 0.05},
    },
}

DEFAULT_TOLERANCE = 0.05


def known(model_id):
    return model_id in MODELS
''',
        "rebalance.py": '''from models import MODELS, DEFAULT_TOLERANCE


def rebalance(model_id, holdings, tolerance=DEFAULT_TOLERANCE):
    targets = MODELS[model_id]['targets']
    total = sum(holdings.values())
    symbols = set(targets) | set(holdings)
    drift, proposed = [], []
    for sym in sorted(symbols):
        cur_val = holdings.get(sym, 0.0)
        cur_w = cur_val / total if total else 0.0
        tgt_w = targets.get(sym, 0.0)
        delta = cur_w - tgt_w
        drift.append({
            'symbol': sym,
            'current_weight': round(cur_w, 4),
            'target_weight': round(tgt_w, 4),
            'delta': round(delta, 4),
        })
        if abs(delta) > tolerance:
            amount = round(-delta * total, 2)
            proposed.append({
                'symbol': sym,
                'action': 'BUY' if amount > 0 else 'SELL',
                'amount': abs(amount),
            })
    return {
        'model_id': model_id,
        'total_value': round(total, 2),
        'drift': drift,
        'proposed_trades': proposed,
    }
''',
        "validation.py": '''from models import known


def validate_rebalance(body):
    if not body:
        return 'request body required'
    if not known(body.get('model_id')):
        return f"unknown model_id: {body.get('model_id')}"
    h = body.get('holdings')
    if not isinstance(h, dict) or not h:
        return 'holdings object required'
    for sym, val in h.items():
        if not isinstance(val, (int, float)) or isinstance(val, bool) or val < 0:
            return f'holdings[{sym}] must be a non-negative number'
    if sum(h.values()) <= 0:
        return 'total holdings value must be > 0'
    tol = body.get('tolerance')
    if tol is not None and (not isinstance(tol, (int, float)) or isinstance(tol, bool) or tol < 0):
        return 'tolerance must be a non-negative number'
    return None
''',
        "tests/test_rebalance.py": '''from rebalance import rebalance


def test_on_target_no_trades():
    out = rebalance('balanced_60_40', {'EQ': 60.0, 'FI': 40.0})
    assert out['proposed_trades'] == []


def test_drift_proposes_offsetting_trades():
    out = rebalance('balanced_60_40', {'EQ': 80.0, 'FI': 20.0})
    actions = {t['symbol']: t['action'] for t in out['proposed_trades']}
    assert actions['EQ'] == 'SELL'
    assert actions['FI'] == 'BUY'


def test_weights_sum_to_one():
    out = rebalance('balanced_60_40', {'EQ': 70.0, 'FI': 30.0})
    assert round(sum(d['current_weight'] for d in out['drift']), 2) == 1.0
''',
        "tests/test_app.py": '''from app import app


def test_health():
    assert app.test_client().get('/health').json == {'status': 'ok'}


def test_rebalance_happy():
    r = app.test_client().post('/rebalance', json={
        'model_id': 'balanced_60_40', 'holdings': {'EQ': 80.0, 'FI': 20.0}})
    assert r.status_code == 200
    assert 'proposed_trades' in r.json
    assert 'disclaimer' in r.json


def test_unknown_model():
    r = app.test_client().post('/rebalance', json={'model_id': 'nope', 'holdings': {'EQ': 1.0}})
    assert r.status_code == 400
''',
        "README.md": '''# Portfolio Rebalance API (Asset & Wealth Mgmt)

**SYNTHETIC SAMPLE CODE — not a Zava system. Not investment advice.**

Small Flask service that compares a client portfolio against a model-portfolio
target, flags positions that drift beyond a tolerance band, and proposes
offsetting buy/sell trades.

## Setup
```
pip install Flask pytest
```

## Run
```
python app.py
```

## Examples
```
curl http://127.0.0.1:5050/health
curl http://127.0.0.1:5050/models
curl -X POST http://127.0.0.1:5050/rebalance \\
  -H 'content-type: application/json' \\
  -d '{"model_id":"balanced_60_40","holdings":{"EQ":80000,"FI":20000}}'
```
''',
    }


FALLBACKS = {
    "trade_booking_api": _fallback_trade_booking,
    "counterparty_limit_api": _fallback_counterparty_limit,
    "portfolio_rebalance_api": _fallback_portfolio_rebalance,
}


def _fallback_for(spec_id: str) -> dict[str, str]:
    f = FALLBACKS.get(spec_id)
    if f is None:
        return {"README.md": f"# {spec_id}\n\n(No fallback project bundled for this spec.)\n"}
    return f()


def load_spec(spec_id: str) -> dict:
    p = Path(__file__).parent / "specs" / f"{spec_id}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def _load_canned_plan(spec_id: str, spec: dict) -> dict:
    """Try to load codegen/specs/<spec_id>.plan.json; fall back to a generic skeleton."""
    p = Path(__file__).parent / "specs" / f"{spec_id}.plan.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "project": spec.get("name", spec_id),
        "stack": spec.get("stack", "python-flask"),
        "files": [
            {"path": "app.py", "purpose": "Flask entry point + routes"},
            {"path": "tests/test_app.py", "purpose": "pytest cases"},
            {"path": "README.md", "purpose": "Setup and usage"},
        ],
        "endpoints": spec.get("endpoints", []),
        "notes": "Generic plan (no canned plan found for this spec).",
    }


def _stage_cloud_equiv(spec: dict, stage: str, frontier_id: str | None) -> float | None:
    """Compute the dollar cloud-equivalent for a local stage from the spec's
    complexity block and the selected frontier's price. Returns None if the
    spec doesn't carry a complexity block — callers fall back to the legacy
    token-ratio path inside cost_log.
    """
    cx = (spec or {}).get("complexity") or {}
    seq = cx.get("stage_equiv_tokens") or {}
    cfg = seq.get(stage)
    if not cfg:
        return None
    return pricing.cloud_cost(int(cfg.get("in", 0)), int(cfg.get("out", 0)), frontier_id)


def run_hybrid(spec_id: str, frontier_id: str | None = None) -> Iterator[dict]:
    """Yield stage events for the SSE stream while running the hybrid pipeline."""
    spec = load_spec(spec_id)
    frontier_label = pricing.frontier(frontier_id)["label"]
    yield {"event": "started", "mode": "hybrid", "spec": spec,
           "frontier_id": pricing.frontier(frontier_id)["id"],
           "frontier_label": frontier_label}

    # ── Stage 1: Plan (cloud, mocked) ───────────────────────────────────────
    yield {"event": "stage-start", "stage": "plan", "route": "cloud",
           "label": "Azure frontier (mocked) — drafting build plan…"}
    t0 = time.time()
    plan_resp = mock_azure.plan(spec, frontier_id)
    plan_obj = _load_canned_plan(spec_id, spec)
    ev = cost_log.record(
        tab="codegen", stage="plan", route="cloud",
        model=plan_resp["model"], device="cloud",
        input_tokens=plan_resp["usage"]["prompt_tokens"],
        output_tokens=plan_resp["usage"]["completion_tokens"],
        duration_ms=plan_resp["latency_ms"],
        meta={"spec_id": spec_id, "frontier_id": plan_resp["model_id"]},
        frontier_id=frontier_id,
    )
    yield {"event": "stage", "stage": "plan", "route": "cloud",
           "payload": plan_obj, "cost": ev.to_dict()}

    plan_json = json.dumps(plan_obj, indent=2)
    all_files: dict[str, str] = {}

    # ── Stage 2: Scaffold (local, GPU) ──────────────────────────────────────
    yield {"event": "stage-start", "stage": "scaffold", "route": "local",
           "label": "Local Qwen2.5-Coder · drafting scaffold…"}
    t1 = time.time()
    txt, in_t, out_t, model_label, device, timed_out = _local_chat_budgeted(
        "coder",
        prompts.SCAFFOLD_SYSTEM,
        prompts.SCAFFOLD_USER_TMPL.format(plan_json=plan_json),
        max_tokens=1400,
    )
    ev = cost_log.record(
        tab="codegen", stage="scaffold", route="local",
        model=model_label, device=device,
        input_tokens=in_t, output_tokens=out_t,
        duration_ms=int((time.time() - t1) * 1000),
        frontier_id=frontier_id,
        cloud_equiv_usd=_stage_cloud_equiv(spec, "scaffold", frontier_id),
        meta={"spec_id": spec_id, "timed_out": timed_out},
    )
    parsed = _safe_parse_json(txt) or {}
    scaffold_files = (parsed.get("files") or {}) if isinstance(parsed, dict) else {}
    if device in ("stub", "error", "timeout") or not scaffold_files or any(k.startswith("_") for k in scaffold_files):
        fb = _fallback_for(spec_id)
        scaffold_files = {k: v for k, v in fb.items()
                          if not k.startswith("tests/") and k != "README.md"}
    all_files.update(scaffold_files)
    yield {"event": "stage", "stage": "scaffold", "route": "local",
           "payload": {"files": list(scaffold_files.keys())}, "cost": ev.to_dict()}

    # ── Stage 3: Code fill-in (local, GPU) ──────────────────────────────────
    yield {"event": "stage-start", "stage": "code", "route": "local",
           "label": "Local Qwen2.5-Coder · filling implementations…"}
    t2 = time.time()
    txt, in_t, out_t, model_label, device, timed_out = _local_chat_budgeted(
        "coder",
        prompts.CODE_SYSTEM,
        prompts.CODE_USER_TMPL.format(
            plan_json=plan_json,
            scaffold_json=json.dumps(scaffold_files, indent=2),
        ),
        max_tokens=2200,
    )
    ev = cost_log.record(
        tab="codegen", stage="code", route="local",
        model=model_label, device=device,
        input_tokens=in_t, output_tokens=out_t,
        duration_ms=int((time.time() - t2) * 1000),
        frontier_id=frontier_id,
        cloud_equiv_usd=_stage_cloud_equiv(spec, "code", frontier_id),
        meta={"spec_id": spec_id, "timed_out": timed_out},
    )
    parsed = _safe_parse_json(txt) or {}
    code_files = (parsed.get("files") or {}) if isinstance(parsed, dict) else {}
    if device in ("stub", "error", "timeout") or not code_files or any(k.startswith("_") for k in code_files):
        fb = _fallback_for(spec_id)
        code_files = {k: v for k, v in fb.items()
                      if not k.startswith("tests/") and k != "README.md"}
    all_files.update(code_files)
    yield {"event": "stage", "stage": "code", "route": "local",
           "payload": {"files": list(code_files.keys())}, "cost": ev.to_dict()}

    # ── Stage 4: Tests (local, NPU/small) ───────────────────────────────────
    yield {"event": "stage-start", "stage": "tests", "route": "local",
           "label": "Local Phi-4-mini · writing pytest cases…"}
    t3 = time.time()
    txt, in_t, out_t, model_label, device, timed_out = _local_chat_budgeted(
        "small",
        prompts.TESTS_SYSTEM,
        prompts.TESTS_USER_TMPL.format(
            plan_json=plan_json,
            code_json=json.dumps(code_files, indent=2),
        ),
        max_tokens=1400,
    )
    ev = cost_log.record(
        tab="codegen", stage="tests", route="local",
        model=model_label, device=device,
        input_tokens=in_t, output_tokens=out_t,
        duration_ms=int((time.time() - t3) * 1000),
        frontier_id=frontier_id,
        cloud_equiv_usd=_stage_cloud_equiv(spec, "tests", frontier_id),
        meta={"spec_id": spec_id, "timed_out": timed_out},
    )
    parsed = _safe_parse_json(txt) or {}
    test_files = (parsed.get("files") or {}) if isinstance(parsed, dict) else {}
    if device in ("stub", "error", "timeout") or not test_files or any(k.startswith("_") for k in test_files):
        fb = _fallback_for(spec_id)
        test_files = {k: v for k, v in fb.items() if k.startswith("tests/")}
    all_files.update(test_files)
    yield {"event": "stage", "stage": "tests", "route": "local",
           "payload": {"files": list(test_files.keys())}, "cost": ev.to_dict()}

    # ── Stage 5: Docs (local, NPU/small) ────────────────────────────────────
    yield {"event": "stage-start", "stage": "docs", "route": "local",
           "label": "Local Phi-4-mini · drafting README…"}
    t4 = time.time()
    txt, in_t, out_t, model_label, device, timed_out = _local_chat_budgeted(
        "small",
        prompts.DOCS_SYSTEM,
        prompts.DOCS_USER_TMPL.format(
            plan_json=plan_json,
            all_files_json=json.dumps({k: (v[:400] + "...") for k, v in all_files.items()}, indent=2),
        ),
        max_tokens=900,
    )
    ev = cost_log.record(
        tab="codegen", stage="docs", route="local",
        model=model_label, device=device,
        input_tokens=in_t, output_tokens=out_t,
        duration_ms=int((time.time() - t4) * 1000),
        frontier_id=frontier_id,
        cloud_equiv_usd=_stage_cloud_equiv(spec, "docs", frontier_id),
        meta={"spec_id": spec_id, "timed_out": timed_out},
    )
    parsed = _safe_parse_json(txt) or {}
    doc_files = (parsed.get("files") or {}) if isinstance(parsed, dict) else {}
    if device in ("stub", "error", "timeout") or not doc_files or any(k.startswith("_") for k in doc_files):
        fb = _fallback_for(spec_id)
        doc_files = {"README.md": fb["README.md"]}
    all_files.update(doc_files)
    yield {"event": "stage", "stage": "docs", "route": "local",
           "payload": {"files": list(doc_files.keys())}, "cost": ev.to_dict()}

    yield {"event": "complete", "mode": "hybrid",
           "files": all_files,
           "total_ms": int((time.time() - t0) * 1000),
           "summary": cost_log.summary()}


def run_cloud_only(spec_id: str, frontier_id: str | None = None) -> Iterator[dict]:
    """Single-shot 'cloud only' replay; ticker climbs proportional to spec × frontier."""
    spec = load_spec(spec_id)
    frontier_label = pricing.frontier(frontier_id)["label"]
    yield {"event": "started", "mode": "cloud_only", "spec": spec,
           "frontier_id": pricing.frontier(frontier_id)["id"],
           "frontier_label": frontier_label}

    plan_resp = mock_azure.plan(spec, frontier_id)
    plan_obj = _load_canned_plan(spec_id, spec)
    ev = cost_log.record(
        tab="codegen", stage="plan", route="cloud",
        model=plan_resp["model"], device="cloud",
        input_tokens=plan_resp["usage"]["prompt_tokens"],
        output_tokens=plan_resp["usage"]["completion_tokens"],
        duration_ms=plan_resp["latency_ms"],
        meta={"spec_id": spec_id, "mode": "cloud_only"},
        frontier_id=frontier_id,
    )
    yield {"event": "stage", "stage": "plan", "route": "cloud",
           "payload": plan_obj, "cost": ev.to_dict()}

    gen = mock_azure.cloud_only_generate(spec, frontier_id)
    ev = cost_log.record(
        tab="codegen", stage="generate", route="cloud",
        model=gen["model"], device="cloud",
        input_tokens=gen["usage"]["prompt_tokens"],
        output_tokens=gen["usage"]["completion_tokens"],
        duration_ms=gen["latency_ms"],
        meta={"spec_id": spec_id, "mode": "cloud_only"},
        frontier_id=frontier_id,
    )
    yield {"event": "stage", "stage": "generate", "route": "cloud",
           "payload": {"notes": gen["notes"]}, "cost": ev.to_dict()}

    yield {"event": "complete", "mode": "cloud_only",
           "summary": cost_log.summary()}


def run_mock_pipeline(spec_id: str, frontier_id: str | None = None) -> Iterator[dict]:
    """Deterministic, always-works mock run.

    Streams the same stage events as `run_hybrid` but skips every model call —
    plan comes from the canned plan, files come from the FALLBACKS registry,
    and cost entries are marked `device="mock"`. Total wall-time ~3 s. Used by
    the "Run Mock" button so a presenter can ALWAYS get the pipeline to finish
    in front of an audience, regardless of NPU / Foundry state.
    """
    spec = load_spec(spec_id)
    frontier_label = pricing.frontier(frontier_id)["label"]
    yield {"event": "started", "mode": "mock", "spec": spec,
           "frontier_id": pricing.frontier(frontier_id)["id"],
           "frontier_label": frontier_label}

    # Plan — mocked Azure
    yield {"event": "stage-start", "stage": "plan", "route": "cloud",
           "label": "Azure frontier (mocked) — drafting build plan…"}
    plan_obj = _load_canned_plan(spec_id, spec)
    plan_resp = mock_azure.plan(spec, frontier_id)
    ev = cost_log.record(
        tab="codegen", stage="plan", route="cloud",
        model=plan_resp["model"], device="cloud",
        input_tokens=plan_resp["usage"]["prompt_tokens"],
        output_tokens=plan_resp["usage"]["completion_tokens"],
        duration_ms=plan_resp["latency_ms"],
        meta={"spec_id": spec_id, "mode": "mock"},
        frontier_id=frontier_id,
    )
    yield {"event": "stage", "stage": "plan", "route": "cloud",
           "payload": plan_obj, "cost": ev.to_dict()}

    fb = _fallback_for(spec_id)
    scaffold_files = {k: v for k, v in fb.items()
                      if not k.startswith("tests/") and k != "README.md"}
    test_files = {k: v for k, v in fb.items() if k.startswith("tests/")}
    doc_files = {"README.md": fb.get("README.md", f"# {spec_id}\n")}

    def _mock_stage(stage: str, files: dict, route: str = "local",
                    device: str = "mock", model: str = "qwen2.5-coder (mock)",
                    duration_ms: int = 650):
        time.sleep(duration_ms / 1000.0)
        text = "\n".join(files.values())
        in_t = 200
        out_t = max(len(text) // 4, 200)
        ev = cost_log.record(
            tab="codegen", stage=stage, route=route,
            model=model, device=device,
            input_tokens=in_t, output_tokens=out_t,
            duration_ms=duration_ms,
            cloud_equiv_usd=_stage_cloud_equiv(spec, stage, frontier_id),
            frontier_id=frontier_id,
            meta={"spec_id": spec_id, "mode": "mock"},
        )
        return ev

    yield {"event": "stage-start", "stage": "scaffold", "route": "local",
           "label": "Local Qwen2.5-Coder (mock) — drafting scaffold…"}
    ev = _mock_stage("scaffold", scaffold_files)
    yield {"event": "stage", "stage": "scaffold", "route": "local",
           "payload": {"files": list(scaffold_files.keys())}, "cost": ev.to_dict()}

    yield {"event": "stage-start", "stage": "code", "route": "local",
           "label": "Local Qwen2.5-Coder (mock) — filling implementations…"}
    ev = _mock_stage("code", scaffold_files, duration_ms=900,
                     model="qwen2.5-coder-1.5b (mock)")
    yield {"event": "stage", "stage": "code", "route": "local",
           "payload": {"files": list(scaffold_files.keys())}, "cost": ev.to_dict()}

    yield {"event": "stage-start", "stage": "tests", "route": "local",
           "label": "Local Phi-4-mini (mock) — writing pytest cases…"}
    ev = _mock_stage("tests", test_files, duration_ms=550,
                     model="phi-4-mini (mock)")
    yield {"event": "stage", "stage": "tests", "route": "local",
           "payload": {"files": list(test_files.keys())}, "cost": ev.to_dict()}

    yield {"event": "stage-start", "stage": "docs", "route": "local",
           "label": "Local Phi-4-mini (mock) — drafting README…"}
    ev = _mock_stage("docs", doc_files, duration_ms=400,
                     model="phi-4-mini (mock)")
    yield {"event": "stage", "stage": "docs", "route": "local",
           "payload": {"files": list(doc_files.keys())}, "cost": ev.to_dict()}

    all_files = {**scaffold_files, **test_files, **doc_files}
    yield {"event": "complete", "mode": "mock",
           "files": all_files,
           "total_ms": int(550 + 900 + 650 + 400),
           "summary": cost_log.summary()}
