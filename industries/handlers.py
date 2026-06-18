"""Per-industry tab handlers.

A single generic Flask endpoint dispatches to a registered handler per
(industry, tab) pair. Each handler is a tiny config:

    HANDLERS[("markets", "tests")] = {
        "system": "...prompt...",
        "parse_json": False,
        "max_tokens": 900,
    }

The handler reads the user-supplied text, optionally prepends a `context`
string (loaded lazily from demo_data/), calls the local SLM, records cost,
and returns `{output: <raw text>, parsed: <dict or null>}`.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Callable, Optional

import cost_log
import foundry_client

DEMO_DIR = Path(__file__).parent.parent / "demo_data"


def _safe_parse_json(text: str) -> Optional[dict]:
    if not text:
        return None
    text = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.+?)\s*```$", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except Exception:
        pass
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


def _read_demo(path: str) -> str:
    p = DEMO_DIR / path
    if p.exists():
        return p.read_text(encoding="utf-8")
    return ""


# ── Per-industry context loaders (lazy, cached) ─────────────────────────────
_CONTEXT_CACHE: dict[str, str] = {}


def context(key: str) -> str:
    if key in _CONTEXT_CACHE:
        return _CONTEXT_CACHE[key]
    mapping = {
        # No Zava code-platform handler currently uses retrieval context.
    }
    text = _read_demo(mapping.get(key, "")) if key in mapping else ""
    _CONTEXT_CACHE[key] = text
    return text


# ── Handler registry ────────────────────────────────────────────────────────
HANDLERS: dict[tuple[str, str], dict] = {

    # ── Markets / Trading Engineering ───────────────────────────────────────
    ("markets", "tests"): {
        "system": (
            "You are an on-device unit-test co-pilot for a markets / trading engineering "
            "team at Zava. The user pastes a Python function or module. "
            "Write a focused pytest test file. Cover the happy path plus the financial-"
            "correctness boundary and error cases that apply (notional limits, rounding, "
            "T+2 / weekend skipping, negative or zero inputs). Format: one short sentence, "
            "then a single ```python fenced code block with the tests, then a '## Covered' "
            "section of 3-5 bullets naming what each test protects. Use only pytest; keep "
            "tests deterministic and dependency-free. Do not invent functions not in the "
            "input. Output Markdown only — no tables."
        ),
        "parse_json": False,
        "max_tokens": 900,
    },
    ("markets", "docs"): {
        "system": (
            "You are an on-device API-documentation co-pilot at Zava. "
            "The user pastes a Flask route or handler. Produce Markdown API docs with these "
            "sections, in order: '## Purpose' (one line), '## Request' (bulleted 'field "
            "(type) — note' list), '## Response' (bulleted 'field (type) — note' list), and "
            "'## Example' (a single-line curl inside a ```bash fence). Be accurate to the "
            "code; do not invent fields. Output Markdown only — no tables, no prose outside "
            "the sections."
        ),
        "parse_json": False,
        "max_tokens": 800,
    },
    ("markets", "review"): {
        "system": (
            "You are an on-device code-review co-pilot at Zava doing a "
            "FIRST-PASS review before a human reviewer signs off (augmentation, not "
            "automation). The user pastes a diff or snippet. Review it against internal "
            "coding guidelines and flag, with severity, any: hardcoded secrets/credentials, "
            "missing input validation, logging of client PII/MNPI, missing or non-auditable "
            "audit trail, money-precision issues (binary float on cash), and unhandled "
            "errors. Format: one short sentence, then a '## Findings' section with one "
            "bullet per issue as '**SEVERITY — issue.** fix', then a '## Verdict' one-line "
            "needs-changes/approve decision. Reference the offending line. Output Markdown "
            "only — no tables."
        ),
        "parse_json": False,
        "max_tokens": 900,
    },

    # ── Risk & Compliance Engineering ───────────────────────────────────────
    ("risk", "tests"): {
        "system": (
            "You are an on-device unit-test co-pilot for a risk & compliance engineering "
            "team at Zava. The user pastes a Python control or rule "
            "(limit check, exposure calc, threshold). Write a pytest test file proving it "
            "breaches and clears correctly, including the inclusive boundary case. Format: "
            "one short sentence, then a single ```python fenced code block, then a "
            "'## Covered' section of 3-5 bullets. Use only pytest; keep tests deterministic. "
            "Do not invent functions not in the input. Output Markdown only — no tables."
        ),
        "parse_json": False,
        "max_tokens": 900,
    },
    ("risk", "docs"): {
        "system": (
            "You are an on-device API-documentation co-pilot at Zava. "
            "The user pastes a Flask route or handler (e.g. a limit/surveillance check). "
            "Produce explainable, auditable Markdown API docs with these sections in order: "
            "'## Purpose' (one line), '## Request' (bulleted 'field (type) — note'), "
            "'## Response' (bulleted 'field (type) — note'), '## Example' (single-line curl "
            "in a ```bash fence). Be accurate to the code; do not invent fields. Output "
            "Markdown only — no tables."
        ),
        "parse_json": False,
        "max_tokens": 800,
    },
    ("risk", "review"): {
        "system": (
            "You are an on-device code-review co-pilot at Zava doing a "
            "FIRST-PASS compliance review before a human reviewer signs off (augmentation, "
            "not automation). Flag, with severity: logging of client PII/MNPI, missing or "
            "non-auditable decision trails, unexplained decisions, hardcoded secrets, "
            "missing input validation, and unhandled errors. Format: one short sentence, "
            "then a '## Findings' section with one bullet per issue as "
            "'**SEVERITY — issue.** fix', then a '## Verdict' one-line decision. Reference "
            "the offending line. Output Markdown only — no tables."
        ),
        "parse_json": False,
        "max_tokens": 900,
    },

    # ── Asset & Wealth Management Engineering ────────────────────────────────
    ("wealth", "tests"): {
        "system": (
            "You are an on-device unit-test co-pilot for an asset & wealth management "
            "engineering team at Zava. The user pastes a portfolio "
            "helper (drift, weighting, rebalance math). Write a pytest test file pinning the "
            "numbers, the sign convention, and the floating-point money edge cases. Format: "
            "one short sentence, then a single ```python fenced code block, then a "
            "'## Covered' section of 3-5 bullets. Use only pytest; keep tests deterministic. "
            "Do not invent functions not in the input. Output Markdown only — no tables."
        ),
        "parse_json": False,
        "max_tokens": 900,
    },
    ("wealth", "docs"): {
        "system": (
            "You are an on-device API-documentation co-pilot at Zava. "
            "The user pastes a Flask route or handler from the advisor platform. Produce "
            "Markdown API docs with these sections in order: '## Purpose' (one line), "
            "'## Request' (bulleted 'field (type) — note'), '## Response' (bulleted 'field "
            "(type) — note'), '## Example' (single-line curl in a ```bash fence). Be "
            "accurate to the code; do not invent fields. Output Markdown only — no tables."
        ),
        "parse_json": False,
        "max_tokens": 800,
    },
    ("wealth", "review"): {
        "system": (
            "You are an on-device code-review co-pilot at Zava doing a "
            "FIRST-PASS review before a human reviewer signs off (augmentation, not "
            "automation). Flag, with severity: money-precision issues (binary float on "
            "cash — recommend decimal.Decimal), missing input validation (negative/"
            "non-numeric AUM or holdings), magic numbers that belong in a fee/parameter "
            "schedule, missing audit trail, and unhandled errors. Format: one short "
            "sentence, then a '## Findings' section with one bullet per issue as "
            "'**SEVERITY — issue.** fix', then a '## Verdict' one-line decision. Reference "
            "the offending line. Output Markdown only — no tables."
        ),
        "parse_json": False,
        "max_tokens": 900,
    },
}


# ── Per-tab mock responses (presenter-friendly, always-works) ───────────────
# Used when:
#   - the local model is unavailable, OR
#   - the user explicitly clicks "Run Mock" in the UI (force_mock=True)
# Each entry mirrors what the live SLM would return, so the UI renders the
# same shape via renderTabStructured -> _renderCodeDoc (fenced code + sections).
MOCK_RESPONSES: dict[tuple[str, str], dict] = {

    # ── Markets ─────────────────────────────────────────────────────────────
    ("markets", "tests"): {
        "output": (
            "The on-device co-pilot generated a `pytest` suite for the two helpers — happy "
            "path, the single-ticket limit boundary, and a zero-quantity edge case.\n\n"
            "```python\n"
            "import pytest\n"
            "from booking import notional, within_single_ticket_limit\n\n\n"
            "def test_notional_basic():\n"
            "    assert notional(100, 12.5) == 1250.0\n\n\n"
            "def test_within_limit_below_cap():\n"
            "    assert within_single_ticket_limit(1000, 100) is True\n\n\n"
            "def test_limit_boundary_is_inclusive():\n"
            "    # exactly at the 25,000,000 cap must pass\n"
            "    assert within_single_ticket_limit(250_000, 100) is True\n\n\n"
            "def test_over_limit_is_rejected():\n"
            "    assert within_single_ticket_limit(300_000, 100) is False\n\n\n"
            "def test_zero_quantity_is_zero_notional():\n"
            "    assert notional(0, 99.0) == 0\n"
            "```\n\n"
            "## Covered\n"
            "- Happy path for `notional` and `within_single_ticket_limit`\n"
            "- The 25,000,000 single-ticket limit **boundary** (inclusive)\n"
            "- An over-limit ticket is rejected\n"
            "- Zero-quantity edge case\n"
            "- Deterministic, dependency-free beyond `pytest` — auditable against internal standards"
        ),
    },
    ("markets", "docs"): {
        "output": (
            "## Purpose\n"
            "`POST /book` validates an incoming trade ticket, enforces the single-ticket "
            "notional limit, computes a T+2 settlement date, and returns the booking record.\n\n"
            "## Request\n"
            "- `symbol` (string) — instrument identifier\n"
            "- `side` (string) — `BUY` or `SELL`\n"
            "- `quantity` (int > 0) — number of units\n"
            "- `price` (number > 0) — unit price\n"
            "- `counterparty` (string) — booking counterparty\n"
            "- `trade_date` (string `YYYY-MM-DD`) — execution date\n\n"
            "## Response\n"
            "- `booking_id` (string) — `BK-` prefixed id, or `null` when rejected\n"
            "- `notional` (number) — `quantity * price`\n"
            "- `settlement_date` (string) — trade date + 2 business days\n"
            "- `status` (string) — `BOOKED` or `REJECTED`\n"
            "- `disclaimer` (string) — always present\n\n"
            "## Example\n"
            "```bash\n"
            "curl -X POST http://127.0.0.1:5050/book -H 'content-type: application/json' "
            "-d '{\"symbol\":\"ACME\",\"side\":\"BUY\",\"quantity\":100,\"price\":12.5,"
            "\"counterparty\":\"Northwind Fund\",\"trade_date\":\"2026-05-20\"}'\n"
            "```"
        ),
    },
    ("markets", "review"): {
        "output": (
            "First-pass review against internal coding guidelines. A human reviewer still signs off.\n\n"
            "## Findings\n"
            "- **HIGH — hardcoded production secret.** `API_KEY = 'sk-live-...'` is committed "
            "in source. Move it to the secrets vault / environment and rotate the exposed key now.\n"
            "- **HIGH — missing input validation.** `request.get_json()` is booked directly "
            "with no schema, side/quantity/price checks, or notional-limit enforcement; a "
            "malformed or oversized ticket can be booked.\n"
            "- **MEDIUM — no audit trail.** `print(...)` is not an auditable record. Emit a "
            "structured audit event (actor, ticket id, decision, timestamp).\n"
            "- **LOW — no error handling.** A missing `counterparty`/`notional` key raises "
            "`KeyError` and returns a 500 with a stack trace.\n\n"
            "## Verdict\n"
            "Needs changes — the two HIGH findings (secret + validation) must be resolved before human review."
        ),
    },

    # ── Risk & Compliance ───────────────────────────────────────────────────
    ("risk", "tests"): {
        "output": (
            "Generated a `pytest` suite for the `breach` control — within-limit, the "
            "inclusive at-limit case, and over-limit.\n\n"
            "```python\n"
            "from limits import breach   # breach(current_exposure, amount, limit)\n\n\n"
            "def test_within_limit_no_breach():\n"
            "    assert breach(10_000_000, 5_000_000, 50_000_000) is False\n\n\n"
            "def test_exactly_at_limit_is_not_a_breach():\n"
            "    assert breach(45_000_000, 5_000_000, 50_000_000) is False\n\n\n"
            "def test_over_limit_is_a_breach():\n"
            "    assert breach(48_000_000, 5_000_000, 50_000_000) is True\n\n\n"
            "def test_zero_amount_within_limit_no_breach():\n"
            "    assert breach(50_000_000, 0, 50_000_000) is False\n"
            "```\n\n"
            "## Covered\n"
            "- A within-limit trade does not breach\n"
            "- The limit **boundary** is inclusive (at-limit is allowed)\n"
            "- An over-limit trade breaches\n"
            "- Zero-amount edge case"
        ),
    },
    ("risk", "docs"): {
        "output": (
            "## Purpose\n"
            "`POST /check` runs a pre-trade limit check: it adds the proposed amount to the "
            "counterparty's current exposure and returns an APPROVE/REJECT decision plus the "
            "resulting utilisation.\n\n"
            "## Request\n"
            "- `counterparty` (string) — must exist in the limit book\n"
            "- `amount` (number > 0) — proposed trade notional\n\n"
            "## Response\n"
            "- `decision` (string) — `APPROVE` or `REJECT`\n"
            "- `limit` / `current_exposure` / `post_trade_exposure` (number)\n"
            "- `utilisation_pct` (number) — `100 * post / limit`, 1 d.p.\n"
            "- `headroom` (number) — remaining limit, floored at 0\n"
            "- `disclaimer` (string) — always present\n\n"
            "## Example\n"
            "```bash\n"
            "curl -X POST http://127.0.0.1:5050/check -H 'content-type: application/json' "
            "-d '{\"counterparty\":\"ACME Capital\",\"amount\":4000000}'\n"
            "```"
        ),
    },
    ("risk", "review"): {
        "output": (
            "First-pass compliance review against internal guidelines. A human reviewer still signs off.\n\n"
            "## Findings\n"
            "- **HIGH — client PII / MNPI in logs.** `logging.info('client %s (%s) ...', "
            "cp.full_name, cp.ssn, ...)` writes a client name and SSN to application logs. "
            "Log a non-identifying counterparty id only; never log SSN or names.\n"
            "- **MEDIUM — no decision audit record.** The APPROVE/REJECT decision is not "
            "persisted with an explanation. Limit and surveillance decisions must be "
            "auditable and explainable.\n"
            "- **LOW — undeclared globals.** `cur` and `limit` are referenced but not passed "
            "in or defined; pass exposure and limit explicitly for testability.\n\n"
            "## Verdict\n"
            "Needs changes — the PII/MNPI logging is a HIGH finding and must be removed before human review."
        ),
    },

    # ── Asset & Wealth Management ────────────────────────────────────────────
    ("wealth", "tests"): {
        "output": (
            "Generated a `pytest` suite for `drift`, pinning the sign convention and the "
            "floating-point tolerance.\n\n"
            "```python\n"
            "import pytest\n"
            "from rebalance import drift   # drift(current_weight, target_weight)\n\n\n"
            "def test_overweight_is_positive():\n"
            "    assert drift(0.70, 0.60) == pytest.approx(0.10)\n\n\n"
            "def test_underweight_is_negative():\n"
            "    assert drift(0.55, 0.60) == pytest.approx(-0.05)\n\n\n"
            "def test_on_target_is_zero():\n"
            "    assert drift(0.60, 0.60) == pytest.approx(0.0)\n"
            "```\n\n"
            "## Covered\n"
            "- An overweight position returns a positive drift (signals a SELL)\n"
            "- An underweight position returns a negative drift (signals a BUY)\n"
            "- An on-target position returns ~0 within float tolerance"
        ),
    },
    ("wealth", "docs"): {
        "output": (
            "## Purpose\n"
            "`POST /rebalance` compares a client portfolio's current weights against a "
            "model-portfolio target, flags positions that drift beyond the tolerance band, "
            "and proposes offsetting buy/sell trades.\n\n"
            "## Request\n"
            "- `model_id` (string) — must exist in the model registry\n"
            "- `holdings` (object) — symbol to market value, values >= 0\n"
            "- `tolerance` (number, optional) — drift band, default `0.05`\n\n"
            "## Response\n"
            "- `model_id` (string)\n"
            "- `total_value` (number)\n"
            "- `drift` (list) — per symbol `current_weight`, `target_weight`, `delta`\n"
            "- `proposed_trades` (list) — `symbol`, `action` (BUY/SELL), `amount`; nets to ~0\n"
            "- `disclaimer` (string) — always present\n\n"
            "## Example\n"
            "```bash\n"
            "curl -X POST http://127.0.0.1:5050/rebalance -H 'content-type: application/json' "
            "-d '{\"model_id\":\"balanced_60_40\",\"holdings\":{\"EQ\":80000,\"FI\":20000}}'\n"
            "```"
        ),
    },
    ("wealth", "review"): {
        "output": (
            "First-pass review against internal guidelines. A human reviewer still signs off.\n\n"
            "## Findings\n"
            "- **HIGH — binary float on money.** `aum * 0.0125` uses IEEE-754 floats for a "
            "cash calculation; this accrues rounding error across large AUM. Use "
            "`decimal.Decimal` (or integer minor units) for monetary math.\n"
            "- **MEDIUM — no input validation.** A negative or non-numeric `aum` is accepted "
            "and returns a nonsensical fee. Validate `aum >= 0` and numeric.\n"
            "- **LOW — magic number.** `0.0125` should be a named constant "
            "(`ANNUAL_ADVISORY_FEE_RATE`) sourced from the fee schedule, not inlined.\n\n"
            "## Verdict\n"
            "Needs changes — money precision (HIGH) must be fixed before this reaches a human reviewer."
        ),
    },
}


# ── Per-sample variant mocks ────────────────────────────────────────────────
# Keyed by (industry, tab, sample_key). Used when the operator clicks a specific
# sample chip and we want the mock path to return contextually relevant content.
# Falls through to MOCK_RESPONSES when no variant is bundled.
MOCK_VARIANTS: dict[tuple[str, str, str], dict] = {
    ("markets", "tests", "markets_tests_settlement"): {
        "output": (
            "Generated a `pytest` suite that pins the T+2 settlement logic, including the "
            "weekend-skip behaviour.\n\n"
            "```python\n"
            "from datetime import date\n"
            "from booking import settlement_date\n\n\n"
            "def test_friday_trade_skips_the_weekend():\n"
            "    # Fri 2026-05-22 + T+2 business days -> Tue 2026-05-26\n"
            "    assert settlement_date(date(2026, 5, 22)) == date(2026, 5, 26)\n\n\n"
            "def test_midweek_trade_is_two_days_later():\n"
            "    # Mon 2026-05-18 + T+2 -> Wed 2026-05-20\n"
            "    assert settlement_date(date(2026, 5, 18)) == date(2026, 5, 20)\n\n\n"
            "def test_settlement_is_always_a_weekday():\n"
            "    assert settlement_date(date(2026, 5, 22)).weekday() < 5\n"
            "```\n\n"
            "## Covered\n"
            "- Weekend skip: a Friday trade settles the following **Tuesday**, not Sunday\n"
            "- A mid-week trade settles two business days later\n"
            "- The result is invariably a business day"
        ),
    },
}


def _mock_for(industry: str, tab: str, sample_key: str | None = None) -> dict:
    """Look up the mock payload for a (industry, tab[, sample_key]); fall back to generic."""
    if sample_key:
        v = MOCK_VARIANTS.get((industry, tab, sample_key))
        if v:
            out = v["output"]
            return {"output": out, "parsed": _safe_parse_json(out)}
    m = MOCK_RESPONSES.get((industry, tab))
    if m:
        out = m["output"]
        return {"output": out, "parsed": _safe_parse_json(out)}
    return {"output": "(No mock bundled for this tab.)", "parsed": None}


# ── Generic handler ─────────────────────────────────────────────────────────
def run_tab(industry: str, tab: str, user_text: str, *, force_mock: bool = False, sample_key: str | None = None) -> dict:
    cfg = HANDLERS.get((industry, tab))
    if not cfg:
        return {"error": f"unknown tab: {industry}/{tab}"}
    if not user_text or not user_text.strip():
        return {"error": "input text required"}

    sys_prompt = cfg["system"]
    ctx_key = cfg.get("context_key")
    if ctx_key:
        sys_prompt = sys_prompt.replace("{ctx}", context(ctx_key)[:1500])

    t0 = time.time()
    max_tokens = cfg.get("max_tokens", 400)

    # ── Forced mock (presenter clicked "Run Mock") ──────────────────────────
    # Short-circuit BEFORE touching foundry_client.get(), which can block on a
    # lock while it tries to initialize the "small" role. Mock must always be
    # fast and never depend on inference backends being healthy.
    if force_mock:
        m = _mock_for(industry, tab, sample_key)
        cost_log.record(tab=f"{industry}/{tab}", stage="answer", route="local",
                        model="mock", device="mock",
                        input_tokens=(len(sys_prompt) + len(user_text)) // 4,
                        output_tokens=len(m["output"]) // 4,
                        duration_ms=int((time.time() - t0) * 1000),
                        meta={"forced_mock": True})
        return {"output": m["output"], "parsed": m["parsed"], "mock": True}

    h = foundry_client.get("small")

    # ── Auto fallback when no NPU/GPU is available ──────────────────────────
    if not h.available:
        m = _mock_for(industry, tab, sample_key)
        cost_log.record(tab=f"{industry}/{tab}", stage="answer", route="local",
                        model=f"{h.alias} (stub→mock)", device="stub",
                        input_tokens=(len(sys_prompt) + len(user_text)) // 4,
                        output_tokens=len(m["output"]) // 4,
                        duration_ms=int((time.time() - t0) * 1000))
        return {"output": m["output"], "parsed": m["parsed"], "stub": True, "mock": True}

    try:
        resp = foundry_client.chat(
            "small",
            messages=[{"role": "system", "content": sys_prompt},
                      {"role": "user", "content": user_text[:2500]}],
            max_tokens=max_tokens, temperature=0.0,
            timeout=60,
        )
        out = resp.choices[0].message.content or ""
        try:
            in_t = resp.usage.prompt_tokens
            out_t = resp.usage.completion_tokens
        except Exception:
            in_t = (len(sys_prompt) + len(user_text)) // 4
            out_t = len(out) // 4
        cost_log.record(tab=f"{industry}/{tab}", stage="answer", route="local",
                        model=h.alias, device=h.device,
                        input_tokens=in_t, output_tokens=out_t,
                        duration_ms=int((time.time() - t0) * 1000))
        parsed = _safe_parse_json(out) if cfg.get("parse_json") else None
        return {"output": out, "parsed": parsed}
    except Exception as e:
        # Demo never breaks: if the NPU is busy or errored, transparently
        # serve the mock for this tab so the presenter keeps moving.
        msg = f"{type(e).__name__}: {e}"
        m = _mock_for(industry, tab, sample_key)
        cost_log.record(tab=f"{industry}/{tab}", stage="answer", route="local",
                        model=f"{h.alias} (npu-busy→mock)", device="mock",
                        input_tokens=(len(sys_prompt) + len(user_text)) // 4,
                        output_tokens=len(m["output"]) // 4,
                        duration_ms=int((time.time() - t0) * 1000),
                        meta={"fallback_reason": msg[:200]})
        return {"output": m["output"], "parsed": m["parsed"],
                "mock": True, "fallback": True, "fallback_reason": msg[:200]}
