# CLAUDE.md — Project Guidelines

## Overview

**Zava AI Code Platform** (placeholder/sample-code only — Zava is a fictional
financial-services firm used as sample-code branding). A single-file Flask app: a
hybrid, on-device **developer co-pilot** showing how a bank accelerates software
development with generative AI (the "Zava AI Platform" pattern).

Two stories:

1. **Hybrid Code-Gen Factory** (hero) — Azure frontier as the control plane (mocked);
   local SLMs on **GPU and NPU** do the heavy lifting (GPU for scaffold/code, NPU for
   tests/docs). One pipeline, three financial-services service specs.
2. **On-device dev tools** — 3 per engineering domain, 9 total: Unit-Test Generator,
   API Doc Writer, and Code Review & Compliance. All powered by the `small` SLM (Phi-4-mini)
   via Foundry Local, with deterministic mock fallback.

All code, specs, counterparties, portfolios, and figures are **synthetic**.

## Architecture

```
Browser  →  Flask app.py (localhost:5000)
              ├──→ mock_azure.py            (frontier control plane: planner + reviewer)
              ├──→ foundry_client.get('coder')   →  Qwen 2.5 Coder  on GPU
              ├──→ foundry_client.get('small')   →  Phi-4-mini      on NPU
              ├──→ cost_log.py              (SSE cost event log)
              └──→ industries/handlers.py   (9 dev-tool system prompts + mocks)
```

Every model call records a `cost_log.Event`.

## Three engineering domains (do not add a 4th without an explicit ask)

Domains live in `industries/industries.json`. Each has the **same three tab ids**
(`tests`, `docs`, `review`), domain-flavoured.

| Domain `id` | Label | Code-gen spec |
|---|---|---|
| `markets` | Markets / Trading Engineering | `trade_booking_api` |
| `risk` | Risk & Compliance Engineering | `counterparty_limit_api` |
| `wealth` | Asset & Wealth Mgmt Engineering | `portfolio_rebalance_api` |

Adding/removing a domain or tab means touching: `industries/industries.json`,
`HANDLERS` + `MOCK_RESPONSES` (+ optional `MOCK_VARIANTS`) in `industries/handlers.py`,
the `/sample/<key>` mapping in `app.py`, and `demo_data/<domain>/*.txt`. A new code-gen
spec also needs `codegen/specs/<id>.json`, `<id>.plan.json`, and a `_fallback_*()` in
`codegen/pipeline.py` wired into the `FALLBACKS` registry.

## Key files

| File | Purpose |
|------|---------|
| `app.py` | Single-file Flask app + inline HTML/CSS/JS |
| `foundry_client.py` | Silicon detect, lazy per-role handles (GPU `coder`, NPU `small`) |
| `mock_azure.py` | Deterministic mock frontier |
| `pricing.py` | USD constants + per-stage cloud-equivalent estimates |
| `cost_log.py` | In-memory event log + SSE stream |
| `codegen/pipeline.py` | Plan→Scaffold→Code→Tests→Docs; per-spec `FALLBACKS` registry |
| `codegen/specs/{trade_booking_api,counterparty_limit_api,portfolio_rebalance_api}.json` | One spec per domain |
| `industries/industries.json` | Domain registry + tab configs |
| `industries/handlers.py` | `HANDLERS` + `MOCK_RESPONSES` per `(domain, tab)`; generic route `POST /industry/<domain>/<tab>` |
| `demo_data/<domain>/*.txt` | Synthetic code snippets for the sample chips |

## Conventions

- **All model calls go through `foundry_client.chat(role, ...)` or `mock_azure.*`** — both
  record to `cost_log`; never call the OpenAI client directly from a route or the ticker will lie.
- **Consumer-tab output renders via `renderTabStructured` → `_renderCodeDoc`** (fenced
  ```code``` blocks + `## Header` cards). Keep tool outputs in that shape — code fences,
  `##` sections, and `-` bullets; **no markdown tables** (the renderer doesn't do tables).
- **Graceful degradation:** every tab falls back to `MOCK_RESPONSES[(domain, tab)]` when the
  SLM is unavailable or "Run Mock" is clicked; every spec falls back to its `FALLBACKS` entry.
  The demo never dead-ends. Set `DEMO_MOCK=1` to force mock-only (skips hardware load).
- **Three domains by design.** Tab ids are shared across domains (`tests`/`docs`/`review`).
- **UTF-8 at startup.** `run.bat` forces `chcp 65001` + `PYTHONIOENCODING=utf-8`.
- **Default port is 5000.** Override with `$env:PORT="9000"`.

## Branding

Zava **dark navy + yellow**: `--ai-blue #0A1F44`, `--zava-gold #FFD200`,
`--zava-amber #FFCC00`; per-domain accents set live by JS (`--accent`, `--accent-dim`):
markets yellow, risk blue `#4F86C6`, wealth teal `#2E9E8F`. Placeholder mark only
(`static/zava-mark.svg`) — Zava is fictional sample-code branding.

## Dormant (left importable, not referenced)

`vision_client.py`, `phi35_vision_client.py`, `whisper_client.py`, `ov_engine.py`,
`silicon_monitor.py`, and `manufacturing/` survive from the pre-reframe app. They are no
longer wired into `industries.json`, so their tabs/routes are unreachable. `manuf_sim.start()`
is commented out in `app.py`. Remove them only if you also drop their top-level imports.

## Demo notes

- Open on the **Markets** domain; walk `tests` → `docs` → `review` to show the three dev tools.
- Hero is the **Hybrid Code-Gen Factory** — pick a spec, **Run Mock** (always ~3s) or **Run
  Live (Hybrid · NPU)**, then **Replay as cloud-only**; download the generated project zip.
- Presenter hotkey **Shift+R** resets the cost ticker.

## Disclaimer

Zava is a fictional company used as sample-code branding — any resemblance to real
companies is coincidental. Synthetic data throughout. Not investment, trading, risk, or
legal advice. Cost figures are illustrative and tunable in `pricing.py`.
