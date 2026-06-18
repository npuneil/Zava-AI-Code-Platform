# Zava · AI Code Platform 🏦

A showcase application demonstrating an **on-device + hybrid AI developer co-pilot
for financial services**, running on a **Copilot+ PC NPU + iGPU** via **Microsoft
Foundry Local**. It tells one story — *the work that has to be on the frontier
stays on the frontier; everything else runs on the device* — across three
engineering domains on the same silicon, with a hero **Hybrid Code-Gen Factory**
that stamps out a real, downloadable financial-services microservice. No source
code leaves the device.

**Zava** is a fictional financial-services firm used purely as sample-code
branding. There is no real "Zava" bank, and nothing here is affiliated with any
real institution.

Optimized for **Intel Core Ultra (AI Boost NPU + Arc iGPU)** with **Qwen 2.5
Coder** on the GPU for scaffold/code and **Phi-4-mini** on the NPU for tests/docs,
through **Foundry Local / OpenVINO GenAI**. **Snapdragon X / QNN** is auto-detected.
Every path has a deterministic mock fallback, so the demo never dead-ends and runs
on any Python-capable machine with no model loaded.

Built around a single thesis: **a developer co-pilot can do boilerplate, tests,
docs, and first-pass review on-device — augmentation, not automation — keeping
code and IP inside the firm.** A live cost ticker compares **hybrid actual vs
cloud-only equivalent** in real time as you walk the tabs, so the savings number
tells itself.

## On-Device AI Prototypes & Sample Code

### Overview

This repository contains prototypes, demos, and sample code that illustrate
patterns for building on-device AI solutions in a financial-services software
engineering setting. The content is provided for educational and demonstration
purposes only to help developers explore ideas and implementation approaches.

This repository does not contain Microsoft products and is not a supported or
production-ready offering. "Zava" is a fictitious brand used as sample-code
branding and is not affiliated with any real bank, broker-dealer, asset manager,
or financial institution.

### Prototype & Sample Code Disclosure

- All code and demos are experimental prototypes or samples.
- They may be incomplete, change without notice, or be removed at any time.
- The contents are provided "as-is," without warranties or guarantees of any kind.

### No Product, Performance, or Business Claims

- This repository makes no claims about performance, accuracy, productivity,
  efficiency, cost savings, reliability, or security.
- Any example outputs, screenshots, logs, **cost figures, savings percentages, or
  token-spend projections** are illustrative only and should not be interpreted as
  typical or expected results. The "$1 vs $0.20 per project" cost narrative is a
  working hypothesis for discussion, computed against tunable constants in
  `pricing.py`, not a benchmark.

### AI Output Variability

- AI and machine-learning outputs may be non-deterministic, incomplete, or
  incorrect.
- Example outputs shown here are not guaranteed and may vary across runs, devices,
  or environments. **Generated code must be reviewed by a human before any use.**

### Responsible AI Considerations

- These samples are intended to demonstrate technical patterns, not validated AI
  systems.
- Developers are responsible for evaluating fairness, reliability, privacy,
  accessibility, and safety before using similar approaches in real applications.
- Do not deploy AI solutions based on this code without appropriate testing, human
  oversight, and safeguards.

### No Professional Advice

This demo includes modules that resemble trade booking, counterparty limit checks,
portfolio rebalancing, and code-review/compliance workflows. **Nothing produced by
this application constitutes financial, investment, trading, risk, accounting,
legal, compliance, or KYC/AML advice.** It is illustrative output from a small
language model running on a developer's laptop. Real financial-services operations
remain bound by applicable laws and regulations. Operators must apply human review,
appropriate authority to act, and discipline-specific safeguards before any use that
touches real markets, real counterparties, real client accounts, or real
transactions.

### Data & Fictitious Content

- **Zava is a fictitious financial-services firm used purely for illustration.** Any
  counterparties, portfolios, tickers, trades, limits, rates, fees, or scenarios in
  this demo are fictitious.
- The sample code snippets, specs, and generated projects are synthetic teaching
  examples (including a deliberately-flawed snippet used to demonstrate the code
  reviewer — the `sk-live-...` string in the sample is a fake placeholder, not a
  real secret).
- Do not paste real client PII, MNPI, trade records, source code, or other
  confidential data into the demo.

### Third-Party Components

- The repository references third-party libraries and tools (including Foundry
  Local, OpenVINO, ONNX Runtime, Qwen 2.5 Coder, Phi-4-mini, Flask, the OpenAI
  Python SDK, and others).
- Use of those components is subject to their respective licenses and terms.

### No Endorsement / No Affiliation

This is an independent reference demo. Use of any vendor or product name (including
but not limited to Microsoft, Azure, Azure OpenAI, Intel, Qualcomm, Foundry Local,
OpenVINO, ONNX Runtime, Qwen, Phi-4-mini) is for descriptive context only and does
not imply affiliation, sponsorship, or endorsement. "Zava" is a fictitious brand
used for illustration; any resemblance to a real company is coincidental.

### No Support

The repository owner does not provide support, SLAs, or warranties for the contents
of this repository.

### Summary

By using this repository, you acknowledge that it contains illustrative prototypes
and sample code only, not supported or production-ready software, and that any use
of it in a real financial-services, commercial, or operational setting is solely at
your own risk and subject to your own legal, regulatory, and operational duties.

---

## Three engineering domains × three on-device dev tools

Every experience is a **DEMO**. Each domain exposes the same three Case-Study dev
tools (paste a snippet → the local SLM returns the artifact):

| Domain | `id` | On-device dev tools |
|---|---|---|
| 📈 Markets / Trading Engineering | `markets` | Unit-Test Generator · API Doc Writer · Code Review & Compliance |
| 🛡 Risk & Compliance Engineering | `risk` | Control-Test Generator · API Doc Writer · Code Review & Compliance |
| 💼 Asset & Wealth Mgmt Engineering | `wealth` | Unit-Test Generator · Client-API Doc Writer · Code Review & Compliance |

The local **Phi-4-mini** SLM returns a pytest suite, Markdown API docs, or a
first-pass review against internal coding guidelines (secrets, input validation,
PII/MNPI logging, audit trails, money precision). **Augmentation, not automation —
a human still signs off.**

### Hero: the Hybrid Code-Gen Factory

Pick a financial-services **service spec** and the pipeline stamps out a real,
downloadable Flask project:

```
Spec → Plan (Azure frontier, mocked) → Scaffold (GPU) → Code (GPU) → Tests (NPU) → Docs (NPU)
```

| Spec `id` | Service |
|---|---|
| `trade_booking_api` | Trade booking + T+2 settlement, single-ticket notional limit (Markets) |
| `counterparty_limit_api` | Pre-trade counterparty exposure / limit check (Risk) |
| `portfolio_rebalance_api` | Model-portfolio drift + rebalance proposal (Asset & Wealth Mgmt) |

A live cost ticker compares **hybrid on-device actual vs cloud-only frontier**
spend as you run. All figures are illustrative and tunable in `pricing.py`.

## Hardware & models

- **Intel Core Ultra (AI Boost NPU + Arc iGPU)**; **Snapdragon X / QNN** auto-detected.
- **Qwen 2.5 Coder** on GPU for scaffold/code, **Phi-4-mini** on NPU for tests/docs,
  via **Foundry Local / OpenVINO GenAI**.
- Deterministic mock fallback everywhere — runs on any Python-capable machine.

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
.\run.bat
```

Open <http://127.0.0.1:5000>. Override the port with `$env:PORT="9000"` before launch.

- **Live inference** uses Foundry Local on a Copilot+ PC. Set `DEVICE_PREFERENCE=NPU`
  or `DEVICE_PREFERENCE=GPU` to bias silicon selection.
- **Mock-only** (no hardware): set `DEMO_MOCK=1` to skip all model loading; every tab
  and the code-gen pipeline still stream polished, deterministic output.

## Smoke test

```powershell
# mock-only, no Foundry needed:
.\smoke_test.ps1 -SkipLive
```

Hits `/health`, `/industries`, `/codegen/specs`, the Zava sample inputs, every
consumer tab (mock), and a mock code-gen run.

## Architecture

```
Browser → Flask app.py (localhost:5000)
            ├──→ mock_azure.py              (frontier control plane — planner/reviewer)
            ├──→ foundry_client.get('coder')   →  Qwen 2.5 Coder  on GPU
            ├──→ foundry_client.get('small')   →  Phi-4-mini      on NPU
            ├──→ codegen/pipeline.py        (Plan→Scaffold→Code→Tests→Docs + FALLBACKS)
            ├──→ industries/handlers.py     (9 dev-tool system prompts + mocks)
            └──→ cost_log.py                (SSE cost stream)
```

| File | Purpose |
|---|---|
| `app.py` | Single-file Flask app + inline HTML/CSS/JS |
| `foundry_client.py` | Silicon detect + per-role SLM handles (GPU `coder`, NPU `small`) |
| `mock_azure.py` | Deterministic mock frontier (control plane) |
| `pricing.py` | Frontier-model catalog + per-stage cloud-equivalent estimates |
| `cost_log.py` | In-memory cost event log + SSE stream |
| `codegen/pipeline.py` | Hybrid pipeline; per-spec `FALLBACKS` registry |
| `codegen/specs/*.json` | One service spec (+ build plan) per domain |
| `industries/industries.json` | Domain registry + dev-tool tab configs |
| `industries/handlers.py` | `HANDLERS` + `MOCK_RESPONSES` per `(domain, tab)` |
| `demo_data/<domain>/*.txt` | Synthetic code snippets for the sample chips |

> **Dormant:** the legacy vision/imaging, Whisper/audio, and Manufacturing modules
> (`vision_client.py`, `phi35_vision_client.py`, `whisper_client.py`, `ov_engine.py`,
> `manufacturing/`) remain in the tree but are no longer referenced by
> `industries.json`, so their tabs/routes are unreachable.

## Related repos

- `npuneil/zava-bank-edge-ai-demo` — Zava Bank on-device + hybrid retail-banking showcase.
- `npuneil/Zava-Medical-Local-AI-Showcase` — Zava Medical healthcare edition.
- `npuneil/Surface-Local-AI-Showcase` — the multi-industry Surface parent showcase.
