# Zava AI Code Platform — Full Show (~10 minutes)

A single keynote flow: three engineering domains, nine on-device dev tools, and
the Hybrid Code-Gen Factory finale. The thesis throughout: **Zava's Zava AI
Platform pattern — a governed developer co-pilot where code stays on the device,
augmenting engineers rather than replacing them.**

> Placeholder/sample-code only — Zava is a fictional company used as sample-code branding
> All code and figures synthetic. Not investment advice.

## Pre-flight

- `.\run.bat` (or `DEMO_MOCK=1` first for a laptop-only run). Browse to
  `http://localhost:5000`. **Shift + R** to zero the cost ticker.
- Use **Run Live (NPU)** when hardware is warm; **Run Mock** is the always-works
  safety net and is visually identical.

---

## Beat 0 — Cold open (0:00–0:40)

Open on the **Cost Dashboard** (empty).

> "Every line of code Zava writes is sensitive. So the rule is simple: the
> work that truly needs the frontier goes to the frontier; everything else runs
> on the device. Watch the meter — let's see how little a fully private
> developer co-pilot costs."

## Beat 1 — Markets · Unit-Test Generator (0:40–1:40)

Domain → **Markets / Trading**. Sample chip **"Notional + limit check"** →
**Run**. A `pytest` suite streams, pinning the inclusive single-ticket limit.

> "Trading-desk code in, a real test file out — on the NPU, auditable against
> internal standards. It pinned the limit boundary, not just the happy path."

## Beat 2 — Markets · API Doc Writer (1:40–2:20)

Same domain → **API Doc Writer**, sample **"/book route"** → **Run**.

> "Purpose, request/response, a working curl — straight from the handler."

## Beat 3 — Markets · Code Review (2:20–3:10)

→ **Code Review & Compliance**, sample **"Order-booking endpoint"** → **Run**.

> "First-pass review: it flagged a hardcoded prod secret and missing validation
> as HIGH — before a human ever opened the PR."

## Beat 4 — Risk · Compliance Review (3:10–4:10)

Domain → **Risk & Compliance** → **Code Review**, sample **"Limit-check + PII
logging"** → **Run**.

> "Here's the governance hook: it caught a client SSN in a log line and a
> missing audit trail. That's regulation-as-code, on-device."

## Beat 5 — Risk · Control-Test + Docs (4:10–5:00)

Quickly run **Control-Test Generator** (breach control) and **API Doc Writer**
(/check). Two tabs, ~20 seconds each.

> "Same co-pilot, same machine — controls tested and documented."

## Beat 6 — Wealth · Unit-Test + Review (5:00–6:00)

Domain → **Asset & Wealth Mgmt**. Run **Unit-Test Generator** (drift), then
**Code Review** on the advisory-fee snippet.

> "It flagged binary float on money as HIGH and told us to use Decimal — the
> kind of bug that silently mis-bills clients at scale."

## Beat 7 — Wealth · Client-API Docs (6:00–6:40)

→ **Client-API Doc Writer**, sample **"/rebalance route"** → **Run**.

> "Advisor-platform docs, generated and private. Nine tools, three domains, one
> NPU — and the meter has barely moved."

## Beat 8 — The payoff (6:40–7:20)

Open the **Cost Dashboard**.

> "Every generation so far: effectively free, and none of it left the device.
> Now multiply by thousands of engineers, every day. That's the productivity
> case — without the data-exfiltration risk."

## Beat 9 — Hybrid Code-Gen Factory (7:20–9:30)

Open **Hybrid Code-Gen Factory**. Pick **`trade_booking_api`** → **Run Live
(Hybrid · NPU)**.

Narrate the pipeline lighting up:

> "The Azure frontier is the control plane — it drafts the plan. Then it hands
> off: the **GPU** writes the scaffold and code, the **NPU** writes the tests
> and docs. A complete, runnable Flask service — booking, T+2 settlement, a
> notional limit, and passing tests."

*Click* **⬇ Download project zip**.

> "That's a real project on disk. Then **Replay as cloud-only** —"

*Click* **Replay as cloud-only**. Point at the jump in projected spend.

> "— same output, but every stage on the frontier. The hybrid run is a fraction
> of the cost and none of the code left the building."

## Beat 10 — Close (9:30–10:00)

> "Markets, Risk, Wealth. Nine dev tools and a full code-gen factory. One
> Copilot+ PC, governed, private, and cheap. Augmentation, not automation —
> the Zava AI Platform pattern, end to end."

---

## Recovery

- **Any live run stalls** → **Run Mock**; identical output, ~instant.
- **Pipeline looks stuck** → each stage has a hard budget and falls back to a
  canned project automatically; keep narrating.
- **Reset** → **Shift + R** zeroes the cost ticker between takes.
