# Risk & Compliance — Code Review & Compliance (60–75 seconds)

**Setup**: Engineering domain → **Risk & Compliance Eng.** Select the
**Code Review & Compliance** tab. Click the **"Limit-check + PII logging"**
sample chip — it loads a snippet that logs a client name and SSN.

---

## Beat 1 — Frame the stakes (0:00–0:10)

> "Compliance review can't be a bottleneck, but it also can't be skipped.
> This is a first-pass reviewer that runs before a human — on-device."

## Beat 2 — Run the review (0:10–0:35)

*Click* **Run Live (NPU)** (or **Run Mock**).

The model returns a **## Findings** list with severities:

- **HIGH** — client PII / MNPI in logs (name + SSN)
- **MEDIUM** — no auditable decision record
- **LOW** — undeclared globals

> "It caught the SSN in the log line — a HIGH finding — and the missing audit
> trail. That's the regulator's first two questions, answered before the PR
> reaches a human."

## Beat 3 — Reinforce the guardrail (0:35–0:55)

Point at the **## Verdict** card.

> "Augmentation, not automation. The verdict is 'needs changes' — a human
> still signs off. The model just makes sure nothing obvious slips through."

## Beat 4 — Land the payoff (0:55–1:15)

*Glance at the cost ticker.*

> "Private model, code never left the box, and the compliance reviewer scaled
> to every commit. That's risk engineering with AI leverage."

---

## If something breaks

- **No NPU** → **Run Mock**; findings are identical.
- **Want the money-precision angle** → switch domain to **Wealth → Review**.
