# Markets / Trading — Unit-Test Generator (60–90 seconds)

**Setup**: Engineering domain → **Markets / Trading Eng.** First tab
(Unit-Test Generator) is selected. Click the **"Notional + limit check"**
sample chip so a trading-desk helper drops into the editor.

---

## Beat 1 — Frame the stakes (0:00–0:10)

> "This is a trading-desk helper — notional and the single-ticket limit.
> Zava's engineers can't paste this into a public AI. So we don't.
> It runs on the desk."

## Beat 2 — Generate on-device (0:10–0:35)

*Click* **Run Live (NPU)** (or **Run Mock** for a guaranteed instant run).

The local **Phi-4-mini** streams a `pytest` suite — happy path, the inclusive
**25,000,000 limit boundary**, and a zero-quantity edge case.

> "That's a real test file, generated on the NPU. No API key, no code on the
> wire, and it's auditable against our internal coding standards."

## Beat 3 — Show the boundary thinking (0:35–0:55)

Point at `test_limit_boundary_is_inclusive`.

> "It didn't just test the happy path — it pinned the limit boundary, which
> is exactly the bug a tired engineer ships on a Friday."

Optionally switch to the **"T+2 settlement date"** sample chip and re-run to
show it reasoning about the weekend-skip logic.

## Beat 4 — Land the payoff (0:55–1:15)

*Glance at the cost ticker.*

> "Every one of those generations was effectively free and fully private.
> Multiply by thousands of engineers, every day — that's the Zava AI Platform
> thesis: augmentation, on-device, governed."

---

## If something breaks

- **SLM stalls / no NPU** → click **Run Mock**; the suite is identical.
- **Wrong sample loaded** → re-click the sample chip; the editor repopulates.
