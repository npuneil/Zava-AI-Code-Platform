# Zava · Zava AI Code Platform — Demo Scripts

Presenter walkthroughs for the on-device developer co-pilot. Each per-domain
script is a 60–90 second beat sheet that opens on a **dev tool** (code in →
on-device SLM → generated tests / docs / review) and lands on the **cost
dashboard payoff**. The **Hybrid Code-Gen Factory** is the deep-dive finale.

> Zava is a fictional company used as sample-code branding — any resemblance to real
> companies is coincidental. All code and figures are synthetic. Not investment advice.

## Pre-flight checklist (once per session)

1. Open PowerShell in `C:\Users\neilmisak\ai-tour-houston-codegen-factory`.
2. Launch:
   ```powershell
   .\run.bat
   ```
   For a laptop-only dry run with no NPU model load, set `DEMO_MOCK=1` first.
3. Browse to `http://localhost:5000`. Wait for the silicon pill to read
   **"NPU + GPU live"** (or "mock" if mocked).
4. Press **Shift + R** to reset the cost dashboard before going live.

## Reset between demos

- **Shift + R** clears the cost dashboard counters.
- Switching engineering domain resets the dev-tool input/response. No refresh needed.
- Every tab has a **Run Mock** button — always ~instant, regardless of NPU state.

## Script index

| File | Domain | Hero tab | Length |
|---|---|---|---|
| **`full_show.md`** | **All three + factory** | **10-beat flow** | **~10 min** |
| `markets.md` | Markets / Trading | Unit-Test Generator | 60–90 sec |
| `risk.md` | Risk & Compliance | Code Review & Compliance | 60–75 sec |
| `wealth.md` | Asset & Wealth Mgmt | API Doc Writer | 60–75 sec |

## Suggested running order

For a full keynote slot use `full_show.md`. For shorter slots run the
per-domain scripts:

1. **Markets** — clearest "code never leaves the desk" story; unit tests land fast.
2. **Risk** — the compliance review (PII/MNPI, audit trail) is the governance hook.
3. **Wealth** — fastest; the money-precision finding is a great closer.

Back-to-back the three take **≈ 4 minutes**, leaving ~1 minute for the
cost-dashboard payoff and the code-gen factory teaser.
