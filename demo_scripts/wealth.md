# Asset & Wealth Mgmt — API Doc Writer (60–75 seconds)

**Setup**: Engineering domain → **Asset & Wealth Mgmt Eng.** Select the
**Client-API Doc Writer** tab. Click the **"/rebalance route"** sample chip to
load a Flask handler from the advisor platform.

---

## Beat 1 — Frame the stakes (0:00–0:10)

> "The advisor-platform team integrates against dozens of internal services.
> Documentation is always the bottleneck. Let's fix that on-device."

## Beat 2 — Generate the docs (0:10–0:35)

*Click* **Run Live (NPU)** (or **Run Mock**).

The model emits clean Markdown: **Purpose**, **Request**, **Response**, and a
ready-to-paste **curl** example — accurate to the handler, nothing invented.

> "Purpose, request and response shapes, and a working curl — straight from
> the code, on the NPU. New engineers onboard against this in minutes."

## Beat 3 — Tie tools together (0:35–0:55)

> "Same domain, same machine: the **Unit-Test Generator** pins the rebalance
> math, **Review** flags float-on-money, and this writes the docs. One
> co-pilot, the whole inner loop."

## Beat 4 — Land the payoff (0:55–1:15)

*Glance at the cost ticker.*

> "Free, private, and instant. That's the Zava AI Platform: augmentation across
> every engineering team, with the code staying inside the firm."

---

## If something breaks

- **No NPU** → **Run Mock**; the docs are identical.
- **Then go to the factory** → close on the **Hybrid Code-Gen Factory** with
  `portfolio_rebalance_api` to show the whole service generated end-to-end.
