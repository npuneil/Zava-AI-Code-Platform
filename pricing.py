"""Token + USD pricing constants and helpers.

Two layers:

1. **Frontier-model catalog** — multiple Azure-OpenAI-class frontier models with
   different per-1k pricing. The demo lets you pick which one stars in the
   "cloud-only" cost projection. This is what makes the savings story *vary*
   across industries × frontier choices instead of a static 80/20.

2. **Per-stage cloud-equivalent estimates** — computed from token-budget hints
   in each spec's `complexity` block (see codegen/specs/*.json). A bigger spec
   = bigger frontier bill = different headline savings. Simple specs run
   against cheap models will produce smaller absolute savings; complex specs
   against premium models will produce big absolute savings. That's the point.

All USD numbers are illustrative-but-defensible (rough public Azure OpenAI
list rates as of mid-2026, rounded for narrative clarity). Tune the dicts
here in one place to retell the story.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Route = Literal["cloud", "local"]

# ── Frontier-model catalog ──────────────────────────────────────────────────
FRONTIER_MODELS: dict[str, dict] = {
    "gpt-5": {
        "label": "GPT-5 (frontier)",
        "tier": "premium",
        "in_per_1k":  0.01250,   # $12.50 / 1M input
        "out_per_1k": 0.03750,   # $37.50 / 1M output
    },
    "gpt-4.1": {
        "label": "GPT-4.1",
        "tier": "standard",
        "in_per_1k":  0.00500,
        "out_per_1k": 0.01500,
    },
    "gpt-4o": {
        "label": "GPT-4o",
        "tier": "standard",
        "in_per_1k":  0.00250,
        "out_per_1k": 0.01000,
    },
    "o3-mini": {
        "label": "o3-mini (reasoning)",
        "tier": "reasoning",
        "in_per_1k":  0.00110,
        "out_per_1k": 0.00440,
    },
    "gpt-4o-mini": {
        "label": "GPT-4o mini",
        "tier": "cheap",
        "in_per_1k":  0.00015,
        "out_per_1k": 0.00060,
    },
}

DEFAULT_FRONTIER = "gpt-4.1"


def frontier(model_id: str | None) -> dict:
    """Return the frontier-model config for `model_id`, falling back to default."""
    if not model_id or model_id not in FRONTIER_MODELS:
        model_id = DEFAULT_FRONTIER
    cfg = dict(FRONTIER_MODELS[model_id])
    cfg["id"] = model_id
    return cfg


def cloud_cost(in_tokens: int, out_tokens: int, frontier_id: str | None = None) -> float:
    """USD cost of a single frontier call."""
    m = frontier(frontier_id)
    return (in_tokens / 1000.0) * m["in_per_1k"] + (out_tokens / 1000.0) * m["out_per_1k"]


# ── Local SLM marginal cost ─────────────────────────────────────────────────
LOCAL_ELEC_PER_1K_TOKENS = 0.00005   # $0.05 per 1M tokens — symbolic


# ── Legacy per-stage cloud-equiv (used when a spec has no complexity block) ─
LEGACY_STAGE_CLOUD_EQUIV_USD = {
    "plan":     0.20,
    "scaffold": 0.20,
    "code":     0.30,
    "tests":    0.20,
    "docs":     0.10,
}


# ── Headline target numbers for the demo narrative ──
HYPOTHESIS_CLOUD_ONLY_USD = 1.00
HYPOTHESIS_HYBRID_USD = 0.20


@dataclass
class CostBreakdown:
    route: Route
    input_tokens: int
    output_tokens: int
    usd: float

    def to_dict(self) -> dict:
        return {
            "route": self.route,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "usd": round(self.usd, 6),
        }


def cost_for(route: Route, input_tokens: int, output_tokens: int,
             frontier_id: str | None = None) -> CostBreakdown:
    """USD cost of a single call. Frontier id is only used for the cloud route."""
    if route == "cloud":
        usd = cloud_cost(input_tokens, output_tokens, frontier_id)
    else:
        total = input_tokens + output_tokens
        usd = (total / 1000.0) * LOCAL_ELEC_PER_1K_TOKENS
    return CostBreakdown(route=route, input_tokens=input_tokens,
                         output_tokens=output_tokens, usd=usd)


def cloud_equivalent_for(local_breakdown: CostBreakdown,
                         frontier_id: str | None = None) -> CostBreakdown:
    """Project what the same workload would have cost on the cloud frontier."""
    return cost_for("cloud", local_breakdown.input_tokens, local_breakdown.output_tokens, frontier_id)


def cloud_equiv_for_stage(stage: str) -> float:
    """Legacy per-stage estimate (used only when no complexity block is present)."""
    return float(LEGACY_STAGE_CLOUD_EQUIV_USD.get(stage, 0.0))


def constants() -> dict:
    return {
        "frontiers": {fid: {"label": cfg["label"], "tier": cfg["tier"],
                            "in_per_1k": cfg["in_per_1k"], "out_per_1k": cfg["out_per_1k"]}
                      for fid, cfg in FRONTIER_MODELS.items()},
        "default_frontier": DEFAULT_FRONTIER,
        "local_elec_per_1k_usd": LOCAL_ELEC_PER_1K_TOKENS,
        "hypothesis_cloud_only_usd": HYPOTHESIS_CLOUD_ONLY_USD,
        "hypothesis_hybrid_usd": HYPOTHESIS_HYBRID_USD,
    }
