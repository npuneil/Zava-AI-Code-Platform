"""Mocked Azure OpenAI frontier model.

Used by the hybrid Code-Gen Factory as the *control plane*. Mocked so the
demo runs offline; latency is synthesised so it *feels* like a real network
round-trip and the cost ticker has time to animate.

Token counts come from the selected spec's `complexity` block, scaled by the
chosen frontier model's per-token price. This is what makes the savings
narrative vary per industry x frontier model.
"""

from __future__ import annotations

import time

import pricing

MOCK_LATENCY_SEC = 1.6
MOCK_MODEL_LABEL_FMT = "{label} (Azure, mocked)"


def _planner_tokens(spec):
    cx = spec.get("complexity") or {}
    pt = cx.get("plan_tokens") or {}
    return int(pt.get("in", 9000)), int(pt.get("out", 10000))


def _cloud_only_tokens(spec):
    cx = spec.get("complexity") or {}
    co = cx.get("cloud_only_tokens") or {}
    return int(co.get("in", 30000)), int(co.get("out", 55000))


def plan(spec, frontier_id=None):
    """Simulate a frontier-model call to produce a build plan."""
    t0 = time.time()
    time.sleep(MOCK_LATENCY_SEC)
    fm = pricing.frontier(frontier_id)
    in_t, out_t = _planner_tokens(spec)
    return {
        "model": MOCK_MODEL_LABEL_FMT.format(label=fm["label"]),
        "model_id": fm["id"],
        "usage": {"prompt_tokens": in_t, "completion_tokens": out_t},
        "latency_ms": int((time.time() - t0) * 1000),
    }


def review(artefacts, frontier_id=None):
    """Simulate a frontier-model review pass over locally-generated artefacts."""
    t0 = time.time()
    time.sleep(MOCK_LATENCY_SEC * 0.7)
    fm = pricing.frontier(frontier_id)
    notes = [
        "Code follows the project plan and naming conventions.",
        "Tests cover happy path and one edge case; consider adding one negative-input case.",
        "README setup steps are accurate; suggest adding a sample curl request.",
    ]
    return {
        "review": notes,
        "model": MOCK_MODEL_LABEL_FMT.format(label=fm["label"]),
        "model_id": fm["id"],
        "usage": {"prompt_tokens": 8000, "completion_tokens": 1500},
        "latency_ms": int((time.time() - t0) * 1000),
    }


def cloud_only_generate(spec, frontier_id=None):
    """Simulate doing the entire job on the cloud frontier (replay toggle)."""
    t0 = time.time()
    time.sleep(MOCK_LATENCY_SEC * 2.0)
    fm = pricing.frontier(frontier_id)
    in_t, out_t = _cloud_only_tokens(spec)
    return {
        "model": MOCK_MODEL_LABEL_FMT.format(label=fm["label"]),
        "model_id": fm["id"],
        "usage": {"prompt_tokens": in_t, "completion_tokens": out_t},
        "latency_ms": int((time.time() - t0) * 1000),
        "notes": "Full project produced end-to-end by the frontier model.",
    }