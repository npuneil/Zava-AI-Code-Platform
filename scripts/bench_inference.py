"""Quick latency benchmark for the 6 industry text tabs.

Runs each tab twice (cold + warm) against the live backend and prints a
latency table. Use this to confirm the speed-tuning wins.

Usage:
    python scripts/bench_inference.py
"""
from __future__ import annotations

import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

BASE = "http://localhost:5000"
REPEATS = 2  # cold + warm

# (industry, tab, sample_key) — pick the original sample for each text tab.
CASES = [
    ("healthcare", "note_tidy",                "ambient_transcript_sample"),
    ("healthcare", "care_summary",             "care_summary_sample"),
    ("energy",     "well_log",                 "well_log_sample"),
    ("energy",     "predictive_maintenance",   "sensor_readings_sample"),
    ("construction", "spec_qa",                "spec_qa_sample"),
    ("construction", "rfi_triage",             "rfi_triage_sample"),
]


def fetch_sample(key: str) -> str:
    with urllib.request.urlopen(f"{BASE}/sample/{key}", timeout=10) as r:
        return r.read().decode("utf-8")


def run_tab(industry: str, tab: str, sample_key: str, body_text: str) -> tuple[float, dict]:
    payload = json.dumps({
        "text": body_text,
        "force_mock": False,
        "sample_key": sample_key,
    }).encode()
    req = urllib.request.Request(
        f"{BASE}/industry/{industry}/{tab}",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode())
    dt = time.time() - t0
    return dt, data


def main() -> int:
    print(f"{'tab':<40} {'run':<8} {'sec':>7}  {'mock?':<6} {'output_chars':>12}")
    print("-" * 80)
    rows: list[tuple[str, float, bool, int]] = []
    for industry, tab, key in CASES:
        body = fetch_sample(key)
        for i in range(REPEATS):
            label = "cold" if i == 0 else f"warm{i}"
            try:
                dt, data = run_tab(industry, tab, key, body)
                used_mock = bool(data.get("mock"))
                out_len = len(data.get("output", "") or "")
                rows.append((f"{industry}/{tab}", dt, used_mock, out_len))
                print(f"{industry+'/'+tab:<40} {label:<8} {dt:>7.2f}  {('yes' if used_mock else 'no'):<6} {out_len:>12}")
            except Exception as e:
                print(f"{industry+'/'+tab:<40} {label:<8} ERROR  {e}")
                rows.append((f"{industry}/{tab}", float('nan'), False, 0))
        # tiny pause so we don't queue back-to-back
        time.sleep(0.5)

    print("-" * 80)
    live = [r[1] for r in rows if not r[2] and r[1] == r[1]]  # filter NaN + mocks
    if live:
        print(f"Live calls only — n={len(live)}  median={statistics.median(live):.2f}s  "
              f"p90={sorted(live)[int(len(live)*0.9)-1]:.2f}s  max={max(live):.2f}s")
    mock_count = sum(1 for r in rows if r[2])
    print(f"Fell-back-to-mock: {mock_count}/{len(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
