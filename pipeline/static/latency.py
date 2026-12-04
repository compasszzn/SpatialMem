#!/usr/bin/env python3
"""Per-query inference latency from pipeline.json step timestamps.

Latency of an item = timestamp of last step - timestamp of first step
in item_*/pipeline/pipeline.json.

Usage:
    python latency.py <result_dir> [<result_dir> ...]
"""
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path


def item_latency(pj: Path):
    try:
        data = json.loads(pj.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    ts = [s["timestamp"] for s in data.get("steps", []) if "timestamp" in s]
    if len(ts) < 2:
        return None
    t0 = datetime.fromisoformat(ts[0])
    t1 = datetime.fromisoformat(ts[-1])
    return (t1 - t0).total_seconds()


def analyze(result_dir: Path):
    items = sorted(result_dir.glob("item_*"), key=lambda p: int(p.name.split("_")[1]))
    latencies = []
    skipped = 0
    for item in items:
        lat = item_latency(item / "pipeline" / "pipeline.json")
        if lat is None or lat < 0:
            skipped += 1
            continue
        latencies.append(lat)

    print(f"\n=== {result_dir.name} ===")
    if not latencies:
        print("  no usable items")
        return
    latencies_sorted = sorted(latencies)
    n = len(latencies_sorted)
    p90 = latencies_sorted[min(n - 1, int(0.9 * n))]
    print(f"  items:          {n}" + (f"  (skipped: {skipped})" if skipped else ""))
    print(f"  mean latency:   {statistics.mean(latencies):.2f} s")
    print(f"  median latency: {statistics.median(latencies):.2f} s")
    print(f"  min / max:      {latencies_sorted[0]:.2f} / {latencies_sorted[-1]:.2f} s")
    print(f"  p90:            {p90:.2f} s")
    print(f"  total:          {sum(latencies):.1f} s")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    for arg in sys.argv[1:]:
        analyze(Path(arg))


if __name__ == "__main__":
    main()
