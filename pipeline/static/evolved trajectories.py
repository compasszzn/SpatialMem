#!/usr/bin/env python3
"""Count evolved (optimized) trajectories in reasoningbank hierarchy.json files.

A trajectory is considered "evolved" if its task_id ends with "_optimized".

Usage:
    python "evolved trajectories.py" <memories_dir> [<memories_dir> ...]
"""
import json
import sys
from pathlib import Path

META_KEYS = {"schema", "__global_trajectory_stats__"}


def is_evolved(entry) -> bool:
    return isinstance(entry, dict) and str(entry.get("task_id", "")).endswith("_optimized")


def analyze(mem_dir: Path):
    hj = mem_dir / "hierarchy.json"
    if not hj.exists():
        print(f"\n=== {mem_dir} ===\n  hierarchy.json not found")
        return None
    data = json.loads(hj.read_text())

    print(f"\n=== {mem_dir.name} ===")
    total = 0
    evolved = 0
    for domain, categories in data.items():
        if domain in META_KEYS or not isinstance(categories, dict):
            continue
        for cat, node in categories.items():
            if not isinstance(node, dict):
                continue
            entries = list(node.get("confirmed", []))
            in_trial = node.get("in_trial")
            if isinstance(in_trial, dict) and in_trial:
                entries.append(in_trial)
            elif isinstance(in_trial, list):
                entries.extend(in_trial)
            n_evolved = sum(1 for e in entries if is_evolved(e))
            total += len(entries)
            evolved += n_evolved
            print(f"  {domain}/{cat}: evolved={n_evolved} / total={len(entries)}")
    pct = 100.0 * evolved / total if total else 0.0
    print(f"  TOTAL: evolved={evolved} / {total} ({pct:.1f}%)")
    return evolved, total


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    grand_e = grand_t = 0
    for arg in sys.argv[1:]:
        r = analyze(Path(arg))
        if r:
            grand_e += r[0]
            grand_t += r[1]
    if len(sys.argv) > 2 and grand_t:
        print(f"\nALL DIRS: evolved={grand_e} / {grand_t} ({100.0 * grand_e / grand_t:.1f}%)")


if __name__ == "__main__":
    main()
