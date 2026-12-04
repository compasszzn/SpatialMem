#!/usr/bin/env python3
"""Statistics of memory bank size from reasoningbank hierarchy.json files.

Usage:
    python memory_size.py <memories_dir> [<memories_dir> ...]

Each memories_dir contains a hierarchy.json with structure:
    {schema, <Domain>: {<Category>: {confirmed: [...], in_trial: {...}}}, __global_trajectory_stats__}
"""
import json
import sys
from pathlib import Path

META_KEYS = {"schema", "__global_trajectory_stats__"}


def analyze(mem_dir: Path):
    hj = mem_dir / "hierarchy.json"
    if not hj.exists():
        print(f"\n=== {mem_dir} ===\n  hierarchy.json not found")
        return
    data = json.loads(hj.read_text())

    print(f"\n=== {mem_dir.name} ===")
    total_confirmed = 0
    total_in_trial = 0
    for domain, categories in data.items():
        if domain in META_KEYS or not isinstance(categories, dict):
            continue
        for cat, node in categories.items():
            if not isinstance(node, dict):
                continue
            confirmed = node.get("confirmed", [])
            n_confirmed = len(confirmed) if isinstance(confirmed, list) else 0
            in_trial = node.get("in_trial")
            n_in_trial = 1 if isinstance(in_trial, dict) and in_trial else (
                len(in_trial) if isinstance(in_trial, list) else 0)
            total_confirmed += n_confirmed
            total_in_trial += n_in_trial
            print(f"  {domain}/{cat}: confirmed={n_confirmed}, in_trial={n_in_trial}")
    print(f"  TOTAL: confirmed={total_confirmed}, in_trial={total_in_trial}, "
          f"memory size={total_confirmed + total_in_trial}")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    for arg in sys.argv[1:]:
        analyze(Path(arg))


if __name__ == "__main__":
    main()
