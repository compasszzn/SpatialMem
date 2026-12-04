#!/usr/bin/env python3
"""Statistics of average tool call counts and tool failures from pipeline.json files.

Usage:
    python call_number.py <result_dir> [<result_dir> ...]

Each result_dir contains item_*/pipeline/pipeline.json.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

FAILURE_PATTERNS = re.compile(
    r"(variable resolution error|error|exception|failed|traceback)", re.IGNORECASE
)


def is_failure(result_text: str) -> bool:
    if not result_text:
        return False
    return bool(FAILURE_PATTERNS.search(result_text))


def analyze_dir(result_dir: Path):
    items = sorted(result_dir.glob("item_*"), key=lambda p: int(p.name.split("_")[1]))
    n_items = 0
    total_calls = 0
    total_failures = 0
    items_with_failure = 0
    failure_by_tool = Counter()
    missing = []

    for item in items:
        pj = item / "pipeline" / "pipeline.json"
        if not pj.exists():
            missing.append(item.name)
            continue
        try:
            data = json.loads(pj.read_text())
        except json.JSONDecodeError:
            missing.append(item.name)
            continue

        n_items += 1
        calls = data.get("tool_calls_made")
        if calls is None:
            calls = sum(1 for s in data.get("steps", []) if s.get("type") == "tool_result")
        total_calls += calls

        item_failures = 0
        for step in data.get("steps", []):
            if step.get("type") != "tool_result":
                continue
            if is_failure(step.get("result", "")):
                item_failures += 1
                failure_by_tool[step.get("tool_name", "unknown")] += 1
        total_failures += item_failures
        if item_failures > 0:
            items_with_failure += 1

    return {
        "dir": str(result_dir),
        "n_items": n_items,
        "missing": missing,
        "total_calls": total_calls,
        "avg_calls": total_calls / n_items if n_items else 0.0,
        "total_failures": total_failures,
        "avg_failures": total_failures / n_items if n_items else 0.0,
        "items_with_failure": items_with_failure,
        "failure_by_tool": failure_by_tool,
    }


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    for arg in sys.argv[1:]:
        r = analyze_dir(Path(arg))
        print(f"\n=== {r['dir']} ===")
        print(f"items counted:            {r['n_items']}"
              + (f"  (missing/bad pipeline.json: {len(r['missing'])})" if r["missing"] else ""))
        if r["missing"]:
            print(f"  missing items: {', '.join(r['missing'])}")
        print(f"total tool calls:         {r['total_calls']}")
        print(f"avg tool calls per item:  {r['avg_calls']:.3f}")
        print(f"total tool failures:      {r['total_failures']}")
        pct = 100.0 * r["total_failures"] / r["total_calls"] if r["total_calls"] else 0.0
        print(f"failure rate (of calls):  {pct:.2f}%")
        print(f"avg tool failures/item:   {r['avg_failures']:.3f}")
        print(f"items with >=1 failure:   {r['items_with_failure']}")
        if r["failure_by_tool"]:
            print("failures by tool:")
            for tool, cnt in r["failure_by_tool"].most_common():
                print(f"  {tool}: {cnt}")


if __name__ == "__main__":
    main()
