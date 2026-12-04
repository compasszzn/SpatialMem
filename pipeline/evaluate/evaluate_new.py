"""Report per-run accuracy from results.jsonl using the task-specific delta metric.

- **OC** / **OS**: ``a1_delta125 == 1`` counts as correct.
- **OO**: ``a3_delta125_cube == 1`` counts as correct.

Accuracy = (# rows with metric == 1) / (total rows) × 100%.

**Multi-trial** JSONL (e.g. pipeline scaling): rows include ``inference_trial`` (0, 1, …). Entries in
``QSPATIALPLUS_MULTI_TRIAL_RESULTS_JSONL`` are reported **per trial** (separate accuracy + wrong indices).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

TOOLShed_ROOT = Path(__file__).resolve().parent.parent
# All ``gpt-*`` run folders live here (see run_*_our.sh).
RESULT_ROOT = TOOLShed_ROOT / "result"
PROJECT_ROOT = Path(__file__).resolve().parents[2]

QSPATIALPLUS_RESULTS_JSONL = {
    
    "no_scaling_INDOOR_OO": RESULT_ROOT / "gpt-5.4-nano_pipeline_no_scaling_INDOOR_OO_results" / "results.jsonl",
    "no_scaling_INDOOR_OO_a1": RESULT_ROOT / "gpt-5.4-nano_pipeline_no_scaling_INDOOR_OO_a1_results" / "results.jsonl",
    "no_scaling_INDOOR_OC": RESULT_ROOT / "gpt-5.4-nano_pipeline_no_scaling_INDOOR_OC_results" / "results.jsonl",
    "no_scaling_INDOOR_OC_a1": RESULT_ROOT / "gpt-5.4-nano_pipeline_no_scaling_INDOOR_OC_a1_results" / "results.jsonl",
    "no_scaling_INDOOR_OS": RESULT_ROOT / "gpt-5.4-nano_pipeline_no_scaling_INDOOR_OS_results" / "results.jsonl",
    "no_scaling_INDOOR_OS_a1": RESULT_ROOT / "gpt-5.4-nano_pipeline_no_scaling_INDOOR_OS_a1_results" / "results.jsonl",
    # "no_scaling_INDOOR_OS": RESULT_ROOT / "gpt-5.4-nano_pipeline_no_scaling_INDOOR_OS_results" / "results.jsonl",
    
    "no_scaling_OUTDOOR_OO": RESULT_ROOT / "gpt-5.4-nano_pipeline_no_scaling_OUTDOOR_OO_results" / "results.jsonl",
    "no_scaling_OUTDOOR_OO_a1": RESULT_ROOT / "gpt-5.4-nano_pipeline_no_scaling_OUTDOOR_OO_a1_results" / "results.jsonl",
    "no_scaling_OUTDOOR_OS": RESULT_ROOT / "gpt-5.4-nano_pipeline_no_scaling_OUTDOOR_OS_results" / "results.jsonl",
    "no_scaling_OUTDOOR_OS_a1": RESULT_ROOT / "gpt-5.4-nano_pipeline_no_scaling_OUTDOOR_OS_a1_results" / "results.jsonl",

}

# Merged results.jsonl with multiple rows per question_index (different ``inference_trial``): report each trial separately.
QSPATIALPLUS_MULTI_TRIAL_RESULTS_JSONL: dict[str, Path] = {

    # "pipeline_scaling_6_KITTI_OC": RESULT_ROOT
    # / "gpt-5.4-nano_pipeline_scaling_6_KITTI_OC_results"
    # / "results_0"
    # / "results.jsonl",
    # "pipeline_scaling_6_nuScenes_OC": RESULT_ROOT
    # / "gpt-5.4-nano_pipeline_scaling_6_nuScenes_OC_results"
    # / "results_0"
    # / "results.jsonl",
    # "pipeline_scaling_6_SUNRGBD_OC": RESULT_ROOT
    # / "gpt-5.4-nano_pipeline_scaling_6_SUNRGBD_OC_results"
    # / "results_0"
    # / "results.jsonl",


    # "pipeline_scaling_6_KITTI_OO": RESULT_ROOT
    # / "gpt-5.4-nano_pipeline_scaling_6_KITTI_OO_results"
    # / "results_0"
    # / "results.jsonl",
    # "pipeline_scaling_6_nuScenes_OO": RESULT_ROOT
    # / "gpt-5.4-nano_pipeline_scaling_6_nuScenes_OO_results"
    # / "results_0"
    # / "results.jsonl",
    # "pipeline_scaling_6_SUNRGBD_OO": RESULT_ROOT
    # / "gpt-5.4-nano_pipeline_scaling_6_SUNRGBD_OO_results"
    # / "results_0"
    # / "results.jsonl",

    # "pipeline_scaling_6_a1_SUNRGBD_OS": RESULT_ROOT
    # / "gpt-5.4-nano_pipeline_scaling_6_a1_SUNRGBD_OS_results"
    # / "results_0"
    # / "results.jsonl",
    # "pipeline_scaling_6_a3_SUNRGBD_OS": RESULT_ROOT
    # / "gpt-5.4-nano_pipeline_scaling_6_a3_SUNRGBD_OS_results"
    # / "results_0"
    # / "results.jsonl",
    
}


_ALL_METRIC_KEYS = ["a1_delta125", "a2_delta125_sq", "a3_delta125_cube"]


def metric_key_for_run(run_key: str) -> str:
    """OC → ``a1_delta125``; OO (and unknown) → ``a3_delta125_cube``; OS → recomputed (see compute_os_metrics)."""
    if run_key.endswith("_OC"):
        return "a1_delta125"
    if run_key.endswith("_OS"):
        return "a1_delta125"   # primary key used for wrong-index filtering; actual value recomputed
    return "a3_delta125_cube"


def is_os_run(run_key: str) -> bool:
    return run_key.endswith("_OS")


def compute_os_metrics_from_row(row: dict) -> dict[str, int]:
    """Recompute a1/a2/a3 for OS (object size) from raw answer and parsed_number.

    Rule: per-dimension ratio r_j = max(gt_j/pred_j, pred_j/gt_j).
    a1 passes iff ALL r_j < 1.25; a2 iff ALL r_j < 1.25^2; a3 iff ALL r_j < 1.25^3.
    Returns 0 for all metrics if answer/parsed_number are missing or invalid.
    """
    gold = row.get("answer")
    pred = row.get("parsed_number")
    fail = {"a1": 0, "a2": 0, "a3": 0}

    if not isinstance(gold, list) or not isinstance(pred, list):
        return fail
    if len(gold) == 0 or len(gold) != len(pred):
        return fail
    try:
        g = [float(x) for x in gold]
        p = [float(x) for x in pred]
    except (TypeError, ValueError):
        return fail
    if any(x <= 0 for x in g) or any(x <= 0 for x in p):
        return fail

    ratios = [max(gi / pi, pi / gi) for gi, pi in zip(g, p)]
    return {
        "a1": int(all(r < 1.25       for r in ratios)),
        "a2": int(all(r < 1.25 ** 2  for r in ratios)),
        "a3": int(all(r < 1.25 ** 3  for r in ratios)),
    }


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_jsonl_rows(path: Path) -> list[dict]:
    return list(iter_jsonl(path))


def accuracy_metric_one(rows: list[dict], metric_key: str, os_run: bool = False) -> tuple[int, int, float]:
    """Returns (num_correct, total, accuracy_percent).

    - os_run=False: correct iff stored ``metric_key`` value is 1 (OC / OO).
    - os_run=True:  correct iff recomputed per-dimension metric (all dims pass). ``metric_key``
      is used only to select a1/a2/a3 from the recomputed dict.
    """
    n = len(rows)
    if n == 0:
        return 0, 0, 0.0
    # Map stored key → short name used in recomputed dict
    _key_map = {"a1_delta125": "a1", "a2_delta125_sq": "a2", "a3_delta125_cube": "a3"}
    if os_run:
        short = _key_map.get(metric_key, "a1")
        ok = sum(1 for r in rows if compute_os_metrics_from_row(r)[short] == 1)
    else:
        ok = sum(1 for r in rows if r.get(metric_key) == 1)
    return ok, n, 100.0 * ok / n


def _normalize_inference_trial(row: dict) -> int:
    t = row.get("inference_trial", 0)
    if isinstance(t, int):
        return t
    if isinstance(t, float) and t == int(t):
        return int(t)
    try:
        return int(t)
    except (TypeError, ValueError):
        return 0


def rows_by_inference_trial(rows: list[dict]) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for r in rows:
        t = _normalize_inference_trial(r)
        out.setdefault(t, []).append(r)
    return out


def report_multi_trial_jsonl(name: str, path: Path, metric_key: str) -> None:
    """Print a1/a2/a3 accuracy per ``inference_trial`` (aligned with ``results_k/``)."""
    os_run = is_os_run(name)
    rows = load_jsonl_rows(path)
    by_t = rows_by_inference_trial(rows)
    suffix = " [OS: per-dim all-pass recomputed]" if os_run else ""
    print(f"{name}{suffix}: {path}")
    for t in sorted(by_t.keys()):
        sub = by_t[t]
        parts = []
        for mk in _ALL_METRIC_KEYS:
            ok, n, pct = accuracy_metric_one(sub, mk, os_run=os_run)
            parts.append(f"{mk}==1: {ok}/{n} = {pct:.2f}%")
        wrong_idx = wrong_question_indices(sub, metric_key, os_run=os_run)
        print(f"  inference_trial={t} (results_{t}):")
        for p in parts:
            print(f"    {p}")
        print(f"    wrong question_index ({len(wrong_idx)}): {wrong_idx}")


def wrong_question_indices(rows: list[dict], metric_key: str, os_run: bool = False) -> list[int]:
    """Sorted unique ``question_index`` for rows where the primary metric is not 1."""
    _key_map = {"a1_delta125": "a1", "a2_delta125_sq": "a2", "a3_delta125_cube": "a3"}
    out: set[int] = set()
    for r in rows:
        if os_run:
            short = _key_map.get(metric_key, "a1")
            passed = compute_os_metrics_from_row(r)[short] == 1
        else:
            passed = r.get(metric_key) == 1
        if passed:
            continue
        qi = r.get("question_index")
        if isinstance(qi, int):
            out.add(qi)
        elif isinstance(qi, float) and qi == int(qi):
            out.add(int(qi))
    return sorted(out)


def filter_rows_metric_zero(jsonl_path: Path, metric_key: str) -> list[dict]:
    """Rows where ``metric_key`` is exactly 0 (int or float)."""
    return [row for row in iter_jsonl(jsonl_path) if row.get(metric_key) == 0]


def filter_a3_delta125_cube_zero(jsonl_path: Path) -> list[dict]:
    """Rows where a3_delta125_cube == 0 (JSON may parse as int or float)."""
    return filter_rows_metric_zero(jsonl_path, "a3_delta125_cube")


def filter_a1_delta125_zero(jsonl_path: Path) -> list[dict]:
    """Rows where a1_delta125 == 0 (OC / OS)."""
    return filter_rows_metric_zero(jsonl_path, "a1_delta125")


def filter_a3_delta125_cube_zero_indices(jsonl_path: Path) -> list[int]:
    """question_index values for rows with a3_delta125_cube == 0."""
    return [row["question_index"] for row in filter_a3_delta125_cube_zero(jsonl_path)]


def _all_eval_result_items() -> list[tuple[str, Path]]:
    return list(QSPATIALPLUS_RESULTS_JSONL.items()) + list(
        QSPATIALPLUS_MULTI_TRIAL_RESULTS_JSONL.items()
    )


def a3_delta125_cube_zero_index_sets() -> list[set[int]]:
    """Per-run metric follows ``metric_key_for_run`` (OC/OS → a1; OO → a3 cube)."""
    return [
        {r["question_index"] for r in filter_rows_metric_zero(path, metric_key_for_run(name))}
        for name, path in _all_eval_result_items()
    ]


def a3_delta125_cube_zero_index_union() -> set[int]:
    sets = a3_delta125_cube_zero_index_sets()
    return set().union(*sets) if sets else set()


def filter_annotations_by_question_indices(
    annotations_path: Path,
    keep_indices: set[int],
) -> None:
    """Keep only entries whose question_index is in keep_indices; do not renumber."""
    with annotations_path.open(encoding="utf-8") as f:
        data = json.load(f)
    questions = data.get("questions", [])
    kept = [q for q in questions if q.get("question_index") in keep_indices]
    kept.sort(key=lambda q: q["question_index"])
    data["questions"] = kept
    with annotations_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
        f.write("\n")


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()

    for name, path in QSPATIALPLUS_RESULTS_JSONL.items():
        metric_key = metric_key_for_run(name)
        os_run = is_os_run(name)
        if not path.is_file():
            print(f"{name}: MISSING {path}")
            continue
        rows = load_jsonl_rows(path)
        wrong_idx = wrong_question_indices(rows, metric_key, os_run=os_run)
        suffix = " [OS: per-dim all-pass recomputed]" if os_run else ""
        print(f"{name}{suffix}: {path}")
        for mk in _ALL_METRIC_KEYS:
            ok, n, pct = accuracy_metric_one(rows, mk, os_run=os_run)
            print(f"  {mk}==1: {ok}/{n} = {pct:.2f}%")
        print(f"  wrong question_index ({len(wrong_idx)}): {wrong_idx}")

    for name, path in QSPATIALPLUS_MULTI_TRIAL_RESULTS_JSONL.items():
        metric_key = metric_key_for_run(name)
        if not path.is_file():
            print(f"{name}: MISSING {path}")
            continue
        report_multi_trial_jsonl(name, path, metric_key)


if __name__ == "__main__":
    main()
