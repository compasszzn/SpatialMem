"""Evaluate CVBench (multiple-choice) results using an LLM to extract the predicted option.

The LLM reads the model response and returns exactly '(A)' or '(B)'.
Accuracy = fraction of items where the extracted choice matches the ground-truth answer.

Usage:
    python evaluate_cvbench.py
    python evaluate_cvbench.py --dataset cvbench_depth --workers 16 --extract-model gpt-4o
    python evaluate_cvbench.py --result-dir /path/to/custom_results
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

from tqdm import tqdm

# ── Paths ──────────────────────────────────────────────────────────────────────

_SCRIPT_DIR = Path(__file__).resolve().parent
TOOLSHED_ROOT = _SCRIPT_DIR.parent
RESULT_ROOT = TOOLSHED_ROOT / "result_infer"

CVBENCH_RESULT_DIRS: Dict[str, Path] = {
    "cvbench_depth": RESULT_ROOT / "gpt-5.4-nano_pipeline_no_scaling_cvbench_depth_results",
}

# ── Dotenv / client ────────────────────────────────────────────────────────────

def _load_dotenv_file(path: Path) -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv(path, override=False)
        return
    except ImportError:
        pass
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _load_repo_dotenv() -> None:
    for d in [_SCRIPT_DIR, *_SCRIPT_DIR.parents]:
        p = d / ".env"
        if p.is_file():
            _load_dotenv_file(p)
            return


_load_repo_dotenv()

from openai import OpenAI  # noqa: E402


def _make_client(model: str) -> OpenAI:
    m = model.lower()
    if "gpt" in m:
        return OpenAI(
            base_url=os.environ.get("OPENAI_BASE_URL", "https://35.aigcbest.top/v1"),
            api_key=os.environ.get("OPENAI_API_KEY", ""),
        )
    if "gemini" in m or "claude" in m:
        return OpenAI(
            base_url=os.environ.get("OPENAI_BASE_URL_ALT", "https://api2.aigcbest.top/v1"),
            api_key=os.environ.get("OPENAI_API_KEY_ALT", ""),
        )
    return OpenAI(
        base_url=os.environ.get("OPENAI_BASE_URL", "https://35.aigcbest.top/v1"),
        api_key=os.environ.get("OPENAI_API_KEY", ""),
    )


# ── LLM extraction ─────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = (
    "You are a strict answer extractor for multiple-choice questions. "
    "Given the question and a model response, output ONLY '(A)' or '(B)' — "
    "the option the response is selecting or implying. "
    "If the response is empty or completely ambiguous, output exactly: None"
)


def _extract_choice(
    client: OpenAI,
    model: str,
    question: str,
    response: str,
) -> Optional[str]:
    """Return '(A)', '(B)', or None."""
    user_msg = f"Question:\n{question}\n\nModel response:\n{response}"
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user",   "content": user_msg},
            ],
            max_tokens=5,
            temperature=0.0,
        )
        raw = (resp.choices[0].message.content or "").strip()
        if raw in ("(A)", "(B)"):
            return raw
        return None
    except Exception as e:
        print(f"[warn] LLM extraction error: {e}", file=sys.stderr, flush=True)
        return None


# ── Per-item processing ────────────────────────────────────────────────────────

def _process_row(
    row: Dict[str, Any],
    client: OpenAI,
    extract_model: str,
) -> Dict[str, Any]:
    question  = row.get("question", "")
    response  = row.get("response", "") or ""
    answer    = row.get("answer", "")
    predicted = _extract_choice(client, extract_model, question, response)
    correct   = predicted == answer
    return {
        "question_index": row.get("question_index"),
        "answer":    answer,
        "predicted": predicted,
        "correct":   correct,
        "response":  response,
    }


# ── Evaluate one result directory ──────────────────────────────────────────────

def evaluate_dir(
    result_dir: Path,
    client: OpenAI,
    extract_model: str,
    workers: int,
    limit: Optional[int] = None,
) -> None:
    jsonl = result_dir / "results.jsonl"
    if not jsonl.is_file():
        print(f"  MISSING: {jsonl}")
        return

    rows = [
        json.loads(line)
        for line in jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit is not None:
        rows = rows[:limit]
    print(f"\nEvaluating {len(rows)} items — {result_dir.name}", flush=True)

    results: List[Optional[Dict[str, Any]]] = [None] * len(rows)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {
            pool.submit(_process_row, row, client, extract_model): i
            for i, row in enumerate(rows)
        }
        for fut in tqdm(as_completed(futures), total=len(futures), unit="item"):
            results[futures[fut]] = fut.result()

    correct_count = sum(1 for r in results if r and r["correct"])
    total         = len(results)
    wrong_indices = sorted(
        r["question_index"] for r in results if r and not r["correct"]
    )

    print(f"Accuracy : {correct_count}/{total} = {100.0 * correct_count / total:.2f}%")
    print(f"Wrong ({len(wrong_indices)}): {wrong_indices}")

    out_path = result_dir / "eval_cvbench.json"
    out_path.write_text(
        json.dumps(
            {
                "accuracy":      correct_count / total if total else 0.0,
                "correct":       correct_count,
                "total":         total,
                "wrong_indices": wrong_indices,
                "details":       results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Saved → {out_path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--dataset",
        choices=list(CVBENCH_RESULT_DIRS.keys()) + ["all"],
        default="cvbench_depth",
        help="Which dataset to evaluate (default: cvbench_depth).",
    )
    ap.add_argument(
        "--result-dir",
        type=str,
        default=None,
        help="Custom result directory (overrides --dataset).",
    )
    ap.add_argument(
        "--extract-model",
        default="gpt-4o",
        help="LLM used for choice extraction (default: gpt-4o).",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Parallel API threads (default: 8).",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only evaluate the first N rows (default: all).",
    )
    args = ap.parse_args()

    client = _make_client(args.extract_model)

    if args.result_dir:
        targets = {"custom": Path(args.result_dir)}
    elif args.dataset == "all":
        targets = CVBENCH_RESULT_DIRS
    else:
        targets = {args.dataset: CVBENCH_RESULT_DIRS[args.dataset]}

    for _name, result_dir in targets.items():
        evaluate_dir(result_dir, client, args.extract_model, args.workers, limit=args.limit)


if __name__ == "__main__":
    main()
