# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Hierarchical memory bank: scene → question_type → confirmed/in_trial trajectories.

Storage format (JSON) schema v3:
  {
    "schema": 3,
    "Indoor": {
      "OO": {
        "confirmed": [
          {
            "trajectory": "<<sam2>>→<<depth_pro>>",
            "real_scores": [1.0, 0.0, 1.0],
            "query": "...",
            "task_id": "..."
          }
        ],
        "in_trial": {
          "trajectory": "<<wilddet3d>>",
          "real_scores": [1.0, 0.0],
          "runs_remaining": 3,
          "query": "...",
          "task_id": "..."
        }
      }
    }
  }

Trial logic:
  - Induction produces a new trajectory. If its tool_key is not in any confirmed entry for
    (scene, qtype) → start a trial (in_trial slot).
  - During trial: inject in_trial trajectory as memory; skip induction.
  - Each run records a real score. When runs_remaining reaches 0, move to confirmed.
  - Retrieval: return confirmed trajectory with highest mean(real_scores). None if no confirmed.
  - Cold start (bank empty): no memory injection, agent runs freely.

question_type values: "OO" (object-object distance), "OC" (object-camera distance),
                      "OS" (object size), "Unknown".
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Heuristic extractors (fallback when LLM classification is unavailable)
# ---------------------------------------------------------------------------

_OUTDOOR_KW = {
    "outdoor", "street", "road", "sidewalk", "car", "vehicle", "truck", "bus",
    "building", "parking", "sky", "field", "yard", "garden", "highway",
}
_INDOOR_KW = {
    "indoor", "room", "ceiling", "floor", "wall", "furniture", "couch", "sofa",
    "chair", "table", "cabinet", "shelf", "desk", "bed", "lamp", "monitor",
    "kitchen", "bathroom", "bedroom", "living", "office",
}


def extract_scene_from_query(query: str) -> str:
    """Heuristic: classify question text as Indoor / Outdoor / Unknown."""
    tokens = set(re.findall(r"[a-z]+", query.lower()))
    out_score = len(tokens & _OUTDOOR_KW)
    in_score = len(tokens & _INDOOR_KW)
    if out_score > in_score:
        return "Outdoor"
    if in_score > out_score:
        return "Indoor"
    return "Unknown"


def scene_from_dataset_name(dataset_name: str) -> str:
    """Derive scene from dataset directory name, e.g. INDOOR_OO → Indoor."""
    name = dataset_name.upper()
    if name.startswith("INDOOR") or "SCANNET" in name or "ARKIT" in name or "HYPERSIM" in name:
        return "Indoor"
    if name.startswith("OUTDOOR") or "KITTI" in name or "NUSCENES" in name:
        return "Outdoor"
    return "Unknown"


def extract_object_from_query(query: str) -> str:
    """Extract object noun phrase(s) from question text (heuristic fallback).

    For OO questions (pattern "between X and Y") returns both objects sorted and
    joined with '+', e.g. "chair+table".  For OC/OS returns the single primary object.
    """
    m = re.search(
        r"\bbetween\s+(?:the\s+|a\s+|an\s+)?((?:[a-zA-Z]+\s+){0,3}[a-zA-Z]+?)"
        r"\s+and\s+(?:the\s+|a\s+|an\s+)?((?:[a-zA-Z]+\s+){0,3}[a-zA-Z]+?)(?:\s*[,?]|$|\s+in\b|\s+from\b)",
        query,
        re.I,
    )
    if m:
        obj1 = m.group(1).strip().lower()
        obj2 = m.group(2).strip().lower()
        return "+".join(sorted([obj1, obj2]))
    m = re.search(
        r"\bof\s+(?:the|a|an)\s+((?:[a-zA-Z]+\s+){0,3}[a-zA-Z]+?)(?:\s+in\b|\s+from\b|\s+on\b|\s*[,?]|$)",
        query,
        re.I,
    )
    if m:
        return m.group(1).strip().lower()
    return "object"


_TOOL_RE = re.compile(r"<<([^<>]+)>>")


def extract_tool_key(trajectory: str) -> str:
    """Extract ordered <<tool>> sequence from trajectory text as a canonical group key.

    e.g. "<<sam2>> → <<depth_pro>> → <<metric_ops>>"
         → "sam2\x1fdepth_pro\x1fmetric_ops"

    Returns empty string if no <<tool>> markers are found.
    """
    tools = [
        m.group(1).strip().strip("`").strip()
        for m in _TOOL_RE.finditer(trajectory or "")
    ]
    tools = [t for t in tools if t]
    return "\x1f".join(tools)


def normalize_question_type(qt: str) -> str:
    """Map annotation question_type string to OO / OC / OS / Unknown.

    Handles values like "object-to-object distance", "OO", "object size", "OS",
    "object-to-camera distance", "OC", etc.
    """
    s = (qt or "").upper().replace("-", " ").replace("_", " ")
    if "OO" in s.split() or (s.count("OBJECT") >= 2) or "OBJECT OBJECT" in s:
        return "OO"
    if "OC" in s.split() or "CAMERA" in s:
        return "OC"
    if "OS" in s.split() or "SIZE" in s:
        return "OS"
    if s.strip() in ("OO", "OC", "OS"):
        return s.strip()
    return "Unknown"


# ---------------------------------------------------------------------------
# HierarchicalMemoryBank
# ---------------------------------------------------------------------------

class HierarchicalMemoryBank:
    """scene → question_type → confirmed/in_trial trajectory pools.

    Confirmed entry schema:
      {"trajectory": str, "real_scores": [float, ...], "query": str, "task_id": str}

    in_trial entry schema (at most one per (scene, qtype) bucket):
      {"trajectory": str, "real_scores": [float, ...], "runs_remaining": int,
       "query": str, "task_id": str}

    Selection strategy:
      Return confirmed trajectory with highest mean(real_scores).
      During trial: inject in_trial trajectory instead.
    """

    _SCHEMA = 3
    _GLOBAL_STATS_KEY = "__global_trajectory_stats__"
    DEFAULT_TRIAL_RUNS = 5

    def __init__(self, data: Optional[Dict[str, Any]] = None) -> None:
        # {scene: {qtype: {"confirmed": [...], "in_trial": None|{...}}}}
        self._data: Dict[str, Dict[str, Dict[str, Any]]] = {}
        # {scene: {qtype: {tool_key: {"scores": [...], "running_means": [...]}}}}
        self._global_stats: Dict[str, Dict[str, Dict[str, Dict[str, List[float]]]]] = {}
        if data:
            raw_stats = data.get(self._GLOBAL_STATS_KEY, {})
            if isinstance(raw_stats, dict):
                for scene_key, qtypes_stats in raw_stats.items():
                    if not isinstance(qtypes_stats, dict):
                        continue
                    self._global_stats[scene_key] = {}
                    for qtype_key, tkey_stats in qtypes_stats.items():
                        if not isinstance(tkey_stats, dict):
                            continue
                        self._global_stats[scene_key][qtype_key] = {}
                        for tkey, stat in tkey_stats.items():
                            if isinstance(stat, dict):
                                self._global_stats[scene_key][qtype_key][tkey] = {
                                    "scores": list(stat.get("scores") or []),
                                    "running_means": list(stat.get("running_means") or []),
                                }
            for scene, qtypes in data.items():
                if scene in ("schema", self._GLOBAL_STATS_KEY):
                    continue
                if not isinstance(qtypes, dict):
                    continue
                self._data[scene] = {}
                for qtype, bucket in qtypes.items():
                    if not isinstance(bucket, dict):
                        continue
                    self._data[scene][qtype] = {
                        "confirmed": list(bucket.get("confirmed") or []),
                        "in_trial": bucket.get("in_trial"),
                    }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    @classmethod
    def load_or_create(cls, path: Path) -> "HierarchicalMemoryBank":
        if path.is_file():
            try:
                print(f"Loading hierarchy bank from {path}")
                raw = json.loads(path.read_text(encoding="utf-8"))
                schema = raw.get("schema", 0)
                if schema == cls._SCHEMA:
                    return cls(raw)
                return cls._migrate_from_v2(raw)
            except Exception:
                pass
        return cls()

    @classmethod
    def _migrate_from_v2(cls, raw: Dict[str, Any]) -> "HierarchicalMemoryBank":
        """Convert schema v1/v2 (per-object entries with single accuracy float) to v3."""
        bank = cls()
        for scene, qtypes in raw.items():
            if scene in ("schema", "__global_trajectory_stats__"):
                continue
            if not isinstance(qtypes, dict):
                continue
            for qtype, objs in qtypes.items():
                if not isinstance(objs, dict):
                    continue
                groups: Dict[str, Dict[str, Any]] = {}
                for obj, entries in objs.items():
                    if not isinstance(entries, list):
                        continue
                    for e in entries:
                        traj = (e.get("trajectory") or "").strip()
                        if not traj:
                            continue
                        tkey = extract_tool_key(traj)
                        key = tkey if tkey else traj[:200]
                        if key not in groups:
                            groups[key] = {
                                "trajectory": traj,
                                "real_scores": [],
                                "query": e.get("query", ""),
                                "task_id": e.get("task_id", ""),
                            }
                        acc = e.get("accuracy")
                        if acc is not None:
                            groups[key]["real_scores"].append(float(acc))
                if groups:
                    bucket = bank._ensure_bucket(scene, qtype)
                    existing = {extract_tool_key(c["trajectory"]) for c in bucket["confirmed"]}
                    for g in groups.values():
                        tkey = extract_tool_key(g["trajectory"])
                        if tkey not in existing:
                            bucket["confirmed"].append(g)
                            existing.add(tkey)
        return bank

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        out: Dict[str, Any] = {"schema": self._SCHEMA}
        out.update(self._data)
        out[self._GLOBAL_STATS_KEY] = self._global_stats
        path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _bucket(self, scene: str, qtype: str) -> Optional[Dict[str, Any]]:
        return self._data.get(scene, {}).get(qtype)

    def _ensure_bucket(self, scene: str, qtype: str) -> Dict[str, Any]:
        return (
            self._data
            .setdefault(scene, {})
            .setdefault(qtype, {"confirmed": [], "in_trial": None})
        )

    # ------------------------------------------------------------------
    # Global stats
    # ------------------------------------------------------------------

    def _update_global_stats(self, scene: str, qtype: str, tool_key: str, score: float) -> None:
        if not tool_key:
            return
        bucket = (
            self._global_stats
            .setdefault(scene, {})
            .setdefault(qtype, {})
        )
        if tool_key not in bucket:
            bucket[tool_key] = {"scores": [], "running_means": []}
        stat = bucket[tool_key]
        stat["scores"].append(score)
        stat["running_means"].append(sum(stat["scores"]) / len(stat["scores"]))

    def get_global_stats(self, scene: str, qtype: str) -> Dict[str, Dict[str, Any]]:
        """Per-tool-key stats for (scene, qtype).

        Returns {tool_key: {"scores", "running_means", "mean_accuracy", "num_calls"}}.
        """
        out: Dict[str, Dict[str, Any]] = {}
        for tkey, stat in self._global_stats.get(scene, {}).get(qtype, {}).items():
            scores = stat.get("scores") or []
            running_means = stat.get("running_means") or []
            out[tkey] = {
                "scores": list(scores),
                "running_means": list(running_means),
                "mean_accuracy": float(running_means[-1]) if running_means else 0.0,
                "num_calls": len(scores),
            }
        return out

    # ------------------------------------------------------------------
    # Trial management
    # ------------------------------------------------------------------

    def is_in_trial(self, scene: str, qtype: str) -> bool:
        """Return True if there is an active trial for (scene, qtype)."""
        bucket = self._bucket(scene, qtype)
        return bucket is not None and bucket.get("in_trial") is not None

    def get_trial_trajectory(self, scene: str, qtype: str) -> Optional[str]:
        """Return the trajectory currently under trial, or None."""
        bucket = self._bucket(scene, qtype)
        if bucket and bucket.get("in_trial"):
            return bucket["in_trial"]["trajectory"]
        return None

    def trial_runs_remaining(self, scene: str, qtype: str) -> int:
        """Return runs_remaining for the active trial, or 0."""
        bucket = self._bucket(scene, qtype)
        if bucket and bucket.get("in_trial"):
            return bucket["in_trial"].get("runs_remaining", 0)
        return 0

    def is_new_trajectory(self, scene: str, qtype: str, trajectory: str) -> bool:
        """Return True if trajectory's tool_key is not present in any confirmed entry."""
        tkey = extract_tool_key(trajectory)
        bucket = self._bucket(scene, qtype)
        if not bucket:
            return True
        for entry in bucket.get("confirmed") or []:
            etkey = extract_tool_key(entry.get("trajectory") or "")
            if tkey and etkey == tkey:
                return False
        return True

    def add_induction_result(
        self,
        scene: str,
        qtype: str,
        trajectory: str,
        query: str = "",
        task_id: str = "",
        n_trial_runs: int = DEFAULT_TRIAL_RUNS,
    ) -> bool:
        """Register an induced trajectory.

        If the trajectory's tool_key is not in confirmed entries → starts a trial and returns True.
        If already confirmed, or a trial is already active → no-op, returns False.
        """
        scene = (scene or "Unknown").strip()
        qtype = (qtype or "Unknown").strip()
        if not trajectory:
            return False
        bucket = self._ensure_bucket(scene, qtype)
        if bucket["in_trial"] is not None:
            return False
        if not self.is_new_trajectory(scene, qtype, trajectory):
            return False
        bucket["in_trial"] = {
            "trajectory": trajectory,
            "real_scores": [],
            "runs_remaining": n_trial_runs,
            "query": query,
            "task_id": task_id,
        }
        return True

    def record_run(
        self,
        scene: str,
        qtype: str,
        trajectory: Optional[str],
        score: float,
    ) -> None:
        """Record an actual run score for the given trajectory.

        Routing:
          - If (scene, qtype) has an active trial AND trajectory matches in_trial → append to
            trial's real_scores, decrement runs_remaining. Auto-completes trial when done.
          - If trajectory matches a confirmed entry → append to its real_scores.
          - Otherwise (cold start / no match) → no-op.
        """
        scene = (scene or "Unknown").strip()
        qtype = (qtype or "Unknown").strip()
        if trajectory is None:
            return
        bucket = self._ensure_bucket(scene, qtype)
        tkey = extract_tool_key(trajectory)

        in_trial = bucket.get("in_trial")
        if in_trial is not None:
            trial_tkey = extract_tool_key(in_trial.get("trajectory") or "")
            if tkey and tkey == trial_tkey:
                in_trial["real_scores"].append(float(score))
                in_trial["runs_remaining"] = max(0, in_trial.get("runs_remaining", 0) - 1)
                if in_trial["runs_remaining"] == 0:
                    self._complete_trial(bucket)
                self._update_global_stats(scene, qtype, tkey, score)
                return

        for entry in bucket.get("confirmed") or []:
            etkey = extract_tool_key(entry.get("trajectory") or "")
            if tkey and etkey == tkey:
                entry["real_scores"].append(float(score))
                self._update_global_stats(scene, qtype, tkey, score)
                return

    def record_run_and_create(
        self,
        scene: str,
        qtype: str,
        trajectory: str,
        score: float,
        query: str = "",
        task_id: str = "",
    ) -> None:
        """Like record_run but creates a new confirmed entry when no match is found.

        Used by induce_memory.py to record the actual trajectory the agent ran,
        even on cold-start runs where nothing was injected.
        """
        scene = (scene or "Unknown").strip()
        qtype = (qtype or "Unknown").strip()
        if not trajectory:
            return
        bucket = self._ensure_bucket(scene, qtype)
        tkey = extract_tool_key(trajectory)

        in_trial = bucket.get("in_trial")
        if in_trial is not None:
            trial_tkey = extract_tool_key(in_trial.get("trajectory") or "")
            if tkey and tkey == trial_tkey:
                in_trial["real_scores"].append(float(score))
                in_trial["runs_remaining"] = max(0, in_trial.get("runs_remaining", 0) - 1)
                if in_trial["runs_remaining"] == 0:
                    self._complete_trial(bucket)
                self._update_global_stats(scene, qtype, tkey, score)
                return

        for entry in bucket.get("confirmed") or []:
            etkey = extract_tool_key(entry.get("trajectory") or "")
            if tkey and etkey == tkey:
                entry["real_scores"].append(float(score))
                self._update_global_stats(scene, qtype, tkey, score)
                return

        # No existing entry → create confirmed entry directly with this first real score.
        bucket["confirmed"].append({
            "trajectory": trajectory,
            "real_scores": [float(score)],
            "query": query,
            "task_id": task_id,
        })
        self._update_global_stats(scene, qtype, tkey, score)

    def _complete_trial(self, bucket: Dict[str, Any]) -> None:
        in_trial = bucket.get("in_trial")
        if in_trial is None:
            return
        bucket["confirmed"].append({
            "trajectory": in_trial["trajectory"],
            "real_scores": list(in_trial.get("real_scores") or []),
            "query": in_trial.get("query", ""),
            "task_id": in_trial.get("task_id", ""),
        })
        bucket["in_trial"] = None

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def best_memories(self, scene: str, qtype: str, min_runs: int = 0, top_k: int = 1) -> List[str]:
        """Return up to top_k confirmed trajectories ranked by mean real_scores (best first).

        min_runs: only consider entries with at least this many real_scores.
        Falls back to all entries when no entry meets the threshold.
        """
        bucket = self._bucket(scene, qtype)
        if not bucket:
            return []
        all_confirmed = [e for e in (bucket.get("confirmed") or []) if e.get("real_scores")]
        confirmed = [e for e in all_confirmed if len(e["real_scores"]) >= min_runs]
        if not confirmed:
            confirmed = all_confirmed  # fallback: ignore threshold if nothing qualifies
        if not confirmed:
            return []
        ranked = sorted(
            confirmed,
            key=lambda e: sum(e["real_scores"]) / len(e["real_scores"]),
            reverse=True,
        )
        return [e["trajectory"] for e in ranked[:top_k]]

    def best_memory(self, scene: str, qtype: str, min_runs: int = 0) -> Optional[str]:
        """Return confirmed trajectory with highest mean real_scores."""
        memories = self.best_memories(scene, qtype, min_runs=min_runs, top_k=1)
        return memories[0] if memories else None

    def best_accuracy(self, scene: str, qtype: str, min_runs: int = 0) -> float:
        """Mean accuracy of best confirmed trajectory, or 0.0."""
        bucket = self._bucket(scene, qtype)
        if not bucket:
            return 0.0
        all_confirmed = [e for e in (bucket.get("confirmed") or []) if e.get("real_scores")]
        confirmed = [e for e in all_confirmed if len(e["real_scores"]) >= min_runs]
        if not confirmed:
            confirmed = all_confirmed
        if not confirmed:
            return 0.0
        return max(sum(e["real_scores"]) / len(e["real_scores"]) for e in confirmed)

    # Backwards-compatible aliases used by existing callers
    def best_task_memory(self, scene: str, qtype: str) -> Optional[str]:
        return self.best_memory(scene, qtype)

    def best_object_memory(self, scene: str, qtype: str, obj: str) -> Optional[str]:
        return self.best_memory(scene, qtype)

    def best_task_accuracy(self, scene: str, qtype: str) -> float:
        return self.best_accuracy(scene, qtype)

    def best_object_accuracy(self, scene: str, qtype: str, obj: str) -> float:
        return self.best_accuracy(scene, qtype)

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self) -> Dict[str, Any]:
        """Summary for logging."""
        result: Dict[str, Any] = {}
        for scene, qtypes in self._data.items():
            result[scene] = {}
            for qtype, bucket in qtypes.items():
                confirmed = bucket.get("confirmed") or []
                in_trial = bucket.get("in_trial")
                result[scene][qtype] = {
                    "confirmed_count": len(confirmed),
                    "confirmed_trajectories": [
                        {
                            "tool_key": extract_tool_key(e.get("trajectory") or ""),
                            "mean_accuracy": (
                                sum(e["real_scores"]) / len(e["real_scores"])
                                if e.get("real_scores") else None
                            ),
                            "n_runs": len(e.get("real_scores") or []),
                        }
                        for e in confirmed
                    ],
                    "in_trial": (
                        {
                            "tool_key": extract_tool_key(in_trial.get("trajectory") or ""),
                            "runs_remaining": in_trial.get("runs_remaining"),
                            "n_runs": len(in_trial.get("real_scores") or []),
                        }
                        if in_trial else None
                    ),
                }
        return result
