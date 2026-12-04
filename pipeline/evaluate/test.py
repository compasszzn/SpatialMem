#!/usr/bin/env python3
"""
Given a Hypersim color image REL path, look up ``hypersim_frame_metadata_test.json``,
find the matching frame, and draw all ``bbox2D_proj`` boxes on the RGB image.

Defaults (see ``DEFAULT_REL``, ``DEFAULT_METADATA`` in this file): run with no args to
use the default frame; override with a positional REL or ``--metadata`` / ``--out``.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

# .../SpaceTools-Toolshed/repo/reasoning-bank/Toolshed/evaluate/test.py → project root
REPO = Path(__file__).resolve().parents[2]

DEFAULT_METADATA = Path(
    "/hpc2hdd/home/mpeng885/zzn_data/vlm/processed_data/nuScenes/metadata/test/nuscenes_frame_metadata_test.json"
)
# Default REL (``file_path_color``) when no positional is passed — run: ``python test.py``
DEFAULT_REL = (
    "nuScenes/samples/CAM_FRONT/n008-2018-09-18-14-35-12-0400__CAM_FRONT__1537295890112404.jpg"
)


def norm_rel(p: str) -> str:
    s = str(p).strip().replace("\\", "/")
    while "//" in s:
        s = s.replace("//", "/")
    return s.lstrip("/")


def find_frame_by_rel(data: Dict[str, Any], rel: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Return (frame dict, top-level key) for the first frame whose file_path_color matches rel."""
    want = norm_rel(rel)
    for top_key, block in data.items():
        if not isinstance(block, dict):
            continue
        for fr in block.get("frames") or []:
            if not isinstance(fr, dict):
                continue
            fp = fr.get("file_path_color")
            if fp is None:
                continue
            if norm_rel(fp) == want:
                return fr, str(top_key)
    return None, None


def collect_bbox2d_proj(frame: Dict[str, Any]) -> List[Tuple[List[float], str]]:
    """List of (bbox2D_proj [x1,y1,x2,y2], category_name)."""
    out: List[Tuple[List[float], str]] = []
    for box in frame.get("bboxes_2d") or []:
        if not isinstance(box, dict):
            continue
        proj = box.get("bbox2D_proj")
        if not isinstance(proj, (list, tuple)) or len(proj) != 4:
            continue
        coords = [float(x) for x in proj]
        cat = str(box.get("category_name", ""))
        out.append((coords, cat))
    return out


def resolve_image_path(rel: str) -> Path:
    """Try common roots for stage3 / datasets_clip."""
    rel_n = norm_rel(rel)
    candidates = [
        REPO / "data/stage3_vlm/Hypersim_OC/images" / rel_n,
        Path.home() / "zzn_data/vlm/datasets_clip" / rel_n,
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        "Image not found; tried:\n  " + "\n  ".join(str(c) for c in candidates)
    )


def default_out_path(rel: str, out_dir: Path) -> Path:
    """Short safe filename from REL."""
    tail = norm_rel(rel).replace("/", "_")[:80]
    tail = re.sub(r"[^\w.\-]+", "_", tail)
    return out_dir / f"{tail}_bbox2D_proj.jpg"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "rel",
        nargs="?",
        default=DEFAULT_REL,
        type=str,
        metavar="REL",
        help=(
            "Color image path relative to datasets root (matches metadata file_path_color). "
            f"Default: {DEFAULT_REL!r}"
        ),
    )
    p.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA,
        help=f"hypersim_frame_metadata_test.json (default: {DEFAULT_METADATA})",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Output image path. Default: evaluate/<rel-stem>_bbox2D_proj.jpg next to this script."
        ),
    )
    args = p.parse_args()

    meta_path = args.metadata.expanduser().resolve()
    if not meta_path.is_file():
        raise SystemExit(f"Metadata not found: {meta_path}")

    data = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit("metadata root must be an object")

    frame, top_key = find_frame_by_rel(data, args.rel)
    if frame is None:
        raise SystemExit(f"No frame with file_path_color == {norm_rel(args.rel)!r} in {meta_path}")

    boxes = collect_bbox2d_proj(frame)
    if not boxes:
        raise SystemExit(f"Frame {top_key} has no bbox2D_proj entries in bboxes_2d")

    jpg = resolve_image_path(args.rel)
    im = Image.open(jpg).convert("RGB")
    draw = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except OSError:
        font = ImageFont.load_default()

    palette = ["lime", "cyan", "orange", "magenta", "yellow", "white", "red"]
    for i, (coords, cat) in enumerate(boxes):
        x1, y1, x2, y2 = coords
        color = palette[i % len(palette)]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        label = f"{i}:{cat}" if cat else str(i)
        draw.text((x1, max(0.0, y1 - 16.0)), label, fill=color, font=font)

    out = args.out
    if out is None:
        out = default_out_path(args.rel, Path(__file__).resolve().parent)
    else:
        out = out.expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out, quality=95)
    print(
        f"Wrote {out}\n"
        f"  image: {jpg}\n"
        f"  metadata key: {top_key}, {len(boxes)} boxes (bbox2D_proj)"
    )


if __name__ == "__main__":
    main()
