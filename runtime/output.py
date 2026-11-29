"""Small presentation-only helpers for navigation evaluation output.

Canonical episode JSONs, not progress.json, are the resume authority.
"""
import math
import os
import sys
from pathlib import Path

from runtime.episode_io import write_json_atomic


VISUALIZATION_MODES = ("off", "basic", "full")


def visualization_mode(args):
    """Validate the requested visualization mode."""
    mode = getattr(args, "visualization", "off")
    if mode not in VISUALIZATION_MODES:
        raise ValueError(f"Unknown visualization mode: {mode}")
    return mode


def worker_debug(*args, **kwargs):
    """Do not dump raw LLM responses or every follower action by default."""
    if os.getenv("NAV_LOG_LEVEL", "normal").lower() == "verbose":
        print(*args, **kwargs)


def progress_snapshot(completed, expected, status):
    """Provisional cumulative means from committed canonical episodes only."""
    metrics = [completed[i]["metrics"] for i in sorted(completed)]
    count = len(metrics)
    return {
        "status": status,
        "provisional": True,
        "completed": count,
        "expected": expected,
        "remaining": expected - count,
        "SR_so_far": math.fsum(x["success"] for x in metrics) / count if count else None,
        "SPL_so_far": math.fsum(x["spl"] for x in metrics) / count if count else None,
        "DTG_so_far": math.fsum(x["distance_to_goal"] for x in metrics) / count if count else None,
        "note": "Not a final benchmark: merge_eval_results.py validates complete results.",
    }


def save_progress(directory, completed, expected, status):
    snapshot = progress_snapshot(completed, expected, status)
    try:
        write_json_atomic(snapshot, Path(directory) / "progress.json")
    except OSError as exc:
        # Diagnostic output is not the completion authority; keep navigation running.
        print(f"[eval] warning: progress.json write failed: {exc}", file=sys.stderr)
    return snapshot


def format_progress(snapshot):
    text = f"[eval] {snapshot['completed']}/{snapshot['expected']} episodes"
    if snapshot["completed"]:
        text += (f" | SR={snapshot['SR_so_far']:.3f}"
                 f" SPL={snapshot['SPL_so_far']:.3f}"
                 f" DTG={snapshot['DTG_so_far']:.2f}m")
    return text + " (provisional)"
