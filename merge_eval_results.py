"""Merge exactly the expected canonical episodes and report mean SR/SPL/DTG."""
import argparse
from contextlib import ExitStack
import math
import json
from pathlib import Path

from runtime.episode_io import (ResumeError, read_run_info, record_identity, write_json_atomic,
                            write_metrics_atomic, validate_output_entries)


def runtime(info):
    attempts = info.get("attempts", [])
    if not attempts or any(a.get("wall_seconds") is None for a in attempts):
        return None
    return sum(a["wall_seconds"] for a in attempts)


DERIVED = ("merged_metrics.csv", "merged_results.json", "metrics_summary.json")


def merge(directory, expected_episodes=1000):
    from runtime.eval_runtime import output_lock
    directory = Path(directory).resolve()
    if not directory.is_dir():
        raise ResumeError("Output directory does not exist.")
    # Unidentified roots are read-only: do not delete their historical summaries.
    try:
        read_run_info(directory / "run_info.json")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return dict(ok=False, expected=expected_episodes, completed=0, error=str(exc))
    with ExitStack() as locks:
        locks.enter_context(output_lock(directory))
        from runtime.scheduler import worker_fence
        locks.enter_context(worker_fence(directory))
        try:
            read_run_info(directory / "run_info.json")
            validate_output_entries(directory)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return dict(ok=False, expected=expected_episodes, completed=0, error=str(exc))
        for name in DERIVED:
            (directory / name).unlink(missing_ok=True)
        try:
            return _merge(directory, expected_episodes)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            for name in DERIVED:
                (directory / name).unlink(missing_ok=True)
            report = dict(ok=False, expected=expected_episodes, completed=0, error=str(exc))
            write_json_atomic(report, directory / "merge_report.json")
            return report


def _merge(directory, expected_episodes):
    root_path = directory / "run_info.json"
    root_info = read_run_info(root_path)
    settings = root_info["settings"]
    from runtime.eval_runtime import validate_portable_manifest
    validate_portable_manifest(settings["manifest"])
    episodes = settings["manifest"]["episodes"]
    if type(expected_episodes) is not int or expected_episodes < 1 or len(episodes) != expected_episodes:
        raise ResumeError("Manifest count differs from expected episode count.")
    from runtime.episode_io import completed_episodes
    records_by_index = completed_episodes(directory, settings, root_info["run_id"])
    records = list(records_by_index.values())
    valid_keys = {record_identity(r["metrics"]) for r in records}
    missing = [e for e in episodes if record_identity(e) not in valid_keys]
    duplicates, invalid, inconsistent = [], [], []
    worker_info = [dict(attempt_id=a['attempt_id'], workers=a.get('workers', [])) for a in root_info['attempts']]
    total_runtime = runtime(root_info) if root_path.exists() else None
    report = dict(ok=not (missing or duplicates or invalid or inconsistent), expected=len(episodes),
                  completed=len(valid_keys), missing=missing, duplicates=duplicates,
                  invalid_files=invalid, inconsistent=inconsistent, workers=worker_info,
                  total_runtime_seconds=total_runtime,
                  episodes_per_hour=len(valid_keys)*3600/total_runtime if total_runtime else None,
                  runtime_note="Launcher wall time summed over attempts; incomplete/killed launcher attempts yield null. Offline idle time is excluded.")
    write_json_atomic(report, directory / "merge_report.json")
    # Never publish partial/ambiguous metrics as a completed benchmark.
    if report["ok"]:
        records.sort(key=lambda r: r["metrics"]["episode_index"])
        metrics = [r["metrics"] for r in records]
        write_metrics_atomic(metrics, directory / "merged_metrics.csv")
        write_json_atomic(metrics, directory / "merged_results.json")
        summary = dict(episodes=len(metrics),
                       SR=math.fsum(m["success"] for m in metrics)/len(metrics),
                       SPL=math.fsum(m["spl"] for m in metrics)/len(metrics),
                       DTG=math.fsum(m["distance_to_goal"] for m in metrics)/len(metrics))
        write_json_atomic(summary, directory / "metrics_summary.json")
        report["metrics"] = summary
        write_json_atomic(report, directory / "merge_report.json")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-episodes", type=int, default=1000, help="Required complete count; override only for an approved small smoke.")
    parser.add_argument("--format", choices=("text", "json"), default="text",
                        help="Human-readable summary by default; use json for full machine-readable report.")
    args = parser.parse_args()
    report = merge(args.output_dir, args.expected_episodes)
    if args.format == "json":
        print(json.dumps(report, indent=2))
    elif report["ok"]:
        m = report["metrics"]
        print(f"[merge] complete {m['episodes']}/{report['expected']} "
              f"SR={m['SR']:.3f} SPL={m['SPL']:.3f} DTG={m['DTG']:.2f}m")
        print(f"[merge] metrics: {args.output_dir.resolve() / 'metrics_summary.json'}")
    else:
        print(f"[merge] incomplete {report['completed']}/{report['expected']}; "
              f"report: {args.output_dir.resolve() / 'merge_report.json'}")
    if not report["ok"]:
        return 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as exc:
        print(f"Merge rejected: {exc}")
        raise SystemExit(1)
