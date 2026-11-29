import csv
import os
import tempfile
from pathlib import Path


METRICS_FIELDNAMES = (
    "episode_index",
    "episode_id",
    "scene_id",
    "success",
    "spl",
    "distance_to_goal",
    "object_goal",
)

class ResumeError(ValueError):
    """Raised when an existing metrics file cannot be resumed safely."""


def write_metrics_atomic(metrics, path):
    """Atomically replace a metrics CSV with complete episode records."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as csv_file:
            tmp_path = Path(csv_file.name)
            writer = csv.DictWriter(csv_file, fieldnames=METRICS_FIELDNAMES)
            writer.writeheader()
            writer.writerows(metrics)
            csv_file.flush()
            os.fsync(csv_file.fileno())

        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def episode_identity(episode):
    return str(episode.episode_id), str(episode.scene_id)


def write_json_atomic(value, path):
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.",
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def record_identity(record):
    return str(record["episode_id"]), str(record["scene_id"])


def load_manifest(path):
    import json
    manifest = json.loads(Path(path).read_text())
    from runtime.eval_runtime import validate_portable_manifest
    return validate_portable_manifest(manifest)


def validate_run_id(run_id):
    if (not isinstance(run_id, str) or len(run_id) != 32
            or any(c not in "0123456789abcdef" for c in run_id)):
        raise ResumeError("Missing/invalid run_id; prepare a new run directory.")
    return run_id


def validate_run_settings(settings):
    """Validate the actual evaluation identity without file-format labels."""
    import math
    from runtime.eval_runtime import validate_portable_manifest
    if not isinstance(settings, dict) or settings.get("mode") not in ("independent", "shared"):
        raise ResumeError("Missing/invalid evaluation mode.")
    settings["manifest"] = validate_portable_manifest(settings.get("manifest"))
    required_fields = {
        "future_geometry": ("frame", "units", "pose_source", "first_camera", "radius"),
        "trajectory_sampling": ("mode", "config", "refinement"),
        "prompt_config": ("chainon_prompt", "gpt4v_prompt", "text_thinking", "vision_thinking"),
        "target_verifier": ("model", "prompt", "max_tokens", "max_candidates", "max_requests", "max_attempts"),
        "options": ("mapper_resolution", "path_resolution", "path_scale", "visualization"),
        "runtime": ("NAV_TEXT_MODEL", "NAV_VISION_MODEL", "NAV_REQUEST_LOCAL_RNG", "NAV_GLOBAL_EVAL_SEED"),
        "resources": ("NAV_DATA_ROOT", "HABITAT_SCENES_DIR", "HM3D_DATA_PATH", "HM3D_SCENE_DATASET",
                      "GLEE_CONFIG_PATH", "GLEE_CHECKPOINT_PATH", "FLASHWORLD_CHECKPOINT_PATH",
                      "GLEE_CLIP_PATH", "WAN_MODEL_PATH"),
        "habitat_config": ("habitat",),
        "risk": ("risk_mode", "parameters", "evidence_policy", "path_dimension", "weight"),
    }
    for key, fields in required_fields.items():
        if not isinstance(settings.get(key), dict) or any(field not in settings[key] for field in fields):
            raise ResumeError(f"Missing/invalid evaluation settings: {key}.")
    for key in ("NAV_TEXT_MODEL", "NAV_VISION_MODEL"):
        if not isinstance(settings["runtime"][key], str) or not settings["runtime"][key]:
            raise ResumeError("Missing model identity.")
    if not isinstance(settings.get("config"), str) or not settings["config"]:
        raise ResumeError("Missing Habitat configuration path.")
    if (settings.get("flashworld_device") != "cuda:0"
            or type(settings.get("action_budget")) is not int or settings["action_budget"] < 1):
        raise ResumeError("Invalid device/action budget.")
    options = settings["options"]
    for key in ("mapper_resolution", "path_resolution"):
        value = options.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ResumeError(f"Invalid {key}.")
    if (type(options.get("path_scale")) is not int or options["path_scale"] < 1
            or options.get("visualization") not in ("off", "basic", "full")):
        raise ResumeError("Invalid path scale/visualization.")
    if any(not isinstance(settings["resources"][key], str) or not settings["resources"][key]
           for key in required_fields["resources"]):
        raise ResumeError("Missing resource paths/model IDs.")
    # JSON values must be finite, including nested task/configuration parameters.
    import json
    try:
        json.dumps(settings, allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise ResumeError("Invalid nonfinite/non-JSON evaluation settings.") from exc


def validate_attempts(info):
    """Return registered workers per attempt; wall time is diagnostic, not identity."""
    import math
    owners = {}
    for attempt in info["attempts"]:
        if not isinstance(attempt, dict):
            raise ResumeError("Invalid attempt metadata.")
        attempt_id = validate_run_id(attempt.get("attempt_id"))
        if attempt_id in owners or attempt.get("mode") != info["settings"]["mode"]:
            raise ResumeError("Duplicate attempt or inconsistent attempt mode.")
        workers = attempt.get("workers")
        if not isinstance(workers, list):
            raise ResumeError("Missing attempt workers.")
        ids = set()
        for worker in workers:
            if (not isinstance(worker, dict) or type(worker.get("worker_id")) is not int
                    or worker["worker_id"] < 0 or worker["worker_id"] in ids):
                raise ResumeError("Invalid/duplicate attempt worker.")
            ids.add(worker["worker_id"])
        wall = attempt.get("wall_seconds")
        if wall is not None and (type(wall) not in (int, float) or not math.isfinite(wall) or wall < 0):
            raise ResumeError("Invalid attempt wall time.")
        owners[attempt_id] = ids
    return owners


def validate_output_entries(directory):
    allowed = {"run_info.json", ".run.lock", ".workers.lock", "episodes", "attempts",
               "progress.json", "scheduler_state.json", "merge_report.json",
               "merged_metrics.csv", "merged_results.json", "metrics_summary.json"}
    for path in directory.iterdir():
        if path.name.startswith(".") and path.name.endswith(".tmp"):
            continue  # Incomplete atomic writes never become completion records.
        if path.name not in allowed:
            continue  # Unrelated user files do not affect canonical evaluation records.
        if path.is_symlink() or path.is_dir() != (path.name in {"episodes", "attempts"}):
            raise ResumeError(f"Invalid/nonlocal evaluation entry: {path.name}")


def read_run_info(path):
    import json
    info = json.loads(Path(path).read_text())
    if (not isinstance(info, dict) or not isinstance(info.get("settings"), dict)
            or not isinstance(info.get("attempts"), list)):
        raise ResumeError("Unsupported or incomplete run metadata; prepare a new run directory.")
    validate_run_id(info.get("run_id"))
    validate_run_settings(info["settings"])
    validate_attempts(info)
    return info


def read_episode_result(path):
    import json
    record = json.loads(Path(path).read_text())
    return validate_episode_result(record)


def native_episode_metrics(metrics):
    """Copy live Habitat numeric scalars to JSON types before coordinator validation.

    NumPy float16/32/64 and integer .item() conversion preserves their value.
    Arrays, booleans, complex and extended-precision scalars are not coerced into
    valid metrics. The strict validator still rejects unsupported/nonfinite data.
    """
    import numpy as np
    result = dict(metrics)
    for key in ("success", "spl", "distance_to_goal"):
        value = result[key]
        if isinstance(value, (np.integer, np.floating)):
            result[key] = value.item()
    return result


def validate_episode_result(record):
    import math
    if not isinstance(record, dict) or not isinstance(record.get("metrics"), dict):
        raise ResumeError("Invalid result/metrics object.")
    metric = record["metrics"]
    if any(k not in metric for k in METRICS_FIELDNAMES):
        raise ResumeError("Missing metrics fields.")
    if (any(not isinstance(metric[k], str) or not metric[k] for k in ("episode_id", "scene_id", "object_goal"))
            or type(metric["episode_index"]) is not int or metric["episode_index"] < 0):
        raise ResumeError("Invalid episode identity/index.")
    for key in ("success", "spl", "distance_to_goal"):
        if type(metric[key]) not in (int, float):
            value_type = type(metric[key])
            raise ResumeError(f"Invalid {key} type: {value_type.__module__}.{value_type.__name__}; expected int/float.")
        if not math.isfinite(metric[key]):
            raise ResumeError(f"Invalid {key}: nonfinite value.")
    if metric["success"] not in (0, 1) or not 0 <= metric["spl"] <= metric["success"] or metric["distance_to_goal"] < 0:
        raise ResumeError("Metrics outside valid SR/SPL/DTG ranges.")
    if type(record.get("steps")) is not int or record["steps"] < 0:
        raise ResumeError("Invalid step count.")
    if record.get("mode") not in ("independent", "shared"):
        raise ResumeError("Invalid result mode.")
    if type(record.get("worker_id")) is not int or record["worker_id"] < 0:
        raise ResumeError("Invalid worker identity.")
    validate_run_id(record.get("attempt_id"))
    if record.get("termination") not in {"TASK_STOP", "RECOVERY_EXHAUSTED", "SIMULATOR_LIMIT", "ENV_EPISODE_OVER", "ACTION_BUDGET"}:
        raise ResumeError("Missing/invalid completion reason.")
    validate_run_id(record.get("run_id"))
    return record


def completed_episodes(directory, settings, run_id, *, info=None):
    """Validate canonical records; reuse already-read run metadata when available."""
    validate_run_id(run_id)
    directory = Path(directory)
    if info is None:
        info = read_run_info(directory / "run_info.json")
    if info["run_id"] != run_id or info["settings"] != settings:
        raise ResumeError("Completion scan differs from run metadata.")
    owners = validate_attempts(info)
    validate_output_entries(directory)
    episodes = settings["manifest"]["episodes"]
    completed = {}
    for path in sorted((directory / "episodes").glob("*")):
        if path.name.startswith(".") and path.name.endswith(".tmp"):
            continue  # An interrupted atomic write is not a completion marker.
        if not path.is_file() or path.is_symlink():
            raise ResumeError("Episode result must be a regular local file.")
        record = read_episode_result(path)
        if record["worker_id"] not in owners.get(record["attempt_id"], set()):
            raise ResumeError("Result belongs to an unregistered attempt/worker.")
        index = record["metrics"]["episode_index"]
        if record["run_id"] != run_id or record["mode"] != settings["mode"]:
            raise ResumeError("Result run_id/mode differs from this run.")
        if index >= len(episodes) or record_identity(record["metrics"]) != record_identity(episodes[index]):
            raise ResumeError("Result identity/index differs from manifest.")
        if path.name != f"{index:06d}.json" or index in completed:
            raise ResumeError("Duplicate or noncanonical episode result filename.")
        completed[index] = record
    return completed


def run_settings(args, manifest):
    """Small explicit compatibility fields; credentials/endpoints are never saved."""
    root = Path(__file__).resolve().parents[1]
    from runtime.eval_runtime import validate_portable_manifest
    manifest = validate_portable_manifest(manifest)
    from dream_utils.metric_geometry import geometry_settings
    from mapping_utils.favm_risk import validated_risk_config, risk_run_settings
    from runtime.output import visualization_mode
    risk_config = validated_risk_config()
    from dream_utils.occluder_trajectory_sampler import sampler_settings
    from llm_utils.prompt_config import DEFAULT_LLM_VLM_CONFIG, resolved_prompt_config
    from navigation.target_verifier import settings as target_verifier_settings
    env_names = ("NAV_DATA_ROOT", "HABITAT_SCENES_DIR", "HM3D_DATA_PATH", "HM3D_SCENE_DATASET",
                 "GLEE_CONFIG_PATH", "GLEE_CHECKPOINT_PATH", "GLEE_CLIP_PATH",
                 "FLASHWORLD_CHECKPOINT_PATH", "WAN_MODEL_PATH", "NAV_TEXT_MODEL", "NAV_VISION_MODEL",
                 "NAV_SEND_THINKING_CONFIG", "NAV_API_TIMEOUT", "NAV_API_VERIFY_TLS",
                 "NAV_MODEL_BACKEND", "NAV_REQUEST_LOCAL_RNG", "NAV_GLOBAL_EVAL_SEED")
    settings = dict(mode=getattr(args, "mode", "independent"),
                config=args.config, manifest=manifest,
                prompt_config=resolved_prompt_config(),
                target_verifier=target_verifier_settings(),
                options=dict(mapper_resolution=args.mapper_resolution,
                             path_resolution=args.path_resolution,
                             path_scale=args.path_scale,
                             visualization=visualization_mode(args)),
                flashworld_device="cuda:0", action_budget=495,
                runtime={name: os.environ.get(name, DEFAULT_LLM_VLM_CONFIG.get(name, "")) for name in env_names})

    settings["future_geometry"] = geometry_settings()
    settings["risk"] = risk_run_settings(risk_config, root)
    settings["trajectory_sampling"] = sampler_settings()
    from runtime.eval_runtime import resources, validate_dataset
    resolved = resources()
    validate_dataset(manifest, resolved)
    settings["resources"] = resolved
    from runtime.habitat_config import evaluation_config
    from omegaconf import OmegaConf
    config = evaluation_config(args, manifest)
    settings["habitat_config"] = OmegaConf.to_container(config, resolve=True)
    validate_run_settings(settings)
    return settings


def ensure_run_info(path, settings, resume, run_id=None):
    from uuid import uuid4
    path = Path(path)
    validate_run_settings(settings)
    if run_id is not None:
        validate_run_id(run_id)
    if path.exists():
        existing = read_run_info(path)
        if existing["settings"] != settings:
            raise ResumeError(f"Run settings differ from {path}; use the original settings or a new output directory.")
        if run_id is not None and existing["run_id"] != run_id:
            raise ResumeError("Worker run_id differs from launcher metadata.")
        if not resume:
            raise ResumeError(f"Run already exists at {path.parent}; use --resume or a new output directory.")
        return existing
    # Locks are created before metadata. Every other existing entry needs an owner.
    if path.parent.exists() and any(p.name in {"episodes", "attempts"} for p in path.parent.iterdir()):
        raise ResumeError("Episode/attempt records exist without run_info; refusing unidentified results.")
    info = {"run_id": run_id or uuid4().hex, "settings": settings, "attempts": []}
    write_json_atomic(info, path)
    return info
