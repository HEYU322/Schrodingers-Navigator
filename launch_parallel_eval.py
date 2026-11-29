"""Prepare a fixed manifest or run the elastic episode coordinator (1–8 GPUs)."""
import argparse
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

from runtime.episode_io import (ensure_run_info, load_manifest,
                            run_settings, write_json_atomic)

ROOT = Path(__file__).resolve().parent


def add_evaluation_arguments(parser):
    parser.add_argument("--config", default=os.getenv("HM3D_CONFIG_PATH", "benchmark/nav/objectnav/objectnav_hm3d.yaml"))
    parser.add_argument("--episode-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--mapper_resolution", type=float, default=.05)
    parser.add_argument("--path_resolution", type=float, default=.2)
    parser.add_argument("--path_scale", type=int, default=5)
    parser.add_argument("--visualization", choices=("off", "basic", "full"), default="off",
                        help="off=metrics only; basic=navigation videos; full=videos, maps and imagination artifacts.")


def prepare_manifest(args):
    # Dataset/config only: no Habitat Env, simulator, mapper or model construction.
    import habitat
    from runtime.habitat_config import hm3d_config
    if args.episodes < 1 or args.seed < 0:
        raise ValueError("--episodes must be positive.")
    config = hm3d_config(path=args.config, stage="val", episodes=-1)
    dataset = habitat.make_dataset(config.habitat.dataset.type, config=config.habitat.dataset)
    from runtime.eval_runtime import scene_key, validate_portable_manifest
    episodes = sorted(dataset.episodes, key=lambda e: (scene_key(e.scene_id, config.habitat.dataset.scenes_dir), str(e.episode_id)))
    if len({(str(e.episode_id), scene_key(e.scene_id, config.habitat.dataset.scenes_dir)) for e in episodes}) != len(episodes):
        raise ValueError("Duplicate dataset episode identities.")
    if args.episodes > len(episodes):
        raise ValueError(f"Requested {args.episodes} episodes, but validation has only {len(episodes)}.")
    if args.episodes == len(episodes):
        # Full validation uses every episode in the stable, sorted order.
        selected = episodes
        selection = "all_validation_episodes_sorted_scene_episode"
    else:
        # Smaller evaluation sets retain reproducible seeded sampling.
        selected = random.Random(args.seed).sample(episodes, args.episodes)
        selection = "sorted_scene_episode_then_seeded_sample_without_replacement"
    manifest = dict(split="val", seed=args.seed, selection=selection,
                    episodes=[dict(global_index=index, episode_id=str(e.episode_id),
                                   scene_id=scene_key(e.scene_id, config.habitat.dataset.scenes_dir))
                              for index, e in enumerate(selected)])
    validate_portable_manifest(manifest)
    if args.episode_manifest.exists():
        if load_manifest(args.episode_manifest) != manifest:
            raise ValueError("Manifest exists with different contents; select another filename.")
    else:
        write_json_atomic(manifest, args.episode_manifest)
    print(f"[eval] manifest={args.episode_manifest.resolve()} episodes={len(selected)}")


def select_evaluation_devices(args):
    """Resolve physical GPU assignment only when episodes will actually execute."""
    from runtime.scheduler import parse_gpus, gpu_inventory, select_devices
    inventory = gpu_inventory()
    visibility = os.getenv("CUDA_VISIBLE_DEVICES")
    if getattr(args, "gpus", None) is None:
        # The direct single-GPU entry point selects the first visible GPU.
        if args.mode != "independent":
            raise ValueError("Automatic GPU selection requires independent mode.")
        for index in inventory:
            try:
                devices = select_devices([index], inventory, visibility)
                break
            except ValueError:
                continue
        else:
            raise ValueError("No visible physical GPU; use the parallel launcher for explicit selection.")
    else:
        ids = parse_gpus(args.gpus)
        devices = select_devices(ids, inventory, visibility)
    if args.mode == "shared":
        from shared_inference.config import topology
        args.shared_topology = topology(args, devices)
    elif any(x is not None for x in (args.glee_gpus, args.flashworld_gpus, args.nav_gpus,
                                     args.glee_replicas, args.flashworld_replicas)):
        raise ValueError("Model-role options require shared mode.")
    if args.mode == "independent" and args.nav_workers is not None and args.nav_workers != len(devices):
        raise ValueError("Independent mode requires exactly one navigation worker per selected GPU.")
    return devices


def launch(args):
    from runtime.output import visualization_mode
    args.visualization = visualization_mode(args)
    from runtime.eval_runtime import output_lock, preflight
    from runtime.scheduler import validate_capacity, worker_fence, coordinate
    if args.output_dir is None:
        raise ValueError("--output-dir is required to launch workers.")
    if getattr(args, "progress_every", 25) < 1:
        raise ValueError("--progress-every must be positive.")
    if args.mode == "independent" and args.groups != 1:
        raise ValueError("--groups requires shared mode.")
    if args.nav_workers is not None and args.nav_workers < 1:
        raise ValueError("--nav-workers must be positive.")
    if args.worker_timeout <= 0 or not __import__('math').isfinite(args.worker_timeout):
        raise ValueError("--worker-timeout must be finite and positive.")
    args.output_dir = args.output_dir.resolve()
    args.episode_manifest = args.episode_manifest.resolve()
    manifest = load_manifest(args.episode_manifest)
    if os.environ.get("NAV_MODEL_BACKEND", "local") != "local" or os.environ.get("NAV_SHARED_CONFIG"):
        raise ValueError("Remove inherited NAV_MODEL_BACKEND/NAV_SHARED_CONFIG; the launcher owns backend selection.")
    # Evaluation randomness is per canonical episode/request, independent of assignment order.
    if os.environ.get("NAV_REQUEST_LOCAL_RNG", "1") != "1":
        raise ValueError("Evaluation requires NAV_REQUEST_LOCAL_RNG=1; unset the old override.")
    if os.environ.get("NAV_GLOBAL_EVAL_SEED", str(manifest["seed"])) != str(manifest["seed"]):
        raise ValueError("NAV_GLOBAL_EVAL_SEED must equal the manifest seed.")
    os.environ.update(NAV_MODEL_BACKEND="shared" if args.mode == "shared" else "local",
                      NAV_REQUEST_LOCAL_RNG="1", NAV_GLOBAL_EVAL_SEED=str(manifest["seed"]))
    args.flashworld_device = "cuda:0"
    if args.preflight:
        devices = select_evaluation_devices(args)
        checked = preflight(args, manifest)
        # Admission checks are optional and identical in shared/independent modes.
        # Estimated VRAM for individual model replicas is not a launch gate.
        validate_capacity(devices, args.min_free_memory_mib, args.max_gpu_utilization)
        budget = {d['index']: args.min_free_memory_mib for d in devices}
        print(json.dumps(dict(**checked, mode=args.mode, devices=devices,
                              placement=getattr(args, 'shared_topology', None), admission_memory_mib=budget)), flush=True)
        return 0
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        with output_lock(args.output_dir), worker_fence(args.output_dir) as fence:
            info_path = args.output_dir / "run_info.json"
            from runtime.episode_io import completed_episodes, read_run_info
            info = read_run_info(info_path) if info_path.exists() else None
            if info is not None and info["settings"]["mode"] != args.mode:
                raise ValueError("Cannot mix independent and shared results in one output directory.")
            settings = run_settings(args, manifest)
            if info is not None:
                if info["settings"] != settings or not args.resume:
                    raise ValueError("Existing run requires --resume with identical evaluation settings.")
                # Validate canonical results once while holding both lifetime locks.
                complete = completed_episodes(args.output_dir, settings, info["run_id"], info=info)
            else:
                complete = {}
            if len(complete) == len(manifest["episodes"]):
                # No GPU inventory, CPU dataset scan, models or new attempt are needed.
                if getattr(args, "log_level", "normal") != "quiet":
                    print(f"[eval] resume already complete: {len(complete)}/{len(manifest['episodes'])} "
                          f"validated episodes; no GPU or worker started.", flush=True)
                return 0
            devices = select_evaluation_devices(args)
            # Keep the one real-dataset CPU check for each executing attempt.
            preflight(args, manifest)
            validate_capacity(devices, args.min_free_memory_mib, args.max_gpu_utilization)
            if info is None:
                info = ensure_run_info(info_path, settings, args.resume)
            return coordinate(args, info, devices, fence, completed=complete)
    finally:
        signal.signal(signal.SIGTERM, previous)


def parse_arguments(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    add_evaluation_arguments(parser)
    parser.add_argument("--config-file", type=Path, help="YAML options; explicit CLI arguments override YAML.")
    parser.add_argument("--mode", choices=("independent", "shared"), default="independent")
    parser.add_argument("--gpus", default="0", help="Physical GPU indices, comma lists/ranges; respects CUDA visibility.")
    parser.add_argument("--workers", "--nav-workers", dest="nav_workers", type=int,
                        help="Navigation workers per shared group; independent mode requires one per GPU.")
    parser.add_argument("--groups", type=int, default=1,
                        help="Split the ordered GPU pool into equal disjoint shared groups (default 1).")
    parser.add_argument("--glee-gpus")
    parser.add_argument("--flashworld-gpus")
    parser.add_argument("--nav-gpus")
    parser.add_argument("--glee-replicas", type=int, help="Replicas per group; default one per selected role GPU in each group.")
    parser.add_argument("--flashworld-replicas", type=int, help="Replicas per group; default one per selected role GPU in each group.")
    parser.add_argument("--service-start-timeout", type=float, default=1800)
    parser.add_argument("--service-timeout", type=float, default=900)
    parser.add_argument("--queue-timeout", type=float, default=1800)
    parser.add_argument("--io-timeout", type=float, default=120)
    parser.add_argument("--max-shm-mib", type=int, default=2048, help="Per-request input/output shared-memory limit.")
    parser.add_argument("--min-free-memory-mib", type=int, default=0,
                        help="Optional minimum free memory (MiB); default 0 disables heuristic admission blocking.")
    parser.add_argument("--max-gpu-utilization", type=int, default=100)
    parser.add_argument("--worker-timeout", type=float, default=7200, help="Fail entire attempt after worker startup/episode/shutdown deadline in seconds.")
    parser.add_argument("--prepare-only", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--preflight", action="store_true", help="Check CPU resources, GPU selection and optional user-specified GPU admission limits without loading models.")
    parser.add_argument("--log-level", choices=("quiet", "normal", "verbose"),
                        default=os.getenv("NAV_LOG_LEVEL", "normal"),
                        help="Coordinator and worker console detail; normal prints periodic committed progress.")
    parser.add_argument("--progress-every", type=int, default=25,
                        help="Print and save an interim summary after every N newly committed episodes.")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config-file", type=Path)
    config_path = config_parser.parse_known_args(argv)[0].config_file
    tokens = []
    if config_path:
        import yaml
        config = yaml.safe_load(config_path.read_text())
        if not isinstance(config, dict):
            raise ValueError("YAML configuration must be a mapping.")
        actions = {a.dest: a for a in parser._actions if a.dest not in ('help', 'config_file')}
        actions['workers'] = actions['nav_workers']
        for key, value in config.items():
            key = key.replace('-', '_')
            if key not in actions:
                raise ValueError(f"Unknown YAML option: {key}")
            action = actions[key]
            if isinstance(action, (argparse._StoreTrueAction, argparse.BooleanOptionalAction)):
                if type(value) is not bool:
                    raise ValueError(f"YAML {key} must be boolean.")
                if value:
                    tokens.append(action.option_strings[0])
                elif isinstance(action, argparse.BooleanOptionalAction):
                    tokens.append(action.option_strings[1])
            else:
                if isinstance(value, (list, dict)) or value is None:
                    raise ValueError(f"YAML {key} must be a scalar (quote GPU lists/ranges).")
                tokens.extend((action.option_strings[0], str(value)))
    return parser.parse_args(tokens + argv)


def main():
    from runtime.eval_runtime import load_repo_dotenv, prepare_environment
    load_repo_dotenv()
    from runtime.optimizations import configure_threads
    configure_threads()
    args = parse_arguments()
    prepare_environment(args)
    if args.prepare_only:
        prepare_manifest(args)
        return 0
    return launch(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ModuleNotFoundError as exc:
        print(f"Missing dependency {exc.name!r}; see ENVIRONMENT.md.", file=sys.stderr)
        raise SystemExit(2)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"Evaluation configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2)
    except KeyboardInterrupt:
        raise SystemExit(130)
