import argparse
import os
import sys
from pathlib import Path

os.environ["MAGNUM_LOG"] = "quiet"
os.environ["HABITAT_SIM_LOG"] = "quiet"

from runtime.episode_io import (
    ResumeError, episode_identity, write_metrics_atomic,
)


def load_navigation_modules():
    # Called after worker output environment is set; completed resumes need no models.
    global habitat, torch, EpisodeIterator, tqdm
    global Instruct_Mapper, habitat_camera_intrinsic, HM3D_Objnav_Agent
    import habitat
    import torch
    from habitat.core.dataset import EpisodeIterator
    from tqdm import tqdm
    from navigation.mapper import Instruct_Mapper
    from mapping_utils.transform import habitat_camera_intrinsic
    from navigation.agent import HM3D_Objnav_Agent


def validate_device(device_name, device_value):
    parsed = torch.device(device_value)
    if parsed.type != "cuda":
        return
    if not torch.cuda.is_available():
        raise ValueError(
            f"{device_name}={device_value} requested CUDA, but CUDA is not available."
        )
    device_index = 0 if parsed.index is None else parsed.index
    visible_count = torch.cuda.device_count()
    if device_index >= visible_count:
        raise ValueError(
            f"{device_name}={device_value} is invalid: only {visible_count} CUDA device(s) are visible "
            f"inside this process. Check CUDA_VISIBLE_DEVICES or use a remapped index."
        )


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--print-config", action="store_true", help="Print fixed algorithm and resolved resource paths without importing models.")
    parser.add_argument("--preflight", action="store_true", help="Validate manifest/resources/dependencies on CPU; do not run episodes.")
    parser.add_argument("--mapper_resolution", type=float, default=0.05)
    parser.add_argument("--path_resolution", type=float, default=0.2)
    parser.add_argument("--path_scale", type=int, default=5)
    parser.add_argument("--flashworld_device", type=str, default="cuda:0")
    parser.add_argument("--visualization", choices=("off", "basic", "full"), default="off")
    parser.add_argument("--log-level", choices=("quiet", "normal", "verbose"),
                        default=os.getenv("NAV_LOG_LEVEL", "normal"))
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume completed atomic episode results with identical settings.",
    )
    parser.add_argument("--config", default=os.getenv("HM3D_CONFIG_PATH", "benchmark/nav/objectnav/objectnav_hm3d.yaml"))
    parser.add_argument("--episode-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--elastic-worker", action="store_true", help=argparse.SUPPRESS)
    for name in ("worker-id", "scheduler-fd", "fence-fd", "coordinator-pid"):
        parser.add_argument("--" + name, type=int, help=argparse.SUPPRESS)
    return parser.parse_args()


def run_episode(habitat_agent, habitat_env, episode_index, args):
    from shared_inference.backend import uses_request_rng
    if uses_request_rng():
        from shared_inference.protocol import seed_episode
        episode_id, scene_id = args._episode_identity
        global_seed = int(os.environ.get("NAV_GLOBAL_EVAL_SEED", "0"))
        seed_episode(global_seed, scene_id, episode_id)
        habitat_agent.mapper.dream_pipeline.set_episode(global_seed, scene_id, episode_id)
    habitat_agent.reset()
    habitat_agent.make_plan()
    recovery_exhausted = False
    while not habitat_env.episode_over and habitat_agent.episode_steps < 495:
        if habitat_agent.step() is False:  # Explicit bounded navigation recovery failure.
            recovery_exhausted = True
            break

    # A panoramic replan can perform the final simulator step without another
    # observation update. Always read the final metrics from the environment.
    habitat_agent.metrics = habitat_env.get_metrics()
    elapsed = getattr(habitat_env, '_elapsed_steps', None)
    environment = getattr(getattr(habitat_env, '_config', None), 'environment', None)
    limit = getattr(environment, 'max_episode_steps', None)
    args._termination = ('TASK_STOP' if getattr(getattr(habitat_env, 'task', None), 'is_stop_called', False) else
                         'RECOVERY_EXHAUSTED' if recovery_exhausted else
                         'SIMULATOR_LIMIT' if habitat_env.episode_over and isinstance(elapsed, int)
                         and isinstance(limit, int) and elapsed >= limit else
                         'ENV_EPISODE_OVER' if habitat_env.episode_over else 'ACTION_BUDGET')
    if habitat_agent.save_visualizations:
        habitat_agent.save_trajectory(habitat_agent.visualization_dir)

    episode_id, scene_id = episode_identity(habitat_env.current_episode)
    return {
        "episode_index": episode_index,
        "episode_id": episode_id,
        "scene_id": scene_id,
        "success": habitat_agent.metrics["success"],
        "spl": habitat_agent.metrics["spl"],
        "distance_to_goal": habitat_agent.metrics["distance_to_goal"],
        "object_goal": habitat_agent.instruct_goal,
    }


class EpisodeEvaluator:
    """One persistent model stack per worker; coordinator supplies each episode."""
    def __init__(self, args):
        from runtime.episode_io import load_manifest, record_identity
        from runtime.eval_runtime import scene_key
        from runtime.output import visualization_mode
        self.args = args
        self.visualization = visualization_mode(args)
        self.manifest = load_manifest(args.episode_manifest)
        self.env = None
        self.previous_cwd = Path.cwd()
        load_navigation_modules()
        validate_device("flashworld_device", "cuda:0")
        from runtime.habitat_config import evaluation_config
        config = evaluation_config(args, self.manifest)
        from mapping_utils.favm_risk import validate_sensor_geometry
        validate_sensor_geometry(config)
        self.config = config
        dataset = habitat.make_dataset(config.habitat.dataset.type, config=config.habitat.dataset)
        self.by_identity = {(str(e.episode_id), scene_key(e.scene_id, config.habitat.dataset.scenes_dir)): e
                            for e in dataset.episodes}
        if len(self.by_identity) != len(dataset.episodes):
            raise ResumeError("Duplicate identities in the Habitat dataset.")
        dataset.episodes = [self.by_identity[record_identity(item)] for item in self.manifest['episodes']]
        from shared_inference.protocol import seed_episode
        seed_episode(0, "model-initialization", "v5")
        try:
            self.env = habitat.Env(config, dataset=dataset)
            self.mapper = Instruct_Mapper(habitat_camera_intrinsic(config), pcd_resolution=args.mapper_resolution,
                                         grid_resolution=args.path_resolution, grid_size=args.path_scale,
                                         flashworld_device="cuda:0", visualization=self.visualization)
            self.agent = HM3D_Objnav_Agent(self.env, self.mapper, visualization=self.visualization)
            directory = Path(os.environ['NAV_OUTPUT_DIR']) / os.environ['NAV_RUN_NAME']
            directory.mkdir(parents=True, exist_ok=True)
            os.chdir(directory)
        except BaseException:
            self.close()
            raise

    def evaluate(self, index, item):
        from runtime.episode_io import record_identity, native_episode_metrics
        from runtime.eval_runtime import scene_key
        from shared_inference.protocol import episode_seed
        args = self.args
        args._episode_identity = record_identity(item)
        directory = Path(os.environ["NAV_OUTPUT_DIR"]) / os.environ["NAV_RUN_NAME"]
        self.agent.visualization_dir = (directory / "visualizations" / f"episode_{index:06d}"
                                        if self.visualization != "off" else None)
        self.env.episode_iterator = EpisodeIterator([self.by_identity[record_identity(item)]], cycle=False,
            shuffle=False, group_by_scene=False, max_scene_repeat_episodes=-1, max_scene_repeat_steps=-1)
        # Habitat/renderer RNG is also keyed to the canonical episode, never worker rank.
        self.env.seed(episode_seed(self.manifest['seed'], item['scene_id'], item['episode_id']) % (2**32))
        metric = run_episode(self.agent, self.env, index, args)
        metric['scene_id'] = scene_key(metric['scene_id'], self.config.habitat.dataset.scenes_dir)
        result = dict(metrics=native_episode_metrics(metric), termination=args._termination,
                      steps=self.agent.episode_steps)
        if self.agent.visualization_dir is not None:
            result["visualization_dir"] = str(self.agent.visualization_dir.relative_to(Path(os.environ["NAV_OUTPUT_DIR"])))
        return result

    def close(self):
        os.chdir(self.previous_cwd)
        if self.env is not None:
            self.env.close()
            self.env = None


def main():
    from runtime.eval_runtime import load_repo_dotenv, prepare_environment, preflight
    load_repo_dotenv()
    from runtime.optimizations import configure_threads
    configure_threads()
    args = get_args()
    import json
    if getattr(args, "elastic_worker", False):
        from runtime.scheduler import worker_main
        return worker_main(args)
    resolved = prepare_environment(args)
    if args.print_config:
        from dream_utils.metric_geometry import geometry_settings
        from mapping_utils.favm_risk import validated_risk_config, risk_run_settings
        from dream_utils.occluder_trajectory_sampler import sampler_settings
        algorithm = dict(geometry=geometry_settings(), risk=risk_run_settings(validated_risk_config()),
                         trajectory=sampler_settings())
        print(json.dumps(dict(algorithm=algorithm, resources=resolved), indent=2))
        return 0
    if args.episode_manifest is None:
        raise ResumeError("Evaluation requires --episode-manifest and --output-dir. Prepare one with launch_parallel_eval.py --prepare-only; see README.md.")
    if args.episode_manifest is not None:
        from runtime.episode_io import load_manifest
        if args.preflight:
            checked = preflight(args, load_manifest(args.episode_manifest))
            print(json.dumps(checked, indent=2))
            return 0
        from launch_parallel_eval import launch
        args.mode = "independent"
        args.groups = 1
        # Resolve the first visible GPU lazily only if any episodes remain.
        args.gpus = None
        args.nav_workers = 1
        args.glee_gpus = args.flashworld_gpus = args.nav_gpus = None
        args.glee_replicas = args.flashworld_replicas = None
        args.min_free_memory_mib, args.max_gpu_utilization, args.worker_timeout = 0, 100, 7200
        return launch(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ModuleNotFoundError as exc:
        print(f"Missing dependency {exc.name!r}; see ENVIRONMENT.md.", file=sys.stderr)
        raise SystemExit(2)
    except (ResumeError, ValueError, FileNotFoundError) as exc:
        print(f"Evaluation configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2)
