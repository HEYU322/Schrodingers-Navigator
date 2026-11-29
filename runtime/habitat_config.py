import os
from pathlib import Path

import habitat
from habitat.config.read_write import read_write
from habitat.config.default_structured_configs import (
    CollisionsMeasurementConfig,
    FogOfWarConfig,
    TopDownMapMeasurementConfig,
)
_ROOT_DIR = Path(__file__).resolve().parents[1]
_DATA_ROOT = Path(os.getenv("NAV_DATA_ROOT", str(_ROOT_DIR / "data"))).expanduser()
HM3D_CONFIG_PATH = os.getenv("HM3D_CONFIG_PATH", "benchmark/nav/objectnav/objectnav_hm3d.yaml")
SCENES_DIR = os.getenv("HABITAT_SCENES_DIR", str(_DATA_ROOT / "scenes"))
HM3D_DATA_PATH = os.getenv("HM3D_DATA_PATH", str(_DATA_ROOT / "habitat_task/objectnav_hm3d_v2/{split}/{split}.json.gz"))
HM3D_SCENE_DATASET = os.getenv("HM3D_SCENE_DATASET", str(_DATA_ROOT / "scenes/hm3d_v0.2/val/hm3d_annotated_basis.scene_dataset_config.json"))

def hm3d_config(path:str=HM3D_CONFIG_PATH,stage:str='val',episodes=200,include_top_down_map=True):
    habitat_config = habitat.get_config(path)
    with read_write(habitat_config):
        habitat_config.habitat.dataset.split = stage
        habitat_config.habitat.dataset.scenes_dir = SCENES_DIR
        habitat_config.habitat.dataset.data_path = HM3D_DATA_PATH
        habitat_config.habitat.simulator.scene_dataset = HM3D_SCENE_DATASET
        habitat_config.habitat.environment.iterator_options.num_episode_sample = episodes
        extra_measurements = {
            "top_down_map": TopDownMapMeasurementConfig(
                map_padding=3,
                map_resolution=1024,
                draw_source=True,
                draw_border=True,
                draw_shortest_path=False,
                draw_view_points=True,
                draw_goal_positions=True,
                draw_goal_aabbs=False,
                fog_of_war=FogOfWarConfig(
                    draw=True,
                    visibility_dist=5.0,
                    fov=90,
                ),
            ),
            "collisions": CollisionsMeasurementConfig(),
        }
        if not include_top_down_map:
            extra_measurements.pop("top_down_map")
            habitat_config.habitat.task.measurements.pop("top_down_map", None)
        habitat_config.habitat.task.measurements.update(extra_measurements)
        habitat_config.habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.max_depth=5.0
        habitat_config.habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.normalize_depth=False
        habitat_config.habitat.task.measurements.success.success_distance = 1.0
    return habitat_config


def make_episode_order_resume_safe(habitat_config):
    """Use manifest order regardless of prior iterator/shard history."""
    with read_write(habitat_config):
        iterator_options = habitat_config.habitat.environment.iterator_options
        iterator_options.cycle = False
        iterator_options.shuffle = False
        iterator_options.group_by_scene = False
        iterator_options.max_scene_repeat_episodes = -1
        iterator_options.max_scene_repeat_steps = -1


def evaluation_config(args, manifest):
    """The same measurements and iterator contract for execution and resume."""
    from runtime.output import visualization_mode
    config = hm3d_config(path=args.config, stage=manifest["split"], episodes=-1,
                         include_top_down_map=visualization_mode(args) != "off")
    make_episode_order_resume_safe(config)
    return config
