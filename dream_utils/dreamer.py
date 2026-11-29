"""High-level orchestration for imagined FlashWorld trajectories."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dream_utils.camera_utils import (
    build_trajectory_list,
    convert_camera_trajs_to_opengl,
)
from dream_utils.flashworld import Flashworld
from dream_utils.gaussian import gs_merge, gs_to_o3d
from dream_utils.semantic_gs import semantic_gs_from_arrays
from dream_utils.metric_geometry import (MAP_FRAME, POSE_SOURCE, flashworld_source,
                                         metric_sensor_view, sensor_pose)


DEFAULT_TRAJECTORY_FRAMES = 16
DEFAULT_FLASHWORLD_RESOLUTION = (24, 480, 704)
DEFAULT_MOVEMENT_DISTANCE_FACTOR = 5
DEFAULT_RANDOM_SEED = 42


@dataclass
class DreamResult:
    gs: np.ndarray
    semantic_gs: np.ndarray
    labels: np.ndarray
    class_to_id: dict
    geometry_metadata: dict | None = None
    risk_trajectories: list | None = None

    def to_point_cloud(self):
        return gs_to_o3d(self.gs)


class DreamPipeline:
    """
    Stable high-level entry point for upper-layer code.

    The pipeline owns the lazy FlashWorld instance and hides the internal
    dream_utils orchestration from callers.
    """

    def __init__(
        self,
        camera_intrinsic,
        *,
        device: str = "cuda:0",
        flashworld: Flashworld | None = None,
    ):
        self.camera_intrinsic = np.asarray(camera_intrinsic, dtype=np.float32)
        self.device = device
        self._flashworld = flashworld
        self._request_episode = None
        self._imagination_index = 0

    def set_episode(self, global_eval_seed, scene_id, episode_id):
        self._request_episode = (int(global_eval_seed), str(scene_id), str(episode_id))
        self._imagination_index = 0

    @property
    def flashworld(self) -> Flashworld:
        if self._flashworld is None:
            from shared_inference.backend import make_flashworld
            self._flashworld = make_flashworld(device=self.device)
        return self._flashworld

    def imagine(
        self,
        position,
        rotation,
        percevior,
        rgb=None,
        depth=None,
        flashworld_video_dir: str | Path | None = None,
        flashworld_video_prefix: str = "flashworld",
    ) -> DreamResult:
        sensor_pose(position, rotation)
        geometry_metadata = {}
        geometry_kwargs = dict(geometry_metadata=geometry_metadata)
        risk_config = getattr(self, "risk_config", None)
        risk_trajectories = [] if risk_config is not None else None
        if risk_trajectories is not None:
            geometry_kwargs.update(risk_trajectories=risk_trajectories, risk_config=risk_config)
        from shared_inference.backend import uses_request_rng
        identities = None
        if uses_request_rng():
            from shared_inference.protocol import RequestIdentity, TRAJECTORY_IDS
            if self._request_episode is None:
                raise RuntimeError("Call DreamPipeline.set_episode before request-local imagination")
            identities = [RequestIdentity.create(*self._request_episode, self._imagination_index, t)
                          for t in TRAJECTORY_IDS]
            self._imagination_index += 1
        gs_merged, sem_gs_merged, merged_labels, global_class_to_id = dreamer(
            position=position,
            rotation=rotation,
            intrinsic=self.camera_intrinsic,
            percevior=percevior,
            flashworld=self.flashworld,
            rgb=rgb,
            depth=depth,
            flashworld_video_dir=flashworld_video_dir,
            flashworld_video_prefix=flashworld_video_prefix,
            request_identities=identities,
            **geometry_kwargs,
        )
        return DreamResult(
            gs=gs_merged,
            semantic_gs=sem_gs_merged,
            labels=merged_labels,
            class_to_id=global_class_to_id,
            geometry_metadata=geometry_metadata,
            risk_trajectories=risk_trajectories,
        )


def _c2w_from_habitat_pose(pos_hab: np.ndarray, rot_hab: np.ndarray) -> np.ndarray:
    """Convert Habitat pose to the original c2w convention used by trajectory generation."""
    transform = np.array(
        [
            [1, 0, 0],
            [0, 0, 1],
            [0, 1, 0],
        ],
        dtype=np.float32,
    )

    pos_orig = np.array([pos_hab[0], pos_hab[2], pos_hab[1]], dtype=np.float32)
    rot_orig = transform.T @ rot_hab

    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, :3] = rot_orig
    c2w[:3, 3] = pos_orig
    return c2w


def _w2c_from_habitat(pos_hab: np.ndarray, rot_hab: np.ndarray) -> np.ndarray:
    """Convert Habitat pose to the world-to-camera matrix used by trajectory generation."""
    c2w = _c2w_from_habitat_pose(pos_hab, rot_hab)
    rotation = c2w[:3, :3]
    translation = c2w[:3, 3]

    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = rotation.T
    w2c[:3, 3] = -rotation.T @ translation
    return w2c


def _remap_local_labels_to_global(
    semantic_gs: np.ndarray,
    labels: np.ndarray,
    local_class_to_id: dict | None,
    global_class_to_id: dict,
) -> tuple[np.ndarray, np.ndarray]:
    if not local_class_to_id:
        return semantic_gs, labels

    local_labels = labels.copy()
    for cls_name, local_id in local_class_to_id.items():
        global_id = global_class_to_id.setdefault(cls_name, len(global_class_to_id))
        mask = local_labels == local_id
        if not np.any(mask):
            continue
        semantic_gs[mask, -1] = float(global_id)
        labels[mask] = global_id
    return semantic_gs, labels


def _merge_metric_flashworld_outputs(position, rotation, trajectory_outputs, percevior,
                                    generation_id, geometry_metadata, request_identities=None,
                                    *, risk_trajectories=None, risk_config=None, observed_depth=None):
    # All three views validate before semantic work; each RGB is segmented once.
    if len(trajectory_outputs) != 3:
        raise ValueError("metric geometry requires the ordered L/R/U outputs")
    views = []
    for i, output in enumerate(trajectory_outputs):
        source = flashworld_source(output, generation_id=generation_id, trajectory_id=i,
                               pose_source=POSE_SOURCE,
                               request_id=None if request_identities is None else request_identities[i].request_id)
        views.append(metric_sensor_view(output, position, rotation, source=source))
    merged_gs = merged_semantic_gs = None
    global_class_to_id = {}
    for output, view in zip(trajectory_outputs, views):
        gs_local = view.simplified_gs.astype(np.float32)
        semantic, labels, local_classes = semantic_gs_from_arrays(
            output.rgbs, view.cams, gs_local, percevior, depths=view.depths)
        semantic, labels = _remap_local_labels_to_global(
            semantic, labels.astype(np.int32), local_classes, global_class_to_id)
        mapped_gs = view.to_map(gs_local)
        if risk_trajectories is not None:
            from mapping_utils.favm_risk import trajectory_from_metric_view
            risk_trajectories.append(trajectory_from_metric_view(view, mapped_gs, observed_depth, risk_config))
        merged_gs = gs_merge(merged_gs, mapped_gs)
        merged_semantic_gs = gs_merge(merged_semantic_gs, view.to_map(semantic))
    labels = merged_semantic_gs[:, -1].astype(np.int32)
    if geometry_metadata is not None:
        geometry_metadata.update(frame=MAP_FRAME, units="m",
                                 generation_id=generation_id,
                                 trajectories=[v.metadata for v in views])
    return merged_gs, merged_semantic_gs, labels, global_class_to_id


def _generate_trajectory_outputs(
    camera_trajs_gl,
    flashworld,
    rgb,
    depth,
    flashworld_video_dir: str | Path | None = None,
    flashworld_video_prefix: str = "flashworld",
    request_identities=None,
):
    outputs = []
    video_dir = None
    if flashworld_video_dir is not None:
        video_dir = Path(flashworld_video_dir)
        video_dir.mkdir(parents=True, exist_ok=True)

    requests = []
    if request_identities is not None and (len(camera_trajs_gl) != 3 or len(request_identities) != 3):
        raise ValueError("Request-local imagination requires exactly three trajectories")
    for traj_idx, trajectory in enumerate(camera_trajs_gl):
        video_path = None
        if video_dir is not None:
            video_path = video_dir / f"{flashworld_video_prefix}_traj-{traj_idx:02d}.mp4"
        arguments = dict(
                cameras=trajectory,
                image=rgb,
                depth_real=depth,
                resolution=DEFAULT_FLASHWORLD_RESOLUTION,
                video_path=video_path,
            )
        if request_identities is not None:
            requests.append(dict(**arguments, identity=request_identities[traj_idx]))
        else:
            outputs.append(flashworld.generate_trajectory(**arguments))
    if request_identities is not None:
        return flashworld.generate_trajectories(requests)
    return outputs


def dreamer(
    position,
    rotation,
    intrinsic,
    percevior,
    flashworld,
    rgb=None,
    depth=None,
    flashworld_video_dir: str | Path | None = None,
    flashworld_video_prefix: str = "flashworld",
    request_identities=None,
    geometry_metadata=None,
    risk_trajectories=None,
    risk_config=None,
):
    position, rotation = sensor_pose(position, rotation)
    w2c = _w2c_from_habitat(pos_hab=position, rot_hab=rotation)

    camera_trajs = build_trajectory_list(
        num_frames=DEFAULT_TRAJECTORY_FRAMES,
        center_depth=1.0,
        camera_rotation="center_facing",
        total_movement_distance_factor=DEFAULT_MOVEMENT_DISTANCE_FACTOR,
        initial_intrinsics=intrinsic,
        seed=DEFAULT_RANDOM_SEED,
        initial_w2c=w2c,
    )
    from dream_utils.occluder_trajectory_sampler import sample_trajectories
    camera_trajs = sample_trajectories(camera_trajs,
        depth=depth, intrinsic=intrinsic, position=position, rotation=rotation, rgb=rgb)
    camera_trajs_gl = convert_camera_trajs_to_opengl(camera_trajs)
    trajectory_outputs = _generate_trajectory_outputs(
        camera_trajs_gl,
        flashworld,
        rgb,
        depth,
        flashworld_video_dir=flashworld_video_dir,
        flashworld_video_prefix=flashworld_video_prefix,
        request_identities=request_identities,
    )

    from uuid import uuid4
    generation_id = uuid4().hex
    return _merge_metric_flashworld_outputs(
        position, rotation, trajectory_outputs, percevior, generation_id,
        geometry_metadata, request_identities=request_identities,
        **({} if risk_trajectories is None else dict(risk_trajectories=risk_trajectories,
            risk_config=risk_config, observed_depth=depth)))


__all__ = [
    "DreamPipeline",
    "DreamResult",
    "dreamer",
]
