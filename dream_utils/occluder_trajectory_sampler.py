"""Bounded, deterministic RGB-D sampler. No model, map mutation, RNG or GT queries.

Public poses use the metric mapper frame (x, Habitat z, Habitat y). R_M is
an axis conversion, not SO(3): the physical sensor rotation is P.T @ R_M.
Camera dictionaries retain the existing camera_utils -> OpenGL wire contract.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import numpy as np
from scipy.ndimage import label
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation, Slerp

from dream_utils.metric_geometry import P, sensor_pose, GeometryContractError
from dream_utils.camera_utils import export_trajectories_to_list, quaternion_to_matrix_np

CALIBRATED = "start_anchored_gaze_calibrated_v1"
EDGE_GAZE = 0.35


@dataclass(frozen=True)
class TrajectorySamplerConfig:
    n_control: int = 16
    n_model: int = 24
    sensor_height_m: float = .88
    angular_expansion_deg: float = 20.
    arc_min_m: float = 1.
    arc_max_m: float = 3.
    forward_half_angle_deg: float = 60.
    depth_min_m: float = .10
    depth_max_m: float = 6.
    ground_band_m: float = .12
    min_height_m: float = .20
    voxel_m: float = .10
    max_depth_points: int = 12000
    max_depth_pixels: int = 2000000
    min_cluster_points: int = 24
    min_cluster_voxels: int = 4
    min_boundary_area_m2: float = .015
    max_occluder_radius_m: float = 1.4
    max_occluder_width_m: float = 2.5
    max_occluder_height_m: float = 2.2
    max_path_m: float = 3.75
    max_displacement_m: float = 3.
    max_step_m: float = .35
    max_rotation_step_deg: float = 30.
    max_vertical_lift_m: float = 1.5
    # Observation target offset, independent of legacy robot safety settings.
    virtual_vertical_margin_m: float = .20


def sampler_settings():
    return dict(mode=CALIBRATED, config=asdict(TrajectorySamplerConfig()),
                refinement=dict(direction="EDGE_GAZE", visible_edge_target_weight=EDGE_GAZE))


class Fallback(ValueError):
    pass


def need(condition, reason):
    if not condition:
        raise Fallback(reason)


def backproject(depth, intrinsic, position, rotation, cfg):
    """Exactly the existing mapper pixel/vertical convention, in meters."""
    depth = np.asarray(depth)
    if depth.ndim == 3 and depth.shape[2] == 1:
        depth = depth[..., 0]
    need(depth.ndim == 2 and depth.size > 0, "DEPTH_SHAPE_INVALID")
    need(depth.size <= cfg.max_depth_pixels, "DEPTH_PIXEL_BOUND_EXCEEDED")
    h, w = depth.shape
    k = np.asarray(intrinsic, dtype=float)
    need(k.shape == (3, 3) and np.isfinite(k).all() and k[0, 0] > 0 and k[1, 1] > 0,
         "INTRINSICS_INVALID")
    # This project's centered sensor K has cx=W/2, cy=H/2. Reject stale K.
    need(np.allclose(k[2], [0, 0, 1]) and abs(k[0, 1])+abs(k[1, 0]) < 1e-8
         and abs(2*k[0, 2]-w) <= 1 and abs(2*k[1, 2]-h) <= 1,
         "INTRINSICS_DEPTH_RESOLUTION_MISMATCH")
    stride = max(1, int(math.ceil(math.sqrt(depth.size/cfg.max_depth_points))))
    vv, uu = np.mgrid[0:h:stride, 0:w:stride]
    need(vv.size <= cfg.max_depth_points, "DEPTH_ASPECT_SAMPLE_BOUND_EXCEEDED")
    d = depth[vv, uu].astype(float)
    valid = np.isfinite(d) & (d >= cfg.depth_min_m) & (d <= cfg.depth_max_m)
    need(int(valid.sum()) >= cfg.min_cluster_points, "INSUFFICIENT_VALID_DEPTH")
    d, u, v = d[valid], uu[valid], vv[valid]
    local = np.column_stack(((u-k[0, 2])*d/k[0, 0],
                            (h-1-v-k[1, 2])*d/k[1, 1], -d))
    world = local @ rotation.T + position
    return world, np.column_stack((u, v))


def boundary_span(boundary, center, theta0):
    angle = np.arctan2(boundary[:, 1]-center[1], boundary[:, 0]-center[0])
    # Center the branch opposite the current camera; stable through +/-pi.
    opposite = theta0 + np.pi
    unwrapped = opposite + np.arctan2(np.sin(angle-opposite), np.cos(angle-opposite))
    return float(unwrapped.min()), float(unwrapped.max())


def select_occluder(points, pixels, position, forward, ground, cfg):
    right = np.array([-forward[1], forward[0]])
    relative = points[:, :2]-position[:2]
    coords = np.column_stack((relative @ right, relative @ forward))
    height = points[:, 2]-ground
    keep = (height > cfg.min_height_m) & (height <= cfg.max_occluder_height_m)
    xy, xyz, px = coords[keep], points[keep], pixels[keep]
    need(len(xy) >= cfg.min_cluster_points, "NO_NON_GROUND_SUPPORT")
    cell = np.floor(xy/cfg.voxel_m).astype(int)
    low, high = cell.min(0), cell.max(0)
    size = high-low+1
    need(int(np.prod(size)) <= 200000, "VOXEL_GRID_BOUND_EXCEEDED")
    grid = np.zeros(tuple(size), dtype=bool)
    index = cell-low
    grid[index[:, 0], index[:, 1]] = True
    labels, count = label(grid, structure=np.ones((3, 3), dtype=int))
    point_labels = labels[index[:, 0], index[:, 1]]
    candidates = []
    for cluster in range(1, count+1):
        mask = point_labels == cluster
        if mask.sum() < cfg.min_cluster_points:
            continue
        footprint = np.unique(cell[mask], axis=0)
        if len(footprint) < cfg.min_cluster_voxels:
            continue
        cloud, image = xyz[mask], px[mask]
        center = cloud[:, :2].mean(0)
        delta = center-position[:2]
        distance = np.linalg.norm(delta)
        bearing = math.atan2(float(delta @ right), float(delta @ forward))
        if abs(bearing) > math.radians(cfg.forward_half_angle_deg):
            continue
        # Full-width planes/walls and vertical sparsity are not compact occluders.
        extent = np.ptp(cloud[:, :2], axis=0)
        if np.linalg.norm(extent) > cfg.max_occluder_width_m:
            continue
        if np.ptp(cloud[:, 2]) < cfg.ground_band_m:
            continue
        try:
            # Use actual metric points, never voxel corners as the paper boundary.
            unique = np.unique(cloud[:, :2], axis=0)
            hull = ConvexHull(unique)
        except QhullError:
            continue
        if hull.volume < cfg.min_boundary_area_m2:
            continue
        b = unique[hull.vertices]
        c = b.mean(0)
        radius = np.linalg.norm(b-c, axis=1).max()
        if radius > cfg.max_occluder_radius_m:
            continue
        # Observed pixel occupancy, rather than bbox area including holes.
        area = len(np.unique(image, axis=0))
        candidates.append(dict(projected_area_pixels=area, distance_m=float(distance),
            heading_alignment=max(0., math.cos(bearing)), boundary=b, center=c,
            top_m=float(cloud[:, 2].max())))
    need(candidates, "NO_TRUSTED_FORWARD_OCCLUDER")
    values = np.array([[c['projected_area_pixels'], c['distance_m'], c['heading_alignment']] for c in candidates], float)
    normalized = (values-values.min(0))/np.maximum(np.ptp(values, axis=0), 1e-12)
    # A tied feature contributes the same zero to every cluster; tie by index.
    scores = normalized[:, 0]+1-normalized[:, 1]+normalized[:, 2]
    selected = candidates[int(np.argmax(scores))]
    return selected, right


def validate_virtual_path(path, position, cfg, index):
    path = np.asarray(path)
    need(path.shape == (cfg.n_control, 3) and path.dtype.kind in 'fi'
         and np.isfinite(path).all(), 'INVALID_VIRTUAL_POSE')
    need(np.array_equal(path[0], position), 'VIRTUAL_FIRST_POSE_MISMATCH')
    distances = np.linalg.norm(np.diff(path, axis=0), axis=1)
    need(distances.sum() > 1e-6, 'DEGENERATE_VIEW')
    need(distances.max() <= cfg.max_step_m, 'TRAJECTORY_STEP_EXCEEDED')
    need(distances.sum() <= (cfg.arc_max_m if index < 2 else cfg.max_path_m)+1e-9
         and np.linalg.norm(path-position, axis=1).max() <= cfg.max_displacement_m,
         'TRAJECTORY_LENGTH_EXCEEDED')
    if index == 2:
        need(np.max(path[:, 2]-position[2]) > 1e-6, 'DEGENERATE_UP_VIEW')


def validate_camera_frames(frames, position, rotation, cfg):
    """Check the actual serialized model input, not only construction math."""
    need(len(frames) == cfg.n_control, 'VIRTUAL_FRAME_COUNT_INVALID')
    try:
        xyz = np.asarray([f['position'] for f in frames], float)
        qs = np.asarray([f['quaternion'] for f in frames], float)
        ks = np.asarray([[f[k] for k in ('fx','fy','cx','cy')] for f in frames], float)
    except (ValueError, TypeError, KeyError) as exc:
        raise Fallback('INVALID_VIRTUAL_POSE') from exc
    need(xyz.shape == (cfg.n_control,3) and qs.shape == (cfg.n_control,4)
         and np.isfinite(xyz).all() and np.isfinite(qs).all() and np.isfinite(ks).all(),
         'INVALID_VIRTUAL_POSE')
    need(np.allclose(np.linalg.norm(qs,axis=1), 1., atol=2e-5, rtol=0), 'QUATERNION_INVALID')
    need(np.all(np.sum(qs[1:]*qs[:-1],axis=1) >= 0), 'QUATERNION_SIGN_DISCONTINUITY')
    need(np.all(ks[:,:2] > 0) and np.array_equal(ks, np.tile(ks[0],(cfg.n_control,1))),
         'VIRTUAL_INTRINSICS_INVALID')
    anchor_error, rotation_error, path_length, max_step, max_turn = camera_validation_values(
        frames, position, rotation)
    need(anchor_error <= 5e-6 and rotation_error <= 1e-3, 'VIRTUAL_FIRST_POSE_MISMATCH')
    need(path_length > 1e-6, 'DEGENERATE_VIEW')
    need(max_step <= cfg.max_step_m+2e-6, 'TRAJECTORY_STEP_EXCEEDED')
    need(max_turn <= cfg.max_rotation_step_deg+1e-3, 'ROTATION_STEP_EXCEEDED')


def camera_frames(path_m, target_m, position, rotation, intrinsic, first, cfg):
    p_h = path_m @ P
    target_h = P.T @ target_m
    sensor_h = P.T @ rotation
    matrices = []
    for i, p in enumerate(p_h):
        z = p-target_h
        need(np.linalg.norm(z) > .1, "CAMERA_LOOK_DIRECTION_INVALID")
        z /= np.linalg.norm(z)
        x = np.cross([0., 1., 0.], z)
        need(np.linalg.norm(x) > .05, "CAMERA_LOOK_VERTICAL_DEGENERATE")
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        desired = np.column_stack((x, y, z))
        # Smoothly preserve the input pitch/roll at frame0, then look at center.
        rotations = Rotation.from_matrix(np.stack((sensor_h, desired)))
        r = Slerp([0., 1.], rotations)(min(1., i/4.)).as_matrix()
        c2w = np.eye(4)
        c2w[:3, :3], c2w[:3, 3] = r, p
        matrices.append(c2w)
    matrices = np.asarray(matrices, np.float32)
    rotations = matrices[:, :3, :3]
    need(np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=2e-5)
         and np.allclose(np.linalg.det(rotations), 1, atol=2e-5), "ROTATION_INVALID")
    angle = Rotation.from_matrix(rotations[1:] @ rotations[:-1].transpose(0, 2, 1)).magnitude()
    need(angle.max() <= math.radians(cfg.max_rotation_step_deg), "ROTATION_STEP_EXCEEDED")
    frames = export_trajectories_to_list([matrices], intrinsic, assume_c2w=True)
    # Exact protocol anchor (including original float32 rounding).
    frames[0] = dict(first)
    # Match the wire anchor's hemisphere; Slerp and the producer see no sign jump.
    for i in range(1, len(frames)):
        if np.dot(frames[i-1]['quaternion'], frames[i]['quaternion']) < 0:
            frames[i]['quaternion'] = [-float(q) for q in frames[i]['quaternion']]
    return frames


def anchored_lateral(position, center, right, span, index, cfg):
    """Constant-radius arc, with no radial connector or remote orbit anchor.

    Boundary targets retain angle unwrapping and reflected physical L/R mapping.
    The 20 degree expansion is retained. Length is capped at the sealed maximum;
    a clipped target does not claim full occluder reveal. One metre is a soft
    shape target, never a minimum valid travel distance for a virtual camera.
    """
    radius = float(np.linalg.norm(position[:2]-center))
    theta0 = math.atan2(position[1]-center[1], position[0]-center[0])
    raw = span[1]+math.radians(cfg.angular_expansion_deg) if index == 0 else span[0]-math.radians(cfg.angular_expansion_deg)
    wrapped = math.atan2(math.sin(raw-theta0), math.cos(raw-theta0))
    tangent = np.array([-math.sin(theta0), math.cos(theta0)])
    sign = (-1 if index == 0 else 1)*np.sign(tangent @ right)
    need(sign != 0 and radius > 0, "LATERAL_DIRECTION_DEGENERATE")
    segments = cfg.n_control-1
    minimum_angle = (2*segments*math.asin(cfg.arc_min_m/(2*radius*segments))
                     if cfg.arc_min_m <= 2*radius*segments else 0.)
    requested = max(abs(wrapped), minimum_angle)
    angle = min(requested, cfg.arc_max_m/radius)
    eta = np.linspace(0, 1, cfg.n_control)
    theta = theta0+sign*angle*eta
    xy = center+radius*np.column_stack((np.cos(theta), np.sin(theta)))
    path = np.column_stack((xy, np.full(cfg.n_control, position[2])))
    path[0] = position
    return path


def camera_validation_values(frames, position, rotation):
    """Internal camera validity checks without recording output metadata."""
    xyz = np.asarray([f['position'] for f in frames], float)
    rotations = np.asarray([quaternion_to_matrix_np(np.asarray(f['quaternion'])) for f in frames])
    steps = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    turns = Rotation.from_matrix(rotations[1:] @ rotations[:-1].transpose(0, 2, 1)).magnitude()
    # Reject non-finite or non-serializable model inputs.
    json.dumps(frames, sort_keys=True, default=lambda x: float(x), allow_nan=False)
    anchor_error = float(np.linalg.norm(xyz[0] - P.T @ position))
    rotation_error = float(np.rad2deg(
        Rotation.from_matrix(rotations[0] @ (P.T @ rotation).T).magnitude()))
    return (anchor_error, rotation_error, float(steps.sum()),
            float(steps.max()), float(np.rad2deg(turns.max())))


def refined_gaze_target(boundary, position, rotation, index, center_target, weight):
    """Blend toward the current observed L/R silhouette; position math unchanged."""
    if index == 2:
        return center_target
    forward = -rotation[:2, 2]
    forward = forward / np.linalg.norm(forward)
    right = np.array([-forward[1], forward[0]])
    delta = np.asarray(boundary) - position[:2]
    bearing = np.arctan2(delta @ right, delta @ forward)
    edge = np.asarray(boundary)[int(np.argmin(bearing) if index == 0 else np.argmax(bearing))]
    target = np.asarray(center_target).copy()
    target[:2] = (1 - weight) * target[:2] + weight * edge
    return target


def sample_trajectories(fixed, *, depth, intrinsic, position, rotation,
                        robot_heading=None, ground_z=None, config=None, rgb=None):
    """Select calibrated L/R/U virtual views, reverting to fixed views if invalid."""
    cfg = config or TrajectorySamplerConfig()
    try:
        need(cfg.n_control == 16 and cfg.n_model == 24, 'MODEL_FRAME_PROTOCOL_INVALID')
        need(len(fixed) == 3 and all(len(t) == cfg.n_control for t in fixed),
             'FIXED_PROTOCOL_INVALID')
        if rgb is not None:
            image = np.asarray(rgb)
            need(image.ndim == 3 and image.shape[2] == 3
                 and image.shape[:2] == np.asarray(depth).shape[:2],
                 "RGB_DEPTH_RESOLUTION_MISMATCH")
        try:
            position, rotation = sensor_pose(position, rotation)
        except GeometryContractError as exc:
            raise Fallback("SENSOR_POSE_INVALID") from exc
        for frames in fixed:
            try:
                anchor_error, rotation_error, _, _, _ = camera_validation_values(
                    frames, position, rotation)
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                raise Fallback('FIXED_PROTOCOL_INVALID') from exc
            need(anchor_error <= 5e-6 and rotation_error <= 1e-3,
                 "FIXED_SENSOR_ANCHOR_MISMATCH")
        forward = -rotation[:2, 2]
        if robot_heading is not None:
            need(np.isfinite(robot_heading), "ROBOT_HEADING_INVALID")
            forward = np.array([math.cos(robot_heading), math.sin(robot_heading)])
        need(np.linalg.norm(forward) > .1, "HEADING_VERTICAL_DEGENERATE")
        forward /= np.linalg.norm(forward)
        ground = float(position[2] - cfg.sensor_height_m if ground_z is None else ground_z)
        need(np.isfinite(ground), "GROUND_INVALID")
        points, pixels = backproject(depth, intrinsic, position, rotation, cfg)
        main, right = select_occluder(points, pixels, position, forward, ground, cfg)
        center = main['center']
        theta0 = math.atan2(position[1] - center[1], position[0] - center[0])
        span = boundary_span(main['boundary'], center, theta0)
        t = np.linspace(0, 1, cfg.n_control)
        target = np.r_[center, (ground + main['top_m']) / 2]
        paths, camera_paths, failures = [], [], []
        for index in range(3):
            if index < 2:
                path = anchored_lateral(position, center, right, span, index, cfg)
                invalid = None
            else:
                lift = max(.20, main['top_m'] + cfg.virtual_vertical_margin_m - position[2])
                path = np.tile(position, (cfg.n_control, 1))
                path[:, 2] += lift * np.sin(np.pi * t)
                invalid = "U_TOP_EXCEEDS_LIFT_BOUND" if lift > cfg.max_vertical_lift_m else None
            try:
                validate_virtual_path(path, position, cfg, index)
                need(invalid is None, invalid)
                gaze_target = refined_gaze_target(
                    main['boundary'], position, rotation, index, target, EDGE_GAZE)
                frames = camera_frames(
                    path, gaze_target, position, rotation, intrinsic, fixed[index][0], cfg)
                validate_camera_frames(frames, position, rotation, cfg)
                paths.append(frames)
                camera_paths.append(path)
            except Fallback as exc:
                failures.append(str(exc))
        need(not failures, failures[0] if failures else None)
        left, right_path = camera_paths[:2]
        need((left[1, :2] - position[:2]) @ right < 0
             < (right_path[1, :2] - position[:2]) @ right, 'DEGENERATE_LR_VIEW')
        return paths
    except Fallback:
        return fixed
