"""Uncalibrated imagined occupancy proxy; never a physical constraint.

Units: metres, mapper world (x, y ground plane, z up). The production kernel
uses XY segments, deliberately NOT the paper's 3D path/confidence model.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import numpy as np
from scipy.spatial import cKDTree

POLICY = "geometry-xy-unit-voxel-v3-metric-sensor-body"
MAX_COORD = 1e6  # Reject unrepresentable/nonphysical inputs before arithmetic.
MAX_BLOCK_PAIRS = 128 * 2048


@dataclass(frozen=True)
class RiskConfig:
    alpha: float = 1.0
    r_path: float = 0.35
    floor_band: float = 0.2
    robot_height: float = 0.88
    sensor_height: float = 0.88
    max_range: float = 8.0
    voxel: float = 0.1
    support_radius: float = 0.25
    min_neighbors: int = 3
    observed_radius: float = 0.15
    min_overlap: float = 0.1
    min_pixels: int = 100
    max_median_relative_error: float = 0.2
    max_p90_relative_error: float = 0.5
    max_invalid_fraction: float = 0.05
    max_age_updates: int = 50
    candidate_chunk: int = 128
    hazard_chunk: int = 2048

    def __post_init__(self):
        for key, value in asdict(self).items():
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"Invalid risk parameter: {key}")
            if key not in ("alpha", "max_age_updates") and value == 0:
                raise ValueError(f"Risk parameter must be positive: {key}")
        for key in ("min_neighbors", "min_pixels", "max_age_updates", "candidate_chunk", "hazard_chunk"):
            if int(getattr(self, key)) != getattr(self, key):
                raise ValueError(f"Risk parameter must be integral: {key}")
        for key in ("min_overlap", "max_invalid_fraction"):
            if getattr(self, key) > 1:
                raise ValueError(f"Risk fraction outside [0,1]: {key}")
        if self.alpha > 1:
            raise ValueError("Risk alpha must be in [0,1]")
        if not 1e-6 <= self.voxel <= 1e3:
            raise ValueError("Risk voxel must be in [1e-6,1e3] metres")
        if self.candidate_chunk * self.hazard_chunk > MAX_BLOCK_PAIRS:
            raise ValueError("Risk chunk memory budget exceeded")

def _points(value, dims=None):
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or (dims is not None and array.shape[1] != dims):
        raise ValueError("Expected (N,D) coordinates")
    if array.shape[1] not in (2, 3):
        raise ValueError("Only 2D or 3D coordinates are supported")
    if not np.isfinite(array).all() or (array.size and np.max(np.abs(array)) > MAX_COORD):
        raise ValueError("Invalid/nonphysical coordinates")
    return array


def normalize_risk(raw):
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 1 or not np.isfinite(raw).all() or np.any(raw < 0):
        raise ValueError("Expected finite nonnegative risk vector")
    if not raw.size or raw.max() == raw.min():
        return np.zeros(raw.shape, dtype=np.float32)
    return ((raw - raw.min()) / (raw.max() - raw.min() + 1e-6)).astype(np.float32)


@dataclass
class RiskTrajectory:
    xyz: np.ndarray
    trajectory_id: int
    quality: dict
    source: str = "imagined"


@dataclass
class RiskEvidence:
    xyz: np.ndarray
    generation_update: int
    generation_version: int
    valid: bool
    reason: str
    diagnostics: dict = field(default_factory=dict)
    source: str = "imagined"
    policy: str = POLICY


def trajectory_from_metric_view(view, mapped_gs, observed_depth, config):
    """Consume converted map-frame GS and metric first-render depth.

    No scale recovery, reflection, axis swap or pose transform occurs here.
    mapped_gs is the exact array supplied to S/E by the metric merge boundary.
    """
    from dream_utils.metric_geometry import (MAP_FRAME, POSE_SOURCE, MetricSensorView,
                                             GeometryContractError, sensor_pose)
    from dream_utils.align_scale import resize_depth
    if not isinstance(view, MetricSensorView):
        raise GeometryContractError("R requires a converted MetricSensorView")
    meta = view.metadata
    if (meta.get("frame") != MAP_FRAME or meta.get("units") != "m"
            or meta.get("pose_source") != POSE_SOURCE or not meta.get("generation_id")
            or meta.get("trajectory_id") not in (0, 1, 2)):
        raise GeometryContractError("R requires meter-based L/R/U geometry")
    sensor_pose(view.position, view.rotation)
    gs = np.asarray(mapped_gs)
    if gs.shape != view.simplified_gs.shape:
        raise GeometryContractError("R metric map GS row mismatch")
    # Validate provenance by inverse pose only as a check, never rescale values.
    expected = view.simplified_gs[:, :3].astype(gs.dtype).astype(np.float64) @ view.rotation.T + view.position
    expected = expected.astype(gs.dtype)
    if not np.array_equal(gs[:, :3], expected):
        raise GeometryContractError("R map GS differs from metric view (double conversion or stale pose)")
    quality = dict(valid=False, reason="missing_depth",
        frame=MAP_FRAME, units="m",
        generation_id=meta["generation_id"], trajectory_id=meta["trajectory_id"],
        sensor_position=view.position.tolist(), sensor_rotation=view.rotation.tolist(),
        request_id=meta.get("request_id"))
    empty = np.empty((0, 3), dtype=np.float64)
    result = RiskTrajectory(empty, meta["trajectory_id"], quality)
    observed = np.asarray(observed_depth)
    if observed.ndim == 3 and observed.shape[-1] == 1:
        observed = observed[..., 0]
    if observed.ndim != 2 or not observed.size:
        return result
    aligned = view.depths[0].astype(np.float64)  # already metres; NO a/c
    real = resize_depth(observed, aligned).astype(np.float64)
    overlap = np.isfinite(real) & np.isfinite(aligned) & (real > .1) & (real < 5.) & (aligned > 1e-4)
    count = int(overlap.sum())
    quality.update(valid_pixels=count, overlap_fraction=count / real.size)
    if count < config.min_pixels or count / real.size < config.min_overlap:
        quality["reason"] = "insufficient_depth_overlap"
        return result
    errors = np.abs(aligned[overlap] - real[overlap]) / real[overlap]
    quality.update(median_relative_error=float(np.median(errors)), p90_relative_error=float(np.quantile(errors, .9)))
    if (quality["median_relative_error"] > config.max_median_relative_error
            or quality["p90_relative_error"] > config.max_p90_relative_error):
        quality["reason"] = "depth_alignment_residual"
        return result
    if not len(gs):
        quality["reason"] = "empty_or_invalid_gs"
        return result
    quality.update(valid=True, reason="depth_checked_not_calibrated", input_points=len(gs))
    xyz = gs[:, :3].astype(np.float64)
    xyz.setflags(write=False)
    return RiskTrajectory(xyz, meta["trajectory_id"], quality)


def build_metric_risk_evidence(result, mapper):
    from dream_utils.metric_geometry import MAP_FRAME, GeometryContractError
    meta = result.geometry_metadata
    if (not isinstance(meta, dict) or meta.get("frame") != MAP_FRAME
            or meta.get("units") != "m" or not meta.get("generation_id")):
        raise GeometryContractError("R requires meter-based geometry from this generation")
    trajectories = result.risk_trajectories
    if trajectories is None or len(trajectories) != 3:
        raise GeometryContractError("R requires ordered metric L/R/U evidence")
    for i, t in enumerate(trajectories):
        q = t.quality
        if (t.trajectory_id != i or q.get("generation_id") != meta["generation_id"]
                or q.get("frame") != MAP_FRAME or q.get("units") != "m"
                or not np.array_equal(q.get("sensor_position"), mapper.current_position)
                or not np.array_equal(q.get("sensor_rotation"), mapper.current_rotation)):
            raise GeometryContractError("R mixed generation/unit/frame/sensor pose")
    evidence = build_risk_evidence(trajectories, origin=mapper.current_position,
        floor_height=mapper.floor_height, ceiling_height=mapper.ceiling_height,
        observed_obstacles=mapper.obstacle_gs, observed_free=mapper.navigable_gs,
        generation_update=mapper.update_iterations, generation_version=mapper._risk_generation_version,
        config=mapper._risk_config)
    evidence.diagnostics.update(generation_id=meta["generation_id"], frame=MAP_FRAME, units="m",
                                lifespan_updates=mapper._risk_config.max_age_updates)
    return evidence


def validated_risk_config():
    return RiskConfig()


def build_risk_evidence(trajectories, *, origin, floor_height, ceiling_height,
                        observed_obstacles, observed_free, generation_update,
                        generation_version, config):
    """Construct imagined-only, supported, non-ground occupancy in XY cells.

    Deduplicate across heights and trajectories with unit weight per XY voxel:
    a geometry proxy, NOT confidence-weighted Gaussians from the paper.
    """
    diag = {"policy": POLICY, "trajectories": [], "input_points": 0}
    def finish(points, valid, reason):
        return RiskEvidence(points, int(generation_update), int(generation_version), valid, reason, diag)
    empty = np.empty((0, 3), dtype=np.float64)
    try:
        origin = _points(np.asarray(origin)[None], 3)[0]
    except ValueError:
        return finish(empty, False, "invalid_origin")
    if not np.isfinite([floor_height, ceiling_height]).all() or floor_height + config.floor_band >= ceiling_height:
        return finish(empty, False, "invalid_height_contract")
    bottom = max(floor_height + config.floor_band,
                 origin[2] - config.sensor_height + config.floor_band)
    top = min(ceiling_height, origin[2] - config.sensor_height + config.robot_height)
    diag.update(collision_bottom_z=float(bottom), collision_top_z=float(top))
    if bottom >= top:
        return finish(empty, False, "invalid_body_height_band")
    kept = []
    for trajectory in trajectories or ():
        q = dict(trajectory.quality, trajectory_id=trajectory.trajectory_id)
        diag["trajectories"].append(q)
        if trajectory.source != "imagined" or not q.get("valid", False):
            q["accepted"] = False
            continue
        xyz = np.asarray(trajectory.xyz, dtype=np.float64)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz):
            q.update(accepted=False, reason="invalid_shape")
            continue
        diag["input_points"] += len(xyz)
        finite = np.isfinite(xyz).all(axis=1) & (np.abs(xyz) <= MAX_COORD).all(axis=1)
        if 1 - finite.mean() > config.max_invalid_fraction:
            q.update(accepted=False, reason="invalid_point_fraction")
            continue
        xyz = xyz[finite]
        mask = ((xyz[:, 2] > bottom) & (xyz[:, 2] <= top)
                & (np.linalg.norm(xyz[:, :2] - origin[:2], axis=1) <= config.max_range))
        xyz = xyz[mask]
        q.update(height_range_points=len(xyz), accepted=True)
        if len(xyz):
            # k-neighbor query has O(N*k) output, unlike ragged radius-neighbor lists.
            xyz = np.unique(xyz, axis=0)
            distances, _ = cKDTree(xyz).query(xyz, k=[config.min_neighbors],
                                            distance_upper_bound=config.support_radius, workers=1)
            xyz = xyz[np.isfinite(distances[:, 0])]
            q["supported_points"] = len(xyz)
            kept.append(xyz)
    if not any(q.get("accepted") for q in diag["trajectories"]):
        return finish(empty, False, "no_valid_trajectory")
    xyz = np.concatenate(kept) if kept else empty
    diag["supported_points"] = len(xyz)
    # Fixed cells, one unit weight, independent of duplicates and vertical density.
    cells = np.unique(np.floor(xyz[:, :2] / config.voxel).astype(np.int64), axis=0)
    xy = (cells + .5) * config.voxel
    diag["occupied_cells"] = len(xy)
    for name, observed in (("observed_duplicate", observed_obstacles), ("observed_free_conflict", observed_free)):
        observed = np.asarray(observed)
        if observed.ndim != 2 or observed.shape[1] < 3:
            return finish(empty, False, "invalid_observed_geometry")
        observed = observed[np.isfinite(observed[:, :3]).all(axis=1)]
        if len(observed) and len(xy):
            distances, _ = cKDTree(observed[:, :2]).query(xy, k=1, workers=1)
            keep = distances > config.observed_radius
            diag[name] = int((~keep).sum())
            xy = xy[keep]
        else:
            diag[name] = 0
    xyz = np.column_stack((xy, np.full(len(xy), floor_height)))
    xyz.setflags(write=False)
    diag["hazard_cells"] = len(xyz)
    return finish(xyz, True, "available" if len(xyz) else "no_hazards")


def compute_risk_scores(candidates, start, evidence, config, *, current_update):
    """Exact Gaussian kernel over all accepted cells, bounded two-axis blocks.

    No kernel cutoff or candidate subsampling; pair workspace <= 10*8*C*H
    bytes (20 MiB by default), plus O(N+H) inputs/output. Floating reduction
    differs from dense only by summation rounding; epsilon is exactly 1e-6.
    """
    candidates = np.asarray(candidates)
    n = len(candidates)
    zeros = np.zeros(n, dtype=np.float32)
    diag = {"policy": POLICY, "candidate_count": n, "active": False}
    def done(value, reason):
        diag.update(reason=reason)
        return value, diag
    if config.alpha == 0:
        return done(zeros, "alpha_zero")
    if evidence is None:
        return done(zeros, "no_generation")
    diag.update(generation_update=evidence.generation_update, generation_version=evidence.generation_version,
                evidence=evidence.diagnostics)
    if evidence.source != "imagined" or evidence.policy != POLICY or not evidence.valid:
        return done(zeros, "invalid_evidence:" + evidence.reason)
    age = current_update - evidence.generation_update
    if age < 0 or age > config.max_age_updates:
        return done(zeros, "stale_evidence")
    try:
        candidate_xyz = _points(candidates, 3)
        origin = _points(np.asarray(start)[None], 3)[0, :2]
        hazard_xyz = _points(evidence.xyz, 3)
    except ValueError:
        return done(zeros, "invalid_coordinates")
    if not n or not len(hazard_xyz):
        return done(zeros, "empty_candidates" if not n else "no_hazards")
    raw = np.zeros(n, dtype=np.float64)
    hazards = hazard_xyz[:, :2] - origin
    ends = candidate_xyz[:, :2] - origin
    max_pairs = 0
    for i in range(0, n, config.candidate_chunk):
        delta = ends[i:i + config.candidate_chunk]
        length = np.max(np.abs(delta), axis=1)
        direction = np.divide(delta, length[:, None], out=np.zeros_like(delta), where=length[:, None] > 0)
        denominator = np.sum(direction * direction, axis=1) * length
        for j in range(0, len(hazards), config.hazard_chunk):
            h = hazards[j:j + config.hazard_chunk]
            numerator = direction[:, 0, None] * h[None, :, 0] + direction[:, 1, None] * h[None, :, 1]
            t = np.divide(np.clip(numerator, 0, denominator[:, None]), denominator[:, None],
                          out=np.zeros_like(numerator), where=denominator[:, None] > 0)
            dx = h[None, :, 0] - t * delta[:, 0, None]
            dy = h[None, :, 1] - t * delta[:, 1, None]
            distance = np.hypot(dx, dy)
            # Floating overflow of distance/r means zero kernel, not invalid data.
            with np.errstate(over="ignore", under="ignore"):
                scaled = distance / config.r_path
                kernel = np.exp(-.5 * scaled * scaled)
            raw[i:i + len(delta)] += kernel.sum(axis=1)
            max_pairs = max(max_pairs, len(delta) * len(h))
    value = normalize_risk(raw)
    diag.update(raw_min=float(raw.min()), raw_max=float(raw.max()), hazard_count=len(hazards),
                risk_nonzero=int(np.count_nonzero(value)), risk_max=float(value.max()),
                max_block_pairs=max_pairs, pair_workspace_bound_bytes=10 * 8 * max_pairs,
                active=bool(np.any(value)))
    return done(value, "available" if np.any(value) else "constant_or_zero")


def apply_mapper_risk(mapper, unnormalized_favm):
    config = mapper._risk_config
    risk, mapper.risk_diagnostics = compute_risk_scores(
        mapper.navigable_gs[:, :3], mapper.current_position,
        getattr(mapper, "_risk_evidence", None), config, current_update=mapper.update_iterations)
    if not np.any(risk):
        return unnormalized_favm
    return unnormalized_favm - config.alpha * risk


def risk_run_settings(config, root=None):
    """Readable algorithm parameters; no source or resource byte fingerprints."""
    return {"risk_mode": "geometry", "parameters": asdict(config), "evidence_policy": POLICY,
            "path_dimension": "XY_ground_projection", "weight": "unit_occupied_cell_not_confidence"}


def validate_sensor_geometry(habitat_config, config=None):
    """Require declared body/sensor geometry to match the actual robot config.

    Robot dimensions and sensor extrinsics are configuration, not Habitat GT
    goals/occupancy. XY projection requires no horizontal sensor displacement.
    """
    config = validated_risk_config() if config is None else config
    agent = habitat_config.habitat.simulator.agents.main_agent
    rgb = np.asarray(agent.sim_sensors.rgb_sensor.position, dtype=float)
    depth = np.asarray(agent.sim_sensors.depth_sensor.position, dtype=float)
    expected = np.array([0., config.sensor_height, 0.])
    if not np.isfinite(float(agent.radius)) or float(agent.radius) <= 0:
        raise ValueError("Invalid robot radius")
    if (not np.isclose(float(agent.height), config.robot_height, rtol=0, atol=1e-6)
            or rgb.shape != (3,) or depth.shape != (3,)
            or not np.allclose(rgb, expected, rtol=0, atol=1e-6)
            or not np.allclose(depth, expected, rtol=0, atol=1e-6)):
        raise ValueError("Risk robot/sensor height or XY offset does not match Habitat config")
