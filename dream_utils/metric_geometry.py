"""Metric conversion of raw FlashWorld output for navigation.

No model loading, inference, interpolation, or changes to the producer. The raw
output type is imported only when converting a generated trajectory. The caller
binds each raw output to its generation and L/R/U identity before use.
Only the audited canonical first render camera is supported in production.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

POSE_SOURCE = "rgb_sensor_mapper_relative_initial_translation"
MAP_FRAME = "mapper_xzy_relative_initial_sensor"
P = np.array([[1., 0., 0.], [0., 0., 1.], [0., 1., 0.]])



class GeometryContractError(ValueError):
    """Units, frame, pose or provenance cannot support this consumption contract."""


def geometry_settings():
    """Fixed meter-based geometry settings for run identity."""
    return dict(frame=MAP_FRAME, units="m", pose_source=POSE_SOURCE,
                first_camera="canonical_opengl_c2w", radius="fixed_metric_0.03m")


def _positive(value, name):
    try:
        scalar = np.asarray(value)
        if scalar.ndim != 0:
            raise ValueError("not a scalar")
        result = float(scalar)
    except (ValueError, TypeError) as exc:
        raise GeometryContractError(f"{name} must be a positive finite scalar") from exc
    if not np.isfinite(result) or result <= 0:
        raise GeometryContractError(f"{name} must be a positive finite scalar")
    return result


def sensor_pose(position, rotation):
    """T_M<-C: R_M=P R_H, p_M=P(t_H-t_H0); physical R_H must be SO(3)."""
    p = np.asarray(position, dtype=np.float64)
    r = np.asarray(rotation, dtype=np.float64)
    if p.shape != (3,) or r.shape != (3, 3) or not (np.isfinite(p).all() and np.isfinite(r).all()):
        raise GeometryContractError("sensor mapper pose must be finite (3,), (3,3)")
    physical = P.T @ r
    if not (np.allclose(physical.T @ physical, np.eye(3), rtol=0, atol=2e-5)
            and np.isclose(np.linalg.det(physical), 1, rtol=0, atol=2e-5)):
        raise GeometryContractError("P.T @ mapper rotation must be a physical SO(3) sensor rotation")
    return p.copy(), r.copy()


def flashworld_source(output, *, generation_id, trajectory_id, pose_source, request_id=None):
    """Consumer attestation: fields belong to this immediate local/RPC result.

    Bind one raw producer output to its generation and L/R/U trajectory.
    Do not infer identity or physical units from coordinate magnitudes.
    """
    from dream_utils.flashworld import FlashworldTrajectoryOutput
    if not isinstance(output, FlashworldTrajectoryOutput):
        raise GeometryContractError("Expected an unconverted FlashworldTrajectoryOutput")
    if not isinstance(generation_id, str) or not generation_id or trajectory_id not in (0, 1, 2):
        raise GeometryContractError("explicit generation_id and L/R/U trajectory_id (0/1/2) required")
    if pose_source != POSE_SOURCE:
        raise GeometryContractError(f"pose_source must be {POSE_SOURCE}")
    a = _positive(getattr(output, "alignment_scale", None), "alignment_scale")
    c = _positive(getattr(output, "coordinate_scale", None), "coordinate_scale")
    service = getattr(output, "service_metadata", None)
    if service and request_id is not None and service.get("request_id") != request_id:
        raise GeometryContractError("RPC request identity differs from trajectory binding")
    return dict(generation_id=generation_id, trajectory_id=int(trajectory_id),
                pose_source=pose_source, alignment_scale=a, coordinate_scale=c,
                request_id=request_id)


@dataclass(frozen=True)
class MetricSensorView:
    simplified_gs: np.ndarray
    cams: np.ndarray
    depths: np.ndarray
    position: np.ndarray
    rotation: np.ndarray
    metadata: dict

    def to_map(self, gs=None):
        values = self.simplified_gs if gs is None else np.asarray(gs)
        if values.shape != self.simplified_gs.shape or not np.isfinite(values).all():
            raise GeometryContractError("semantic GS must preserve finite geometry and row count")
        if not np.array_equal(values[:, :3], self.simplified_gs[:, :3].astype(values.dtype)):
            raise GeometryContractError("semantic GS centers/row order differ from the metric view")
        result = values.copy()
        result[:, :3] = values[:, :3].astype(np.float64) @ self.rotation.T + self.position
        if not np.isfinite(result).all():
            raise GeometryContractError("metric map coordinates overflowed")
        return result


def metric_sensor_view(output, position, rotation, *, source):
    """Recover GS, camera translations and depth locally by a/c, then anchor.

    The fixed simplified radius is a metric planning/projection tolerance,
    not the lost Gaussian covariance. Intrinsics, labels, RGB and radii retain
    their values. Original arrays are never modified.
    """
    if not isinstance(source, dict):
        raise GeometryContractError("Missing raw FlashWorld source identity")
    expected = flashworld_source(output, generation_id=source.get("generation_id"),
                                trajectory_id=source.get("trajectory_id"),
                                pose_source=source.get("pose_source"), request_id=source.get("request_id"))
    if source != expected:
        raise GeometryContractError("source scales/identity do not match this output")
    tagged = getattr(output, "geometry_metadata", None)
    if tagged is not None and tagged != source:
        raise GeometryContractError("output metadata differs from consumer binding")
    p, r = sensor_pose(position, rotation)
    gs, cams, depths = (np.asarray(getattr(output, name, None)) for name in ("simplified_gs", "cams", "depths"))
    for name, values in (("GS", gs), ("cameras", cams), ("depths", depths)):
        if values.dtype not in (np.dtype("float32"), np.dtype("float64")) or not np.isfinite(values).all():
            raise GeometryContractError(f"{name} must be finite float32/float64 arrays")
    if gs.ndim != 2 or gs.shape[1] != 9:
        raise GeometryContractError("GS must have shape (N,9), including an explicit empty array")
    if cams.ndim != 2 or cams.shape[1] != 11 or len(cams) == 0:
        raise GeometryContractError("render cameras must have shape (V,11), V>0")
    if depths.ndim != 3 or depths.shape[0] != len(cams) or min(depths.shape[1:]) <= 0 or np.any(depths < 0):
        raise GeometryContractError("same-view nonnegative rendered depths (V,H,W) required")
    rgbs = np.asarray(getattr(output, "rgbs", None))
    if rgbs.shape != (*depths.shape, 3):
        raise GeometryContractError("RGB, camera and depth view counts/resolutions differ")
    if np.any(cams[:, 7:9] <= 0) or not np.allclose(np.linalg.norm(cams[:, :4], axis=1), 1, rtol=0, atol=2e-5):
        raise GeometryContractError("positive normalized focal lengths and unit camera quaternions required")
    a, c = source["alignment_scale"], source["coordinate_scale"]
    factor = _positive(a / c, "metric factor a/c")
    _positive(c / a, "normalization n=c/a")
    # Quaternion sign is immaterial; tolerate only producer float rounding.
    if not (abs(abs(float(cams[0, 0])) - 1) <= 1e-5 and np.max(np.abs(cams[0, 1:4])) <= 1e-5
            and np.max(np.abs(cams[0, 4:7].astype(float) / c)) <= 1e-5):
        raise GeometryContractError("noncanonical first render camera is unsupported by this producer contract")
    if len(gs) and not np.allclose(gs[:, 6], .03, rtol=0, atol=1e-7):
        raise GeometryContractError("expected fixed simplified radius .03 m, not generator covariance")
    corrected_gs, corrected_cams = gs.copy(), cams.copy()
    corrected_gs[:, :3] = gs[:, :3].astype(np.float64) * factor
    corrected_cams[:, 4:7] = cams[:, 4:7].astype(np.float64) * factor
    corrected_depths = (depths.astype(np.float64) * factor).astype(depths.dtype)
    if not all(np.isfinite(x).all() for x in (corrected_gs, corrected_cams, corrected_depths)):
        raise GeometryContractError("metric local coordinates overflowed")
    metadata = {**source, "frame": MAP_FRAME, "units": "m",
                "local_frame": "canonical_first_render_opengl", "metric_factor": factor,
                "normalization_n": c / a, "sensor_position": p.tolist(),
                "sensor_rotation": r.tolist()}
    for x in (corrected_gs, corrected_cams, corrected_depths, p, r):
        x.flags.writeable = False
    return MetricSensorView(corrected_gs, corrected_cams, corrected_depths, p, r, metadata)


def validate_metric_result(result, position, rotation):
    metadata = getattr(result, "geometry_metadata", None)
    if (not isinstance(metadata, dict) or metadata.get("frame") != MAP_FRAME
            or metadata.get("units") != "m"):
        raise GeometryContractError("Mapper requires validated meter-based geometry for S and E")
    views = metadata.get("trajectories", [])
    p, r = sensor_pose(position, rotation)
    if len(views) != 3 or [v.get("trajectory_id") for v in views] != [0, 1, 2]:
        raise GeometryContractError("expected ordered L/R/U metric views")
    for view in views:
        if (view.get("frame") != MAP_FRAME or view.get("units") != "m"
                or view.get("generation_id") != metadata.get("generation_id")
                or view.get("pose_source") != POSE_SOURCE
                or not np.array_equal(view.get("sensor_position"), p)
                or not np.array_equal(view.get("sensor_rotation"), r)):
            raise GeometryContractError("metric trajectories have mixed generation or stale sensor pose")
    if (result.gs.shape != result.semantic_gs.shape or len(result.gs) != len(result.labels)
            or not np.array_equal(result.gs[:, :3], result.semantic_gs[:, :3])
            or not np.array_equal(result.semantic_gs[:, -1], result.labels)):
        raise GeometryContractError("S/E centers or semantic label rows differ")
    return metadata
