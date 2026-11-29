"""Pure CPU geometry support for completion, independent of class and agent pose.

Keep substantial 3D components plus nearby sparse fragments. Small, remote
islands cannot provide completion support. Entity memory and verifier state
are never modified. Non-completion scoring does not call this module.
"""
import math

import numpy as np
from scipy.spatial import cKDTree

MIN_COMPONENT_POINTS = 3
MIN_COMPONENT_FRACTION = 0.05
CONNECT_SPACING_FACTOR = 2.0
FRAGMENT_RADIUS_FACTOR = 3.0


def completion_support(points, voxel_size):
    """Return original row indices and audit details; all distances are 3D.

    Components use twice max(voxel size, median nearest-neighbor spacing).
    Substantial means >=3 distinct positions and >=5% of the largest component.
    Fragments within three connection radii of substantial components survive;
    this admits nearby sparse surface pieces without reconnecting remote islands.
    No substantial component means no completion support, not a fallback to all.
    """
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError('Completion cloud requires N x >=3 points')
    if not math.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError('Completion voxel size must be finite and positive')
    finite_rows = np.flatnonzero(np.isfinite(points[:, :3]).all(axis=1))
    xyz, inverse = np.unique(points[finite_rows, :3], axis=0, return_inverse=True)
    info = dict(policy='supported_3d_components_v1', input_points=len(points),
                finite_points=len(finite_rows), unique_points=len(xyz),
                kept_points=0, removed_points=len(points), status='NO_SUPPORTED_COMPONENT',
                min_component_fraction=MIN_COMPONENT_FRACTION,
                fragment_radius_factor=FRAGMENT_RADIUS_FACTOR)
    if len(xyz) < MIN_COMPONENT_POINTS:
        return np.empty(0, dtype=np.int64), info

    tree = cKDTree(xyz)
    spacing = float(np.median(tree.query(xyz, k=2)[0][:, 1]))
    radius = CONNECT_SPACING_FACTOR * max(float(voxel_size), spacing)
    unseen = np.ones(len(xyz), dtype=bool)
    components = []
    # Query one neighborhood at a time; do not allocate an N x N matrix or
    # retain a dense graph. Stable row traversal makes ties reproducible.
    for start in range(len(xyz)):
        if not unseen[start]:
            continue
        unseen[start] = False
        pending = [start]
        component = []
        while pending:
            index = pending.pop()
            component.append(index)
            neighbors = np.asarray(tree.query_ball_point(xyz[index], radius), dtype=np.int64)
            fresh = neighbors[unseen[neighbors]]
            unseen[fresh] = False
            pending.extend(fresh.tolist())
        components.append(np.asarray(component, dtype=np.int64))

    sizes = sorted((len(c) for c in components), reverse=True)
    minimum = max(MIN_COMPONENT_POINTS, math.ceil(MIN_COMPONENT_FRACTION * sizes[0]))
    substantial = [c for c in components if len(c) >= minimum]
    info.update(median_neighbor_spacing=spacing, connection_radius=radius,
                fragment_radius=FRAGMENT_RADIUS_FACTOR * radius,
                component_count=len(components), largest_component_points=sizes[0],
                component_sizes=sizes[:32], component_sizes_omitted=max(0, len(sizes)-32),
                min_component_points=minimum, substantial_components=len(substantial))
    if not substantial:
        return np.empty(0, dtype=np.int64), info

    anchor_tree = cKDTree(xyz[np.concatenate(substantial)])
    supported = anchor_tree.query(xyz, k=1)[0] <= FRAGMENT_RADIUS_FACTOR * radius
    indices = finite_rows[supported[inverse]]
    info.update(kept_points=len(indices), removed_points=len(points)-len(indices),
                status='SUPPORTED' if len(indices) else 'NO_SUPPORTED_COMPONENT')
    return indices, info
