"""Gaussian-splat geometry, distance, and grid-projection helpers."""

import numpy as np
import open3d as o3d
import torch
import cv2


def gs_from_array(positions, colors, radius=0.03, opacity=1.0, label=0):
    """
    positions: (N,3)
    colors:    (N,3) or (3,)
    return: (N,9)  [x,y,z, r,g,b, rad, opa, label]
    """
    if positions is None:
        return np.zeros((0, 9), dtype=np.float32)

    positions = np.asarray(positions, dtype=np.float32)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"positions must have shape (N,3), got {positions.shape}")

    N = positions.shape[0]
    if N == 0:
        return np.zeros((0, 9), dtype=np.float32)

    # Normalize input colors.
    if colors is None:
        colors = np.ones((N, 3), dtype=np.float32)
    else:
        colors = np.asarray(colors, dtype=np.float32)
        if colors.ndim == 1 and colors.shape[0] == 3:
            # Broadcast a single RGB value to all points.
            colors = np.tile(colors[None, :], (N, 1))
        elif colors.shape[0] != N:
            raise ValueError(f"colors length ({colors.shape[0]}) does not match positions length ({N})")

    # Rescale 8-bit RGB values to [0, 1].
    if colors.size > 0 and colors.max() > 1.0:
        colors = colors / 255.0

    # Append radius, opacity, and semantic label.
    rad = np.full((N, 1), float(radius), dtype=np.float32)
    opa = np.full((N, 1), float(opacity), dtype=np.float32)
    lab = np.full((N, 1), float(label), dtype=np.float32)

    gs = np.concatenate([positions, colors, rad, opa, lab], axis=1)
    return gs


def gs_merge(a, b):
    if a is None or a.shape[0] == 0:
        return b if b is not None else np.zeros((0, 9), dtype=np.float32)
    if b is None or b.shape[0] == 0:
        return a
    return np.concatenate([a, b], axis=0)


def gs_voxel_downsample(gs, voxel_size=0.05):
    if gs is None or gs.shape[0] == 0:
        return gs if gs is not None else np.zeros((0, 9), dtype=np.float32)

    coords = (gs[:, :3] / float(voxel_size)).astype(np.int32)
    # Stable lexicographic order keeps the same first input point per voxel as
    # np.unique(..., axis=0, return_index=True), without structured-row sorting.
    order = np.lexsort((coords[:, 2], coords[:, 1], coords[:, 0]))
    sorted_coords = coords[order]
    first = np.empty(len(order), dtype=bool)
    first[0] = True
    first[1:] = np.any(sorted_coords[1:] != sorted_coords[:-1], axis=1)
    return gs[order[first]]


def gs_select_by_height(gs, z_min=None, z_max=None):
    if gs is None or gs.shape[0] == 0:
        return gs if gs is not None else np.zeros((0, 9), dtype=np.float32)

    mask = np.ones((gs.shape[0],), dtype=bool)
    if z_min is not None:
        mask &= gs[:, 2] > float(z_min)
    if z_max is not None:
        mask &= gs[:, 2] < float(z_max)
    return gs[mask]


# Bound the pairwise output, not the point count or navigation search space.
_CDIST_MAX_OUTPUT_BYTES = 64 * 1024 * 1024


def _nearest_distances(pointsA, pointsB):
    """Exact per-A minimum, chunking only the larger point dimension."""
    num_a, num_b = pointsA.shape[0], pointsB.shape[0]
    dense_bytes = num_a * num_b * pointsA.element_size()
    axis = 0 if num_a >= num_b else 1
    smaller = num_b if axis == 0 else num_a
    chunk_size = max(1, _CDIST_MAX_OUTPUT_BYTES // (max(1, smaller) * pointsA.element_size()))
    if dense_bytes <= _CDIST_MAX_OUTPUT_BYTES:
        return torch.cdist(pointsA, pointsB).min(dim=1).values

    # Keep the original cdist kernel choice even for a short final chunk.
    compute_mode = "use_mm_for_euclid_dist" if max(num_a, num_b) > 25 else "donot_use_mm_for_euclid_dist"
    if axis == 0:
        distances = pointsA.new_empty(num_a)
        for start in range(0, num_a, chunk_size):
            distances[start:start + chunk_size] = torch.cdist(
                pointsA[start:start + chunk_size], pointsB, compute_mode=compute_mode
            ).min(dim=1).values
    else:
        distances = pointsA.new_full((num_a,), float("inf"))
        for start in range(0, num_b, chunk_size):
            chunk_min = torch.cdist(
                pointsA, pointsB[start:start + chunk_size], compute_mode=compute_mode
            ).min(dim=1).values
            distances = torch.minimum(distances, chunk_min)
    return distances


def gs_distance_torch(gsA, gsB, device='cpu'):
    if gsA is None or (isinstance(gsA, np.ndarray) and gsA.shape[0] == 0):
        return torch.zeros((0,), device=device)
    if gsB is None or (isinstance(gsB, np.ndarray) and gsB.shape[0] == 0):
        # Preserve the zero-distance sentinel when no reference points exist.
        Na = gsA.shape[0] if isinstance(gsA, np.ndarray) else gsA.size(0)
        return torch.zeros((Na,), device=device)

    if isinstance(gsA, np.ndarray):
        pointsA = torch.tensor(gsA[:, :3], device=device, dtype=torch.float32)
    else:  # torch
        pointsA = gsA[:, :3].to(device=device, dtype=torch.float32)

    if isinstance(gsB, np.ndarray):
        pointsB = torch.tensor(gsB[:, :3], device=device, dtype=torch.float32)
    else:
        pointsB = gsB[:, :3].to(device=device, dtype=torch.float32)

    return _nearest_distances(pointsA, pointsB)


def gs_2d_distance_torch(gsA, gsB, device='cpu'):
    if gsA is None or (isinstance(gsA, np.ndarray) and gsA.shape[0] == 0):
        return torch.zeros((0,), device=device)
    if gsB is None or (isinstance(gsB, np.ndarray) and gsB.shape[0] == 0):
        Na = gsA.shape[0] if isinstance(gsA, np.ndarray) else gsA.size(0)
        return torch.zeros((Na,), device=device)

    if isinstance(gsA, np.ndarray):
        pointsA = torch.tensor(gsA[:, :3], device=device, dtype=torch.float32)
    else:
        pointsA = gsA[:, :3].to(device=device, dtype=torch.float32)

    if isinstance(gsB, np.ndarray):
        pointsB = torch.tensor(gsB[:, :3], device=device, dtype=torch.float32)
    else:
        pointsB = gsB[:, :3].to(device=device, dtype=torch.float32)

    pointsA[:, 2] = 0.0
    pointsB[:, 2] = 0.0

    return _nearest_distances(pointsA, pointsB)


def gs_to_o3d(gs):
    if gs is None or gs.shape[0] == 0:
        return o3d.geometry.PointCloud()
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(gs[:, :3])
    pcd.colors = o3d.utility.Vector3dVector(gs[:, 3:6])
    return pcd


def project_frontier_gs(obstacle_gs,
                        navigable_gs,
                        obstacle_height=-0.7,
                        grid_resolution=0.25):
    """
    navigable_gs: (Nn, 9)
    return:
    """
    np_obstacle_points = obstacle_gs[:, :3] if obstacle_gs is not None and obstacle_gs.shape[0] > 0 \
        else np.zeros((0, 3), dtype=np.float32)
    np_navigable_points = navigable_gs[:, :3] if navigable_gs is not None and navigable_gs.shape[0] > 0 \
        else np.zeros((0, 3), dtype=np.float32)

    if np_obstacle_points.shape[0] == 0 and np_navigable_points.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)

    np_all_points = np.concatenate((np_obstacle_points, np_navigable_points), axis=0)
    max_bound = np.max(np_all_points, axis=0)
    min_bound = np.min(np_all_points, axis=0)

    grid_dimensions = np.ceil((max_bound - min_bound) / grid_resolution).astype(int)
    grid_dimensions = np.maximum(grid_dimensions, 1)

    grid_map = np.ones((grid_dimensions[0], grid_dimensions[1]), dtype=np.int32)

    navigable_indices = np.floor((np_navigable_points - min_bound) / grid_resolution).astype(int)
    navigable_indices[:, 0] = np.clip(navigable_indices[:, 0], 0, grid_dimensions[0] - 1)
    navigable_indices[:, 1] = np.clip(navigable_indices[:, 1], 0, grid_dimensions[1] - 1)
    if grid_dimensions.shape[0] >= 3:
        z_clipped = np.clip(navigable_indices[:, 2], 0, grid_dimensions[2] - 1)
    else:
        z_clipped = np.zeros((navigable_indices.shape[0],), dtype=int)

    navigable_voxels = np.zeros(grid_dimensions, dtype=np.int32)
    navigable_voxels[navigable_indices[:, 0],
                     navigable_indices[:, 1],
                     z_clipped] = 1
    navigable_map = (navigable_voxels.sum(axis=2) > 0)
    grid_map[np.where(navigable_map > 0)] = 3   # 3 = navigable

    obstacle_indices = np.floor((np_obstacle_points - min_bound) / grid_resolution).astype(int)
    obstacle_indices[:, 0] = np.clip(obstacle_indices[:, 0], 0, grid_dimensions[0] - 1)
    obstacle_indices[:, 1] = np.clip(obstacle_indices[:, 1], 0, grid_dimensions[1] - 1)
    if grid_dimensions.shape[0] >= 3:
        z_clipped_obs = np.clip(obstacle_indices[:, 2], 0, grid_dimensions[2] - 1)
    else:
        z_clipped_obs = np.zeros((obstacle_indices.shape[0],), dtype=int)

    obstacle_voxels = np.zeros(grid_dimensions, dtype=np.int32)
    obstacle_voxels[obstacle_indices[:, 0],
                    obstacle_indices[:, 1],
                    z_clipped_obs] = 1
    obstacle_map = (obstacle_voxels.sum(axis=2) > 0)
    grid_map[np.where(obstacle_map > 0)] = 0     # 0 = obstacle

    outer_border_navigable = ((grid_map == 3) * 255).astype(np.uint8)
    contours, hierarchiy = cv2.findContours(
        outer_border_navigable,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )
    outer_border_navigable = cv2.drawContours(
        np.zeros((grid_map.shape[0], grid_map.shape[1]), dtype=np.uint8),
        contours,
        -1,
        (255, 255, 255),
        1
    ).astype(np.float32)

    obstacles = ((grid_map == 0) * 255).astype(np.uint8)
    obstacles = cv2.dilate(obstacles, np.ones((3, 3), dtype=np.uint8))
    outer_border_navigable = ((outer_border_navigable - obstacles) > 0)

    grid_map_x, grid_map_y = np.where(outer_border_navigable > 0)
    # Convert border grid indices back into map coordinates.
    grid_indexes = np.stack(
        (grid_map_x,
         grid_map_y,
         obstacle_height * np.ones((grid_map_x.shape[0],), dtype=np.float32)),
        axis=1
    )
    frontier_points = grid_indexes * grid_resolution + min_bound

    return frontier_points

def project_to_camera_gs(points_xyz, intrinsic, position, rotation):
    """
    points_xyz: (N,3) numpy
    intrinsic: 3x3
    position: (3,)
    return: pixel_x, pixel_y, depth
    """
    extrinsic = np.eye(4, dtype=np.float32)
    extrinsic[0:3, 0:3] = rotation
    extrinsic[0:3, 3] = position
    extrinsic = np.linalg.inv(extrinsic)

    if points_xyz.ndim == 1:
        points_xyz = points_xyz[None, :]
    ones = np.ones((points_xyz.shape[0], 1), dtype=np.float32)
    homo = np.concatenate([points_xyz, ones], axis=1)           # (N,4)
    cam_pts = (extrinsic @ homo.T).T[:, :3]                      # (N,3)
    depth = -cam_pts[:, 2]
    eps = 1e-6
    depth = np.where(depth < eps, eps, depth)

    px = (cam_pts[:, 0] * intrinsic[0, 0] / depth + intrinsic[0, 2]).astype(np.int32)
    py = (-cam_pts[:, 1] * intrinsic[1, 1] / depth
          - intrinsic[1, 2] + intrinsic[1, 2] * 2 - 1).astype(np.int32)
    return px, py, depth

def translate_point_to_grid_gs(gs_points, point_poses, grid_resolution=0.25):
    if gs_points is None or gs_points.shape[0] == 0:
        point_poses = np.atleast_2d(point_poses)
        return np.zeros((point_poses.shape[0], 2), dtype=np.int32)

    np_all_points = gs_points[:, :3]   # (N,3)
    min_bound = np.min(np_all_points, axis=0)  # (3,)

    point_poses = np.atleast_2d(point_poses).astype(np.float32)  # (M,3)
    grid_index = np.floor((point_poses - min_bound) / grid_resolution).astype(np.int32)
    return grid_index[:, 0:2]

def translate_grid_to_point_gs(gs_points, grid_indexes, grid_resolution=0.25):
    """
    gs_points: (N,9)
    """
    if gs_points is None or gs_points.shape[0] == 0:
        grid_indexes = np.atleast_2d(grid_indexes)
        return np.zeros((grid_indexes.shape[0], 3), dtype=np.float32)

    np_all_points = gs_points[:, :3]
    min_bound = np.min(np_all_points, axis=0)  # (3,)

    grid_indexes = np.atleast_2d(grid_indexes).astype(np.float32)
    # Complete 2D grid indices with the ground-plane coordinate.
    if grid_indexes.shape[1] == 2:
        # (M,2) -> (M,3)
        grid_indexes = np.concatenate(
            [grid_indexes, np.zeros((grid_indexes.shape[0], 1), dtype=np.float32)],
            axis=1
        )

    translate_points = grid_indexes * grid_resolution + min_bound
    return translate_points.astype(np.float32)

def project_costmap_gs(navigable_gs, affordance_value, grid_resolution=0.25, walkable_values=None):
    """
    walkable_values: optional (N,) bool; return a separate grid mask when supplied.
    return:
    """
    if navigable_gs is None or navigable_gs.shape[0] == 0:
        empty = (np.zeros((1, 1), dtype=np.float32), np.zeros((1, 1, 3), dtype=np.uint8))
        return (*empty, np.zeros((1, 1), dtype=bool)) if walkable_values is not None else empty

    navigable_points = navigable_gs[:, :3]  # (N,3)

    max_bound = np.max(navigable_points, axis=0)
    min_bound = np.min(navigable_points, axis=0)

    # A point/line map must still have at least one cell on each axis.
    grid_dimensions = np.maximum(np.ceil((max_bound - min_bound) / grid_resolution).astype(int), 1)

    navigable_voxels = np.zeros(grid_dimensions, dtype=np.float32)

    navigable_indices = np.floor((navigable_points - min_bound) / grid_resolution).astype(int)
    # clamp
    navigable_indices[:, 0] = np.clip(navigable_indices[:, 0], 0, grid_dimensions[0] - 1)
    navigable_indices[:, 1] = np.clip(navigable_indices[:, 1], 0, grid_dimensions[1] - 1)
    if grid_dimensions.shape[0] > 2:
        navigable_indices[:, 2] = np.clip(navigable_indices[:, 2], 0, grid_dimensions[2] - 1)
    else:
        z_idx = np.zeros((navigable_indices.shape[0], 1), dtype=int)
        navigable_indices = np.concatenate([navigable_indices, z_idx], axis=1)

    navigable_voxels[
        navigable_indices[:, 0],
        navigable_indices[:, 1],
        navigable_indices[:, 2]
    ] = affordance_value

    # Use the maximum projected score before converting it to a cost.
    navigable_costmap = navigable_voxels.max(axis=2)
    navigable_costmap = 1 - navigable_costmap  # Higher affinity corresponds to lower cost.

    color_navigable_costmap = cv2.applyColorMap(
        (navigable_costmap * 255).astype(np.uint8),
        cv2.COLORMAP_JET
    )
    color_navigable_costmap = cv2.resize(
        color_navigable_costmap,
        (0, 0),
        fx=5, fy=5,
        interpolation=cv2.INTER_NEAREST
    )
    if walkable_values is not None:
        # Unknown cells and cells containing blocked navigation points stay blocked.
        walkable_values = np.asarray(walkable_values, dtype=bool)
        rows, cols = navigable_indices[:, 0], navigable_indices[:, 1]
        occupied = np.zeros(navigable_costmap.shape, dtype=bool)
        blocked = np.zeros_like(occupied)
        occupied[rows, cols] = True
        blocked[rows[~walkable_values], cols[~walkable_values]] = True
        return navigable_costmap, color_navigable_costmap, occupied & ~blocked
    return navigable_costmap, color_navigable_costmap
