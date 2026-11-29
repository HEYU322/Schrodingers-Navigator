"""Semantic labeling utilities for imagined Gaussian splats."""

from __future__ import annotations

import numpy as np
from habitat_sim.utils.common import d3_40_colors_rgb

from dream_utils.camera_utils import quaternion_to_matrix_np
from dream_utils.debug import dream_debug_print
from dream_utils.gaussian import gs_from_array


DEFAULT_CONF_THRESH = 0.3


def _empty_index_array() -> np.ndarray:
    return np.empty((0,), dtype=np.int32)


def _camera_row_to_projection_inputs(camera_row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    quaternion = camera_row[0:4]
    position = camera_row[4:7]

    rotation = quaternion_to_matrix_np(quaternion)
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, :3] = rotation
    c2w[:3, 3] = position

    fx, fy, cx, cy = camera_row[7:]
    intrinsic = np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return intrinsic, np.linalg.inv(c2w)


def _camera_array_to_projection_inputs(cameras: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    intrinsics = []
    world_to_cameras = []
    for camera_row in cameras:
        intrinsic, world_to_camera = _camera_row_to_projection_inputs(camera_row)
        intrinsics.append(intrinsic)
        world_to_cameras.append(world_to_camera)
    return intrinsics, world_to_cameras


def project_world_to_pixel(
    points_w,
    K_norm,
    T_cw,
    img_shape,
    opengl_camera: bool = True,
):
    """

    return:
    """
    height, width = img_shape[:2]
    points_w = np.asarray(points_w, dtype=np.float32)
    num_points = points_w.shape[0]

    dream_debug_print(f"[project_world_to_pixel] N points = {num_points}, img HxW = {height}x{width}")

    points_h = np.concatenate(
        [points_w, np.ones((num_points, 1), dtype=np.float32)],
        axis=1,
    )
    points_c = (T_cw @ points_h.T).T

    x_cam = points_c[:, 0]
    y_cam = points_c[:, 1]
    z_cam = points_c[:, 2]

    if opengl_camera:
        x = x_cam
        # Same OpenGL -> OpenCV Y/Z flip used by FlashWorld/models/render.py.
        y = -y_cam
        z = -z_cam
    else:
        x = x_cam
        y = y_cam
        z = z_cam

    valid_front = z > 1e-6
    num_valid_front = int(valid_front.sum())
    dream_debug_print(f"[project_world_to_pixel] z>0 (after OpenGL->OpenCV flip): {num_valid_front}/{num_points}")

    if not np.any(valid_front):
        return _empty_index_array(), _empty_index_array(), _empty_index_array()

    x = x[valid_front]
    y = y[valid_front]
    z = z[valid_front]

    fx = K_norm[0, 0] * width
    fy = K_norm[1, 1] * height
    cx = K_norm[0, 2] * width
    cy = K_norm[1, 2] * height

    u = (fx * (x / z) + cx).astype(np.int32)
    v = (fy * (y / z) + cy).astype(np.int32)

    inside_image = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    num_in_image = int(inside_image.sum())
    dream_debug_print(f"[project_world_to_pixel] in image: {num_in_image}/{num_valid_front}")

    if not np.any(inside_image):
        return _empty_index_array(), _empty_index_array(), _empty_index_array()

    idx_valid = np.where(valid_front)[0][inside_image]
    u = u[inside_image]
    v = v[inside_image]

    dream_debug_print(f"[project_world_to_pixel] u range: [{u.min()}, {u.max()}], v range: [{v.min()}, {v.max()}]")
    return u, v, idx_valid


def build_semantic_id_map(rgb, percevior, class_to_id=None, conf_thresh: float = DEFAULT_CONF_THRESH):
    """
    rgb: HxWx3
    """
    height, width = rgb.shape[:2]
    if class_to_id is None:
        class_to_id = {}

    classes, masks, confidences, _ = percevior.perceive(rgb)

    dream_debug_print(f"[build_semantic_id_map] detected classes: {classes}")
    dream_debug_print(f"[build_semantic_id_map] confidences: {confidences}")

    semantic_id_map = -np.ones((height, width), dtype=np.int32)
    for cls_name, mask, score in zip(classes, masks, confidences):
        if score < conf_thresh:
            continue
        class_id = class_to_id.setdefault(cls_name, len(class_to_id))
        semantic_id_map[mask.astype(bool)] = class_id

    num_semantic_pixels = int((semantic_id_map >= 0).sum())
    dream_debug_print(f"[build_semantic_id_map] num semantic pixels: {num_semantic_pixels}")
    dream_debug_print(f"[build_semantic_id_map] class_to_id: {class_to_id}")
    return semantic_id_map, class_to_id


def label_gs_single_view(
    gs,
    rgb,
    K,
    T_cw,
    percevior,
    class_to_id=None,
    conf_thresh: float = DEFAULT_CONF_THRESH,
    depth=None,
):
    """
    gs: (N,9)  [x,y,z, r,g,b, rad, opa, label]
    """
    num_gaussians = gs.shape[0]
    positions = gs[:, 0:3].astype(np.float32)

    dream_debug_print(f"[label_gs_single_view] N gs = {num_gaussians}")
    dream_debug_print(f"[label_gs_single_view] rgb shape = {rgb.shape}")
    dream_debug_print(f"[label_gs_single_view] K =\n{K}")
    dream_debug_print(f"[label_gs_single_view] T_cw =\n{T_cw}")

    semantic_id_map, class_to_id = build_semantic_id_map(
        rgb,
        percevior,
        class_to_id=class_to_id,
        conf_thresh=conf_thresh,
    )

    u, v, idx_valid = project_world_to_pixel(positions, K, T_cw, rgb.shape)
    labels = -np.ones((num_gaussians,), dtype=np.int32)

    if u.size == 0:
        dream_debug_print("[label_gs_single_view] no gs projected into image, all labels = -1")
        return labels, class_to_id

    z_gs = -(positions[idx_valid] @ T_cw[2, :3] + T_cw[2, 3])
    if depth is None:
        raise ValueError('Rendered depth is required for semantic occlusion checks')
    z_img = np.asarray(depth)[v, u]
    # Allow one projected pixel or one simplified splat diameter. All quantities
    # use the same aligned units; the production radius remains unchanged.
    focal_pixels = min(K[0, 0] * rgb.shape[1], K[1, 1] * rgb.shape[0])
    tolerance = np.maximum(2 * gs[idx_valid, 6], z_img / focal_pixels)
    visible = np.isfinite(z_img) & (z_img > 0) & (np.abs(z_gs - z_img) <= tolerance)
    labels[idx_valid[visible]] = semantic_id_map[v[visible], u[visible]]
    num_assigned = int((labels >= 0).sum())
    dream_debug_print(f"[label_gs_single_view] num gs with label >=0: {num_assigned}/{num_gaussians}")
    return labels, class_to_id


def fuse_gs_labels(label_list):
    if len(label_list) == 0:
        return np.array([], dtype=np.int32)

    label_array = np.stack(label_list, axis=0)
    _, num_gaussians = label_array.shape
    fused_labels = -np.ones((num_gaussians,), dtype=np.int32)

    for index in range(num_gaussians):
        valid_labels = label_array[:, index]
        valid_labels = valid_labels[valid_labels >= 0]
        if len(valid_labels) == 0:
            continue
        fused_labels[index] = np.argmax(np.bincount(valid_labels))

    valid_mask = fused_labels >= 0
    dream_debug_print(f"[fuse_gs_labels] num fused labels >=0: {int(valid_mask.sum())}/{num_gaussians}")
    if valid_mask.any():
        unique, counts = np.unique(fused_labels[valid_mask], return_counts=True)
        dream_debug_print(f"[fuse_gs_labels] label distribution (id:count): {dict(zip(unique, counts))}")
    return fused_labels


def colorize_gs_by_labels(gs, labels, class_to_id):
    colored_gs = gs.copy().astype(np.float32)
    if colored_gs.shape[0] == 0:
        return colored_gs

    colors = colored_gs[:, 3:6]
    id_to_class = {value: key for key, value in class_to_id.items()}
    dream_debug_print(f"[colorize_gs_by_labels] id_to_class: {id_to_class}")

    for class_id in range(len(id_to_class)):
        mask = labels == class_id
        if not np.any(mask):
            continue
        color = np.array(d3_40_colors_rgb[class_id % 40], dtype=np.float32)
        if color.max() > 1.0:
            color = color / 255.0
        colors[mask] = color

    colored_gs[:, 3:6] = colors
    colored_gs[:, -1] = labels.astype(np.float32)
    return colored_gs


def label_gs_multi_view(
    gs,
    rgbs,
    Ks,
    T_cws,
    percevior,
    conf_thresh: float = DEFAULT_CONF_THRESH,
    depths=None,
):
    if depths is None or len(rgbs) != len(Ks) or len(rgbs) != len(T_cws) or len(rgbs) != len(depths):
        raise ValueError("RGB, camera, intrinsic and rendered depth counts must match")

    class_to_id = {}
    labels_per_view = []
    for frame_idx, (rgb, intrinsic, world_to_camera) in enumerate(zip(rgbs, Ks, T_cws)):
        dream_debug_print(f"\n================ Frame {frame_idx} ================")
        labels, class_to_id = label_gs_single_view(
            gs,
            rgb,
            intrinsic,
            world_to_camera,
            percevior,
            class_to_id=class_to_id,
            conf_thresh=conf_thresh,
            depth=depths[frame_idx],
        )
        labels_per_view.append(labels)
        dream_debug_print(f"[label_gs_multi_view] Frame {frame_idx} num labels>=0: {int((labels >= 0).sum())}")

    fused_labels = fuse_gs_labels(labels_per_view)
    semantic_gs = colorize_gs_by_labels(gs, fused_labels, class_to_id)
    return semantic_gs, fused_labels, class_to_id


def semantic_gs_from_arrays(rgbs_array, cams, gs, percevior, depths):
    rgbs = [np.asarray(rgb) for rgb in np.asarray(rgbs_array)]
    intrinsics, world_to_cameras = _camera_array_to_projection_inputs(np.asarray(cams, dtype=np.float32))
    return label_gs_multi_view(
        gs,
        rgbs,
        intrinsics,
        world_to_cameras,
        percevior,
        conf_thresh=DEFAULT_CONF_THRESH,
        depths=depths,
    )


__all__ = [
    "build_semantic_id_map",
    "colorize_gs_by_labels",
    "fuse_gs_labels",
    "gs_from_array",
    "label_gs_multi_view",
    "label_gs_single_view",
    "project_world_to_pixel",
    "semantic_gs_from_arrays",
]
