import math

import numpy as np
import torch

from dream_utils.debug import dream_debug_print
from dream_utils.gaussian import gs_voxel_downsample
from dream_utils.align_scale import scale_process


# Normalization constant for the zero-order spherical harmonics coefficient.
DC_DIVISOR = 0.28209479177387814
DEFAULT_SIMPLIFIED_GS_RADIUS = 0.05 * 0.6

def scene_params_to_normal_gs_dict(
    scene_params,
    t_norm=None,
    opacity_threshold: float = 0.0,
):
    gaussians = torch.as_tensor(scene_params).detach().float().cpu()
    sh_degree = int(math.sqrt((gaussians.shape[-1] - sum([3, 1, 3, 4])) / 3 - 1))
    xyz, opacity, scale, rotation, feature = gaussians.split(
        [3, 1, 3, 4, (sh_degree + 1) ** 2 * 3],
        dim=-1,
    )

    if opacity_threshold > 0:
        keep = opacity[..., 0] >= opacity_threshold
        xyz = xyz[keep]
        opacity = opacity[keep]
        scale = scale[keep]
        rotation = rotation[keep]
        feature = feature[keep]

    if t_norm is not None:
        t_norm_value = float(torch.as_tensor(t_norm).detach().cpu().item())
        xyz = xyz * t_norm_value
        scale = scale * t_norm_value

    opacity = torch.log(opacity.clamp(1e-6, 1.0 - 1e-6) / (1.0 - opacity.clamp(1e-6, 1.0 - 1e-6)))
    scale = torch.log(scale + 1e-8)

    xyz_np = xyz.numpy().astype(np.float32)
    feature_np = feature.numpy().astype(np.float32)
    opacity_np = opacity.numpy().astype(np.float32).reshape(-1)
    scale_np = scale.numpy().astype(np.float32)
    rotation_np = rotation.numpy().astype(np.float32)

    return {
        "x": xyz_np[:, 0],
        "y": xyz_np[:, 1],
        "z": xyz_np[:, 2],
        "f_dc_0": feature_np[:, 0],
        "f_dc_1": feature_np[:, 1],
        "f_dc_2": feature_np[:, 2],
        "opacity": opacity_np,
        "scale_0": scale_np[:, 0],
        "scale_1": scale_np[:, 1],
        "scale_2": scale_np[:, 2],
        "rot_0": rotation_np[:, 0],
        "rot_1": rotation_np[:, 1],
        "rot_2": rotation_np[:, 2],
        "rot_3": rotation_np[:, 3],
    }


# =========================================================
# Convert standard Gaussian parameters to compact per-point arrays.
# =========================================================
def normal_to_simplified_const(gs_dict,
                               radius: float = 0.03,
                               opacity: float = 1.0,
                               label: int = 0) -> np.ndarray:
    x = np.asarray(gs_dict["x"], dtype=np.float32)
    y = np.asarray(gs_dict["y"], dtype=np.float32)
    z = np.asarray(gs_dict["z"], dtype=np.float32)
    centers = np.stack([x, y, z], axis=1)  # (N,3)

    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    r_dc = np.asarray(gs_dict["f_dc_0"], dtype=np.float32) / DC_DIVISOR
    g_dc = np.asarray(gs_dict["f_dc_1"], dtype=np.float32) / DC_DIVISOR
    b_dc = np.asarray(gs_dict["f_dc_2"], dtype=np.float32) / DC_DIVISOR
    colors = np.stack([_sigmoid(r_dc), _sigmoid(g_dc), _sigmoid(b_dc)], axis=1)

    N = centers.shape[0]
    rad = np.full((N, 1), float(radius), dtype=np.float32)
    opa = np.full((N, 1), float(opacity), dtype=np.float32)
    lab = np.full((N, 1), float(label), dtype=np.float32)

    gs_array = np.concatenate(
        [centers, colors.astype(np.float32), rad, opa, lab],
        axis=1
    )  # (N,9)

    return gs_array


def normal_gs_to_simplified_gs(
    normal_gs,
    *,
    depth_real: np.ndarray | None = None,
    depth_gs: np.ndarray | None = None,
    radius: float = DEFAULT_SIMPLIFIED_GS_RADIUS,
    max_sigma: float | None = None,
    min_alpha: float = 0.01,
    keep_ratio: float | None = 0.98,
    return_scale: bool = False,
):
    """
    Shared pipeline for converting dense/normal GS to the simplified (N,9) format.
    """
    alignment_scale = 1.0
    if depth_real is not None and depth_gs is not None:
        normal_gs, alignment_scale = scale_process(normal_gs, depth_real, depth_gs, return_scale=True)

    filtered_gs = filter_normal_gs(
        normal_gs,
        max_sigma=max_sigma,
        min_alpha=min_alpha,
        keep_ratio=keep_ratio,
    )
    simplified_gs = normal_to_simplified_const(
        filtered_gs,
        radius=radius,
    )
    simplified_gs = gs_voxel_downsample(simplified_gs)
    return (simplified_gs, alignment_scale) if return_scale else simplified_gs


# =========================================================
# Filter Gaussian parameters by scale, opacity and distance.
# =========================================================
def filter_normal_gs(
    gs_dict,
    max_sigma: float | None = None,   # None selects a percentile-based threshold.
    min_alpha: float = 0.01,
    keep_ratio: float | None = 0.98,
    debug: bool = False,
):
    x = np.asarray(gs_dict["x"], dtype=np.float32)
    y = np.asarray(gs_dict["y"], dtype=np.float32)
    z = np.asarray(gs_dict["z"], dtype=np.float32)
    xyz = np.stack([x, y, z], axis=1)

    # Scale parameters are stored in log-space.
    s0 = np.exp(np.asarray(gs_dict["scale_0"], dtype=np.float32))
    s1 = np.exp(np.asarray(gs_dict["scale_1"], dtype=np.float32))
    s2 = np.exp(np.asarray(gs_dict["scale_2"], dtype=np.float32))
    max_sigma_arr = np.max(np.stack([s0, s1, s2], axis=1), axis=1)

    opacity_raw = np.asarray(gs_dict["opacity"], dtype=np.float32)
    alpha = 1.0 / (1.0 + np.exp(-opacity_raw))

    if debug:
        sigma_p = np.percentile(max_sigma_arr, [50, 75, 90, 95, 99])
        alpha_p = np.percentile(alpha, [10, 25, 50, 75, 90])
        print(
            f"[filter_normal_gs] total={xyz.shape[0]}, "
            f"sigma min/max={max_sigma_arr.min():.4f}/{max_sigma_arr.max():.4f}, "
            f"alpha min/max={alpha.min():.4f}/{alpha.max():.4f}"
        )
        print(f"[filter_normal_gs] sigma percentiles 50/75/90/95/99: "
              f"{sigma_p}")
        print(f"[filter_normal_gs] alpha percentiles 10/25/50/75/90: "
              f"{alpha_p}")

    # Estimate the scale cutoff when none was provided.
    if max_sigma is None:
        # Use a modest margin above the 95th percentile.
        max_sigma = float(np.percentile(max_sigma_arr, 95) * 1.1)
        if debug:
            print(f"[filter_normal_gs] auto max_sigma set to {max_sigma:.4f}")

    # Filter by Gaussian size and opacity.
    mask = (max_sigma_arr < max_sigma) & (alpha > min_alpha)
    n1 = int(mask.sum())
    dream_debug_print(f"[filter_normal_gs] after sigma/alpha filter: {n1}")

    if n1 == 0:
        print("[filter_normal_gs] WARNING: all points removed by sigma/alpha; "
              "fallback to no filter.")
        return gs_dict

    xyz_f = xyz[mask]

    # Optionally trim distant Gaussian outliers.
    if (
        keep_ratio is not None
        and 0.0 < keep_ratio < 1.0
        and n1 > 10
    ):
        center = xyz_f.mean(axis=0)
        dist = np.linalg.norm(xyz_f - center, axis=1)
        th = np.quantile(dist, keep_ratio)
        mask2 = dist <= th

        final_mask = np.zeros_like(mask, dtype=bool)
        final_mask[np.where(mask)[0][mask2]] = True
        dream_debug_print(
            f"[filter_normal_gs] after distance clip "
            f"(keep_ratio={keep_ratio}): {final_mask.sum()}"
        )
    else:
        final_mask = mask
        dream_debug_print("[filter_normal_gs] skip distance clip")

    out = {k: v[final_mask] for k, v in gs_dict.items()}
    return out


# =========================================================
# Coordinate transforms from W1 to W.
# =========================================================
def compute_W1_to_W_from_c2w(c2w_W: np.ndarray, c2w_W1: np.ndarray) -> np.ndarray:
    """
    W1_to_W = c2w_W @ inv(c2w_W1)
    """
    c2w_W = np.asarray(c2w_W, dtype=np.float32).reshape(4, 4)
    c2w_W1 = np.asarray(c2w_W1, dtype=np.float32).reshape(4, 4)
    return c2w_W @ np.linalg.inv(c2w_W1)


def transform_gs_W1_to_W(gs_simplified: np.ndarray,
                         W1_to_W: np.ndarray | None) -> np.ndarray:
    if gs_simplified is None or gs_simplified.shape[0] == 0:
        return gs_simplified
    if W1_to_W is None:
        return gs_simplified

    W1_to_W = np.asarray(W1_to_W, dtype=np.float32).reshape(4, 4)
    xyz = gs_simplified[:, :3]
    ones = np.ones((xyz.shape[0], 1), dtype=np.float32)
    xyz_h = np.concatenate([xyz, ones], axis=1)         # (N,4)
    xyz_W = (xyz_h @ W1_to_W.T)[:, :3]                  # (N,3)

    out = gs_simplified.copy()
    out[:, :3] = xyz_W
    return out


# =========================================================
# Convert OpenGL coordinates into the navigation map frame.
# =========================================================
def transform_gs_opengl_to_habitat_final(gs: np.ndarray) -> np.ndarray:
    """


        x_f = x_o
        y_f = -z_o
        z_f =  y_o
    """
    if gs is None or gs.shape[0] == 0:
        return gs

    xyz = gs[:, :3]
    x = xyz[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2]

    x_f = x
    y_f = z
    z_f = y

    xyz_f = np.stack([x_f, y_f, z_f], axis=1)

    out = gs.copy()
    out[:, :3] = xyz_f
    return out


def process_scene_params_to_simplified_gs(
    scene_params,
    depth_real: np.ndarray,
    depth_gs: np.ndarray,
    t_norm=None,
    return_scale: bool = False,
):
    normal_gs = scene_params_to_normal_gs_dict(
        scene_params=scene_params,
        t_norm=t_norm,
        opacity_threshold=0.0,
    )
    return normal_gs_to_simplified_gs(
        normal_gs,
        depth_real=depth_real,
        depth_gs=depth_gs,
        return_scale=return_scale,
    )

def process_gs_to_world(gs, w1_to_w: np.ndarray | None):
    # Transform positions from W1 to W in OpenGL coordinates.
    if w1_to_w is not None:
        gs = transform_gs_W1_to_W(gs, w1_to_w)
    # Convert coordinates from OpenGL to the navigation frame.
    world_gs = transform_gs_opengl_to_habitat_final(gs)

    return world_gs
