# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import random


TRAJECTORY_CONFIGS = (
    ("left", 0.2),
    ("right", 0.2),
    ("up", 0.1),
)


def _normalize(v, eps=1e-9):
    n = np.linalg.norm(v)
    if n < eps:
        return v * 0.0
    return v / n


def apply_transformation(Bx4x4: np.ndarray, another_matrix: np.ndarray) -> np.ndarray:
    """
    - Bx4x4: (B, 4, 4)
    """
    if another_matrix.ndim == 2:
        B = Bx4x4.shape[0]
        another_matrix = np.broadcast_to(another_matrix, (B, 4, 4)).copy()
    # (B,4,4) x (B,4,4)
    return np.einsum("bij,bjk->bik", Bx4x4, another_matrix)


def look_at_matrix(camera_pos: np.ndarray,
                   target: np.ndarray,
                   invert_pos: bool = True) -> np.ndarray:
    """
    camera_pos, target: (3,)
    """
    camera_pos = camera_pos.astype(np.float32)
    target = target.astype(np.float32)

    forward = _normalize((target - camera_pos).astype(np.float32))
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    right = _normalize(np.cross(up, forward))
    up = np.cross(forward, right)

    look_at = np.eye(4, dtype=np.float32)
    look_at[0, :3] = right
    look_at[1, :3] = up
    look_at[2, :3] = forward
    look_at[:3, 3] = (-camera_pos) if invert_pos else camera_pos
    return look_at


def create_horizontal_trajectory(
    world_to_camera_matrix: np.ndarray,
    center_depth: float,
    positive: bool = True,
    n_steps: int = 13,
    distance: float = 0.1,
    axis: str = "x",
    camera_rotation: str = "center_facing",
) -> np.ndarray:
    look_at = np.array([0.0, 0.0, center_depth], dtype=np.float32)
    trajectory = []
    initial_camera_pos = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    for i in range(n_steps):
        if axis == "x":  # pos → right
            x = i * distance * center_depth / n_steps * (1 if positive else -1)
            y = 0.0
            z = 0.0
        elif axis == "y":  # pos → down
            x = 0.0
            y = i * distance * center_depth / n_steps * (1 if positive else -1)
            z = 0.0
        elif axis == "z":  # pos → in
            x = 0.0
            y = 0.0
            z = i * distance * center_depth / n_steps * (1 if positive else -1)
        else:
            raise ValueError("Axis should be x, y or z")

        pos = np.array([x, y, z], dtype=np.float32)
        camera_pos = initial_camera_pos + pos

        if camera_rotation == "trajectory_aligned":
            _look_at = look_at + pos * 2.0
        elif camera_rotation == "center_facing":
            _look_at = look_at
        elif camera_rotation == "no_rotation":
            _look_at = look_at + pos
        else:
            raise ValueError("Camera rotation should be center_facing or trajectory_aligned")

        view_matrix = look_at_matrix(camera_pos, _look_at)
        trajectory.append(view_matrix)

    trajectory = np.stack(trajectory, axis=0)  # (n_steps, 4, 4)
    return apply_transformation(trajectory, world_to_camera_matrix)


def generate_camera_trajectory(
    trajectory_type: str,
    initial_w2c: np.ndarray,
    initial_intrinsics: np.ndarray,
    num_frames: int,
    movement_distance: float,
    camera_rotation: str,
    center_depth: float = 1.0,
):
    """
      generated_w2cs:  (1, num_frames, 4, 4)
      generated_intrinsics: (1, num_frames, 3, 3)
    """
    initial_w2c = initial_w2c.astype(np.float32)
    initial_intrinsics = initial_intrinsics.astype(np.float32)

    if trajectory_type == "left":
        positive, axis = False, "x"
    elif trajectory_type == "right":
        positive, axis = True, "x"
    elif trajectory_type == "up":
        positive, axis = True, "y"
    else:
        raise ValueError(f"Unsupported trajectory type: {trajectory_type}")

    new_w2cs_seq = create_horizontal_trajectory(
        world_to_camera_matrix=initial_w2c,
        center_depth=center_depth,
        n_steps=num_frames,
        positive=positive,
        axis=axis,
        distance=movement_distance,
        camera_rotation=camera_rotation,
    )

    generated_w2cs = np.expand_dims(new_w2cs_seq, axis=0)

    if initial_intrinsics.ndim == 2:
        generated_intrinsics = np.broadcast_to(initial_intrinsics, (num_frames, 3, 3)).copy()
        generated_intrinsics = np.expand_dims(generated_intrinsics, axis=0)
    else:
        if initial_intrinsics.shape[0] != num_frames:
            raise ValueError(
                f"initial_intrinsics has shape {initial_intrinsics.shape}, "
                f"but num_frames={num_frames}. Please provide (3,3) or ({num_frames},3,3)."
            )
        generated_intrinsics = np.expand_dims(initial_intrinsics, axis=0)

    return generated_w2cs, generated_intrinsics


def export_trajectories_to_list(
    trajectory_list,
    intrinsics,
    assume_c2w=True,
):
    """
    assume_c2w:
                  "position":[x,y,z],
                  "quaternion":[w,x,y,z],
                  "fx":fx,"fy":fy,"cx":cx,"cy":cy
              }
    """

    output = []

    for traj_idx, traj in enumerate(trajectory_list):
        # traj: (T,4,4)
        if traj.shape[-2:] != (4,4):
            raise ValueError(f"trajectory_list[{traj_idx}] has shape {traj.shape}; expected (T,4,4)")

        T = traj.shape[0]

        R_all = traj[:, :3, :3]  # (T,3,3)
        t_all = traj[:, :3, 3]   # (T,3)

        if assume_c2w:
            cam_pos_world = t_all  # (T,3)
            cam_R_world = R_all    # camera-to-world rotation
        else:
            Rt_all = np.transpose(R_all, (0,2,1))             # (T,3,3)
            cam_pos_world = (-Rt_all @ t_all[..., None])[..., 0]  # (T,3)
            cam_R_world = Rt_all

        quat_all = matrix_to_quaternion_np(cam_R_world)  # (T,4) [w,x,y,z]

        for i in range(T):
            frame_dict = {
                "position": cam_pos_world[i].tolist(),      # [x,y,z]
                "quaternion": quat_all[i].tolist(),         # [w,x,y,z]
                "fx": intrinsics[0, 0],
                "fy": intrinsics[1, 1],
                "cx": intrinsics[0, 2],
                "cy": intrinsics[1, 2],
            }
            output.append(frame_dict)

    return output


def build_trajectory_list(
    *,
    num_frames: int,
    center_depth: float,
    camera_rotation: str,
    total_movement_distance_factor: float,
    initial_intrinsics: np.ndarray,
    seed: int,
    initial_w2c: np.ndarray,
):
    """
    Return the fixed fallback trajectories [left, right, up].
    Each trajectory contains num_frames camera poses with shape (T, 4, 4).
    """
    # Preserve the inherited RNG initialization for evaluation equivalence.
    random.seed(seed)
    np.random.seed(seed)

    trajectory_list = []
    for traj_name, base_distance in TRAJECTORY_CONFIGS:
        movement_distance = base_distance * total_movement_distance_factor

        w2cs, _ = generate_camera_trajectory(
            trajectory_type=traj_name,
            initial_w2c=initial_w2c,
            initial_intrinsics=initial_intrinsics,
            num_frames=num_frames,
            movement_distance=movement_distance,
            camera_rotation=camera_rotation,
            center_depth=center_depth,
        )

        w2cs = np.asarray(w2cs, dtype=np.float32)
        if w2cs.shape[0] == 1:
            w2cs = np.squeeze(w2cs, axis=0)
        assert w2cs.ndim == 3 and w2cs.shape[-2:] == (4, 4), \
            f"{traj_name} w2cs must have shape (T,4,4), got {w2cs.shape}"
            
        trajs = export_trajectories_to_list(
            [w2cs],
            initial_intrinsics,
            assume_c2w=False  # Source trajectories are world-to-camera.
        )
        trajectory_list.append(trajs)

    return trajectory_list


def standardize_quaternion_np(quaternions: np.ndarray) -> np.ndarray:
    quaternions = np.asarray(quaternions)
    mask = quaternions[..., 0:1] < 0
    return np.where(mask, -quaternions, quaternions)


def _sqrt_positive_part_np(x: np.ndarray) -> np.ndarray:
    """
    ret[i] = sqrt(max(x[i], 0))
    """
    x = np.asarray(x)
    ret = np.zeros_like(x)
    positive_mask = x > 0
    ret[positive_mask] = np.sqrt(x[positive_mask])
    return ret


def matrix_to_quaternion_np(matrix: np.ndarray) -> np.ndarray:
    """

        matrix: shape (..., 3, 3)

        quaternions: shape (..., 4)
    """
    matrix = np.asarray(matrix)
    if matrix.shape[-2:] != (3, 3):
        raise ValueError(f"Invalid rotation matrix shape {matrix.shape}.")

    batch_dim = matrix.shape[:-2]

    flat = matrix.reshape(batch_dim + (9,))
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = np.moveaxis(
        flat, -1, 0
    )

    q_abs = _sqrt_positive_part_np(
        np.stack(
            [
                1.0 + m00 + m11 + m22,
                1.0 + m00 - m11 - m22,
                1.0 - m00 + m11 - m22,
                1.0 - m00 - m11 + m22,
            ],
            axis=-1,  # (..., 4)
        )
    )  # shape (...,4)

    quat_by_rijk = np.stack(
        [
            np.stack(
                [q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01],
                axis=-1,
            ),
            np.stack(
                [m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20],
                axis=-1,
            ),
            np.stack(
                [m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21],
                axis=-1,
            ),
            np.stack(
                [m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2],
                axis=-1,
            ),
        ],
        axis=-2,  # shape (..., 4, 4)
    )

    flr = np.array(0.1, dtype=q_abs.dtype)

    denom = 2.0 * np.maximum(q_abs[..., None], flr)  # shape (...,4,1)
    quat_candidates = quat_by_rijk / denom  # shape (...,4,4)

    indices = np.argmax(q_abs, axis=-1)  # shape batch_dim

    flat_candidates = quat_candidates.reshape((-1, 4, 4))
    flat_indices = indices.reshape(-1)

    out_list = []
    for row, idx in enumerate(flat_indices):
        out_list.append(flat_candidates[row, idx, :])  # (4,)
    out = np.stack(out_list, axis=0)  # shape (prod(batch_dim),4)

    out = out.reshape(batch_dim + (4,))

    out = standardize_quaternion_np(out)
    return out

def quaternion_to_matrix_np(quaternions: np.ndarray) -> np.ndarray:
    """
    Convert rotations given as quaternions to rotation matrices.
    Args:
        quaternions: quaternions with real part first,
            as array of shape (..., 4).
    Returns:
        Rotation matrices as array of shape (..., 3, 3).
    """
    r, i, j, k = np.moveaxis(quaternions, -1, 0)

    # two_s: (...,)
    two_s = 2.0 / np.sum(quaternions * quaternions, axis=-1)

    o = np.stack(
        [
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ],
        axis=-1,
    )

    return o.reshape(quaternions.shape[:-1] + (3, 3))


def convert_camera_trajs_to_opengl(camera_trajs):
    S = np.diag([1.0, 1.0, -1.0]).astype(np.float32)

    new_all = []
    for traj in camera_trajs:
        new_traj = []
        for frame in traj:
            pos = np.array(frame["position"], dtype=np.float32)   # [x, y, z]
            q   = np.array(frame["quaternion"], dtype=np.float32) # [w, x, y, z]

            pos_gl = (S @ pos).tolist()

            R = quaternion_to_matrix_np(q)
            R_gl = S @ R @ S
            q_gl = matrix_to_quaternion_np(R_gl).tolist()

            new_frame = {
                "position": pos_gl,
                "quaternion": q_gl,
                "fx": frame["fx"],
                "fy": frame["fy"],
                "cx": frame["cx"],
                "cy": frame["cy"],
            }
            new_traj.append(new_frame)

        new_all.append(new_traj)

    return new_all
