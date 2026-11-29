#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
from PIL import Image

from dream_utils.debug import dream_debug_print


def estimate_scale_from_depth(depth_real, depth_gs,
                              min_d=0.1, max_d=10.0):
    depth_real = np.asarray(depth_real, dtype=np.float64)
    depth_gs   = np.asarray(depth_gs,   dtype=np.float64)

    mask = (depth_real > min_d) & (depth_real < max_d) & (depth_gs > 1e-4)
    valid = int(mask.sum())
    if valid < 100:
        raise ValueError(f"Too few valid depth-alignment pixels: {valid}")

    dr = depth_real[mask]
    dg = depth_gs[mask]

    ratios  = dr / dg
    s_median = float(np.median(ratios))
    s_ls     = float((dr * dg).sum() / (dg ** 2).sum())
    return s_median, s_ls


def scale_normal_gs(gs_dict, s: float):
    """
      - x, y, z
      - scale_0, scale_1, scale_2
    """
    gs_scaled = dict(gs_dict)

    for key in ["x", "y", "z"]:
        gs_scaled[key] = gs_scaled[key] * s
    for key in ["scale_0", "scale_1", "scale_2"]:
        gs_scaled[key] = gs_scaled[key] + np.log(s)

    return gs_scaled


def resize_depth(depth_real: np.ndarray, depth_gs: np.ndarray) -> np.ndarray:
    if depth_real.ndim == 3:
        depth_real = depth_real.squeeze()
    if depth_real.ndim != 2:
        raise ValueError(f"Unexpected depth_real shape: {depth_real.shape}")
    h, w = depth_real.shape
    image_height, image_width = depth_gs.shape

    if image_height / h > image_width / w:
        scale = image_height / h
    else:
        scale = image_width / w

    new_h = int(image_height / scale)
    new_w = int(image_width / scale)

    top  = (h - new_h) // 2
    left = (w - new_w) // 2
    bottom = top + new_h
    right  = left + new_w
    cropped = depth_real[top:bottom, left:right]

    pil_img = Image.fromarray(cropped.astype('float32'), mode='F')
    pil_img = pil_img.resize((image_width, image_height), resample=Image.NEAREST)
    depth_real_resized = np.array(pil_img, dtype=np.float32)

    return depth_real_resized


def scale_process(gs, depth_real, depth_gs, return_scale=False):

    depth_real = resize_depth(depth_real, depth_gs)
    dream_debug_print(f"[scale] resized real depth shape: {depth_real.shape}")
    
    s, s_ls = estimate_scale_from_depth(
        depth_real=depth_real,
        depth_gs=depth_gs,
        min_d=0.1,
        max_d=5.0,
    )
    dream_debug_print(f"[scale] estimated scale s = {s:.6f}, s_ls = {s_ls:.6f}")

    gs_scaled = scale_normal_gs(gs, s)
    
    return (gs_scaled, s) if return_scale else gs_scaled
