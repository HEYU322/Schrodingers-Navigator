"""CPU walkable distances without unused nearest-point indices.

Caller contract is a >= .25 boolean mask, never nearest-point indices. cdist
inputs, float32 operations, original chunk geometry and cross-chunk minimum
are unchanged. This module does not replace the shared Gaussian helper.
"""
import numpy as np
import torch
from dream_utils.gaussian import gs_distance_torch, _CDIST_MAX_OUTPUT_BYTES


def _nearest_values(pointsA, pointsB):
    """Compute nearest distances without allocating unused nearest-point indices."""
    num_a, num_b = pointsA.shape[0], pointsB.shape[0]
    dense_bytes = num_a * num_b * pointsA.element_size()
    axis = 0 if num_a >= num_b else 1
    smaller = num_b if axis == 0 else num_a
    chunk_size = max(1, _CDIST_MAX_OUTPUT_BYTES // (max(1, smaller) * pointsA.element_size()))
    if dense_bytes <= _CDIST_MAX_OUTPUT_BYTES:
        return torch.cdist(pointsA, pointsB).amin(dim=1)
    compute_mode = "use_mm_for_euclid_dist" if max(num_a, num_b) > 25 else "donot_use_mm_for_euclid_dist"
    if axis == 0:
        distances = pointsA.new_empty(num_a)
        for start in range(0, num_a, chunk_size):
            distances[start:start + chunk_size] = torch.cdist(
                pointsA[start:start + chunk_size], pointsB, compute_mode=compute_mode
            ).amin(dim=1)
    else:
        distances = pointsA.new_full((num_a,), float("inf"))
        for start in range(0, num_b, chunk_size):
            chunk_min = torch.cdist(
                pointsA, pointsB[start:start + chunk_size], compute_mode=compute_mode
            ).amin(dim=1)
            distances = torch.minimum(distances, chunk_min)
    return distances


def walkable_distance(gsA, gsB, device='cpu'):
    """Preserve the shared distance helper's conversions and empty-input behavior."""
    if (str(device) != 'cpu' or not isinstance(gsA, np.ndarray) or not isinstance(gsB, np.ndarray)
            or gsA.ndim != 2 or gsB.ndim != 2 or len(gsA) == 0 or len(gsB) == 0):
        return gs_distance_torch(gsA, gsB, device=device)
    pointsA = torch.tensor(gsA[:, :3], device=device, dtype=torch.float32)
    pointsB = torch.tensor(gsB[:, :3], device=device, dtype=torch.float32)
    return _nearest_values(pointsA, pointsB)
