"""Bound pairwise materialization without splitting the float32 K reduction.

The fixed implementation is deterministic and always enabled.
MAX_PAIRS is frozen at 5,242,880; the complete K reduction is preserved.
"""
MAX_PAIRS = 5 * 1024 * 1024


def row_chunk_size(n, k, max_pairs):
    if max_pairs <= 0:
        raise ValueError("max_pairs must be positive")
    return max(1, min(n, max_pairs // max(k, 1)))


def exploration_counts(nav_xyz, free_xyz, r_vis):
    import torch

    n, k = nav_xyz.shape[0], free_xyz.shape[0]
    rows = row_chunk_size(n, k, MAX_PAIRS)
    counts = torch.empty((n,), dtype=torch.float32, device=nav_xyz.device)
    for start in range(0, n, rows):
        stop = min(start + rows, n)
        diff = nav_xyz[start:stop].unsqueeze(1) - free_xyz.unsqueeze(0)
        dist2 = (diff ** 2).sum(dim=-1)
        counts[start:stop] = (dist2 <= (r_vis ** 2)).float().sum(dim=1)
        # Release the previous block before allocating the next one. No cache
        # eviction: the allocator may reuse these bounded buffers normally.
        del diff, dist2
    return counts
