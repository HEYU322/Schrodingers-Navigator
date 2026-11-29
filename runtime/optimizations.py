"""Plan-local clearance reuse and CPU deployment resource policy."""

import os
from pathlib import Path

THREAD_ENV = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def map_token(mapper):
    names = ("map_epoch", "map_version", "navigable_version", "obstacle_version")
    values = tuple(getattr(mapper, n, None) for n in names)
    return values if all(type(v) is int for v in values) else None


class PlanWalkable:
    """Reuse within one plan only; fail closed if map versions change."""
    def __init__(self, agent):
        self.mapper = agent.mapper
        self.token = map_token(self.mapper)
        self.reuse = self.token is not None
        self.inputs = (self.mapper.navigable_gs, self.mapper.obstacle_gs)

    def validate(self):
        if self.reuse and (map_token(self.mapper) != self.token
                           or self.mapper.navigable_gs is not self.inputs[0]
                           or self.mapper.obstacle_gs is not self.inputs[1]):
            raise RuntimeError("Map changed within make_plan; discard this plan")

    def get_mask(self):
        self.validate()
        mask = validate_walkable(self.mapper.get_walkable_mask(), self.mapper.navigable_gs)
        self.validate()
        return mask


def validate_walkable(mask, navigable):
    import numpy as np

    if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_:
        raise ValueError("walkable_mask must be a bool ndarray")
    n = 0 if navigable is None else len(navigable)
    if mask.shape != (n,):
        raise ValueError(f"walkable_mask must have shape ({n},)")
    view = mask.view()
    view.flags.writeable = False
    return view


def parse_cpuset(value):
    result = set()
    for part in value.split(","):
        pair = part.split("-")
        if len(pair) > 2 or not all(s.isdigit() for s in pair):
            raise ValueError("Invalid CPU set: " + value)
        lo = int(pair[0])
        hi = int(pair[-1])
        if hi < lo:
            raise ValueError("Reversed CPU range: " + part)
        result.update(range(lo, hi + 1))
    if not result:
        raise ValueError("Empty CPU set")
    return result


def configure_threads():
    """Choose a consistent thread pool before numerical imports, honoring external settings."""
    value = os.environ.get("NAV_TORCH_THREADS", os.environ.get("OMP_NUM_THREADS", "8"))
    threads = int(value)
    if threads < 1:
        raise ValueError("NAV_TORCH_THREADS must be positive")
    for key in THREAD_ENV:
        os.environ.setdefault(key, str(threads))
    os.environ["NAV_TORCH_THREADS"] = str(threads)
    return threads


def visible_numa_cpus(visible):
    """First NUMA node with >=8 visible CPUs; keep its full visible set."""
    nodes = Path("/sys/devices/system/node").glob("node[0-9]*")
    for node in sorted(nodes, key=lambda p: int(p.name[4:])):
        try:
            selected = parse_cpuset((node / "cpulist").read_text().strip()) & visible
        except (OSError, ValueError):
            continue
        if len(selected) >= 8:
            return selected
    return None


def runtime_settings():
    import sys
    torch = sys.modules.get("torch")
    return dict(
        policy="cpu-pools-8-single-worker-visible-numa",
        settings={k: os.environ.get(k, "")
                  for k in (*THREAD_ENV, "NAV_TORCH_THREADS", "NAV_WORKER_CPUSET")},
        torch_threads=torch.get_num_threads() if torch is not None else None,
        affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
    )


def apply_runtime(role="worker"):
    """Initialize before numerical/model imports; services keep their CPU quota."""
    threads = configure_threads()
    affinity_policy = "inherited"
    visible = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    value = os.environ.get("NAV_WORKER_CPUSET")
    if role == "worker" and value is not None:
        selected = parse_cpuset(value)
        if visible is None or not hasattr(os, "sched_setaffinity"):
            raise ValueError("Explicit NAV_WORKER_CPUSET requires CPU affinity support")
        if not selected <= visible:
            raise ValueError("CPU set exceeds visible CPUs")
        os.sched_setaffinity(0, selected)
        affinity_policy = "explicit-worker-cpuset"
    elif (role == "worker" and visible is not None and hasattr(os, "sched_setaffinity")
          and os.environ.get("NAV_WORKER_COUNT", "1") == "1"
          and os.environ.get("NAV_MODEL_BACKEND", "local") == "local"):
        selected = visible_numa_cpus(visible)
        if selected is not None:
            try:
                os.sched_setaffinity(0, selected)
                affinity_policy = "first-visible-numa-node"
            except OSError:
                affinity_policy = "inherited-affinity-unavailable"
    import torch
    torch.set_num_threads(threads)
    result = runtime_settings()
    if result["torch_threads"] != threads:
        raise RuntimeError("Torch thread count differs from CPU resource policy")
    result.update(role=role, affinity_policy=affinity_policy)
    return result
