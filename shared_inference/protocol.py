"""Versioned identities and deterministic RNG entry points; no navigation state."""
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
import hashlib
import json
import random
import threading
import uuid

import numpy as np

# Keep the historical seed domain: renaming it changes the evaluation RNG.
SEED_VERSION = "task14-seed-v1"
TRAJECTORY_IDS = ("L", "R", "U")
_rng_lock = threading.RLock()


class InferenceError(RuntimeError):
    pass


class InferenceTimeout(InferenceError):
    pass


def stable_seed(*parts):
    data = json.dumps(parts, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return int.from_bytes(hashlib.sha256(data.encode("utf-8")).digest()[:8], "big") % (2**63)


def episode_seed(global_eval_seed, scene_id, episode_id):
    return stable_seed(SEED_VERSION, int(global_eval_seed), str(scene_id), str(episode_id))


@dataclass(frozen=True)
class RequestIdentity:
    global_eval_seed: int
    scene_id: str
    episode_id: str
    imagination_index: int
    trajectory_id: str
    request_id: str

    def __post_init__(self):
        if self.trajectory_id not in TRAJECTORY_IDS or self.imagination_index < 0:
            raise ValueError("Invalid trajectory identity")
        if not self.scene_id or not self.episode_id:
            raise ValueError("Scene and episode identity are required")
        if len(self.request_id) != 32 or any(c not in "0123456789abcdef" for c in self.request_id):
            raise ValueError("request_id must be a UUID hex string")

    @property
    def seed(self):
        return stable_seed(SEED_VERSION, episode_seed(self.global_eval_seed, self.scene_id,
                                                     self.episode_id),
                           self.imagination_index, self.trajectory_id)

    def metadata(self):
        return {**asdict(self), "seed_protocol": SEED_VERSION, "request_seed": self.seed}

    @classmethod
    def create(cls, global_eval_seed, scene_id, episode_id, imagination_index, trajectory_id):
        return cls(int(global_eval_seed), str(scene_id), str(episode_id), int(imagination_index),
                   trajectory_id, uuid.uuid5(uuid.NAMESPACE_URL, json.dumps(
                       [SEED_VERSION, int(global_eval_seed), str(scene_id), str(episode_id),
                        int(imagination_index), trajectory_id], separators=(",", ":"))).hex)

    @classmethod
    def validate(cls, metadata):
        obj = cls(**{k: metadata[k] for k in cls.__dataclass_fields__})
        if metadata["seed_protocol"] != SEED_VERSION or metadata["request_seed"] != obj.seed:
            raise ValueError("Seed protocol/seed mismatch")
        return obj


@contextmanager
def request_rng(seed, device="cpu"):
    """Serialize save/seed/restore, including exceptions; touch only the bound GPU.

    manual_seed() would seed *all* CUDA devices. Seed CPU and the selected CUDA
    generator explicitly instead. CUDA kernels on other devices are prohibited.
    """
    import torch
    device = torch.device(device)
    devices = [] if device.type != "cuda" else [device.index if device.index is not None
                                               else torch.cuda.current_device()]
    with _rng_lock:
        py_state, np_state = random.getstate(), np.random.get_state()
        try:
            device_context = torch.cuda.device(devices[0]) if devices else nullcontext()
            with torch.random.fork_rng(devices=devices), device_context:
                random.seed(seed)
                np.random.seed(seed % 2**32)
                torch.random.default_generator.manual_seed(seed)
                for index in devices:
                    torch.cuda.default_generators[index].manual_seed(seed)
                yield
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)


def seed_episode(global_eval_seed, scene_id, episode_id):
    import torch
    seed = episode_seed(global_eval_seed, scene_id, episode_id)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    return seed
