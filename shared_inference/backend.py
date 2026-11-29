"""Local models or clients of coordinator-owned persistent model services."""
import os


def uses_request_rng():
    return os.environ.get("NAV_REQUEST_LOCAL_RNG", "0") == "1"


def make_glee(*, device, visualize):
    if os.environ.get("NAV_MODEL_BACKEND", "local") == "shared":
        from .config import load_config
        from .router import GLEERouter
        return GLEERouter(load_config(), device=device, visualize=visualize)
    from cv_utils.image_percevior import GLEE_Percevior
    return GLEE_Percevior(device=device, visualize=visualize)


class SeededLocalFlashWorld:
    def __init__(self, model, device):
        self.model, self.device = model, device

    def generate_trajectory(self, *, identity, **arguments):
        from .protocol import request_rng
        with request_rng(identity.seed, self.device):
            return self.model.generate_trajectory(**arguments)

    def generate_trajectories(self, requests):
        return [self.generate_trajectory(**request) for request in requests]


def make_flashworld(device):
    if os.environ.get("NAV_MODEL_BACKEND", "local") == "shared":
        from .config import load_config
        from .router import FlashWorldRouter
        return FlashWorldRouter(load_config())
    from dream_utils.flashworld import Flashworld
    if not uses_request_rng():
        return Flashworld(device=device)
    from .protocol import request_rng
    with request_rng(0, device):
        model = Flashworld(device=device)
    return SeededLocalFlashWorld(model, device)
