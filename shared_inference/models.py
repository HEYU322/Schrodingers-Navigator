"""GLEE and FlashWorld adapters for shared inference services."""
from dataclasses import fields
import numpy as np

from .protocol import RequestIdentity, request_rng
from .transport import RPCClient


class GLEEClient:
    def __init__(self, endpoint, device="cpu", visualize=False):
        self.rpc, self.device, self.visualize = RPCClient(endpoint), device, visualize

    def perceive(self, image, confidence_threshold=.25, area_threshold=2500):
        result = self.rpc.call(dict(rgb=image, visualize=self.visualize,
            confidence_threshold=confidence_threshold, area_threshold=area_threshold))
        classes, masks, confidences, visualization = result
        if hasattr(confidences, "to"):
            confidences = confidences.to(self.device)
        return classes, masks, confidences, [image] if visualization is None else visualization


class GLEEHandler:
    def __init__(self, model):
        self.model = model

    def __call__(self, request):
        rgb = request["rgb"]
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ValueError("GLEE input must be uint8 HxWx3")
        self.model.visualize = bool(request["visualize"])
        result = self.model.perceive(rgb, confidence_threshold=request["confidence_threshold"],
                                    area_threshold=request["area_threshold"])
        return result if self.model.visualize else (*result[:3], None)


class FlashWorldClient:
    def __init__(self, endpoint):
        self.rpc = RPCClient(endpoint)

    def generate_trajectory(self, *, identity, **arguments):
        from pathlib import Path
        arguments = dict(arguments)
        if arguments.get("video_path") is not None:
            arguments["video_path"] = str(Path(arguments["video_path"]).expanduser().resolve())
        output = self.rpc.call(dict(identity=identity.metadata(), arguments=arguments),
                               request_id=identity.request_id)
        from dream_utils.flashworld import FlashworldTrajectoryOutput
        return FlashworldTrajectoryOutput(**output)


class FlashWorldHandler:
    def __init__(self, model, device):
        self.model, self.device = model, device

    def __call__(self, request):
        identity = RequestIdentity.validate(request["identity"])
        with request_rng(identity.seed, self.device):
            output = self.model.generate_trajectory(**request["arguments"])
        return {field.name: getattr(output, field.name) for field in fields(output)}


def create_model(endpoint):
    import torch
    device = endpoint["device"]
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
    if endpoint["kind"] == "glee":
        from .protocol import seed_episode
        seed_episode(0, "model-initialization", "v5")
        from cv_utils.image_percevior import GLEE_Percevior
        return GLEEHandler(GLEE_Percevior(device=device, visualize=False))
    from dream_utils.flashworld import Flashworld
    with request_rng(0, device):
        model = Flashworld(device=device)
    return FlashWorldHandler(model, device)
