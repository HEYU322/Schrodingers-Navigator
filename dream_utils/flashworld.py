from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import sys
import types

import numpy as np
from PIL import Image
import torch

from dream_utils.process_gs import process_scene_params_to_simplified_gs


@dataclass
class FlashworldTrajectoryOutput:
    simplified_gs: np.ndarray
    rgbs: np.ndarray
    cams: np.ndarray
    video_path: str | None = None
    depths: np.ndarray | None = None
    alignment_scale: float | None = None
    coordinate_scale: float | None = None


_FLASHWORLD_APP = None
_FLASHWORLD_UTILS = None


def _ensure_flashworld_torch_compat() -> None:
    """
    FlashWorld depends on a newer diffusers stack than the one supported by the
    navigation environment's pinned torch version. The actual inference path in
    this repo does not use XPU or device mesh parallelism, so we provide a
    minimal shim for diffusers probes and torch RNG seeding after lazy loading.
    """

    if not hasattr(torch, "xpu"):
        torch.xpu = types.SimpleNamespace()

    xpu_defaults = {
        "empty_cache": lambda *args, **kwargs: None,
        "device_count": lambda *args, **kwargs: 0,
        "manual_seed": lambda *args, **kwargs: None,
        # torch.manual_seed probes XPU once the lazy FlashWorld shim exists.
        "_is_in_bad_fork": lambda: False,
        "manual_seed_all": lambda *args, **kwargs: None,
        "is_available": lambda *args, **kwargs: False,
        "reset_peak_memory_stats": lambda *args, **kwargs: None,
        "max_memory_allocated": lambda *args, **kwargs: 0,
        "synchronize": lambda *args, **kwargs: None,
    }
    for attr_name, fallback in xpu_defaults.items():
        if not hasattr(torch.xpu, attr_name):
            setattr(torch.xpu, attr_name, fallback)

    dist = getattr(torch, "distributed", None)
    if dist is not None and not hasattr(dist, "device_mesh"):
        class _DummyDeviceMesh:
            def _flatten(self):
                return self

            def __getitem__(self, key):
                raise NotImplementedError("Device mesh sharding is unavailable in this torch build.")

            def get_local_rank(self):
                return 0

        dist.device_mesh = types.SimpleNamespace(DeviceMesh=_DummyDeviceMesh)


def _resolve_flashworld_checkpoint(repo_root: Path, ckpt_path: str | Path | None) -> Path:
    ckpt_path = ckpt_path or os.getenv("FLASHWORLD_CHECKPOINT_PATH")
    if ckpt_path is not None:
        resolved = Path(ckpt_path).expanduser()
        if not resolved.exists():
            raise FileNotFoundError(f"FlashWorld checkpoint not found: {resolved}")
        return resolved

    local_ckpt = repo_root / "ckpt" / "FlashWorld" / "model.ckpt"
    if local_ckpt.exists():
        return local_ckpt

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise FileNotFoundError(
            f"FlashWorld checkpoint not found: {local_ckpt}. "
            "Install huggingface_hub or place model.ckpt under ckpt/FlashWorld/."
        ) from exc

    downloaded = hf_hub_download(
        repo_id="imlixinyang/FlashWorld",
        filename="model.ckpt",
        local_dir_use_symlinks=False,
    )
    return Path(downloaded)


def _default_flashworld_offload_flags(device: str) -> tuple[bool, bool, bool]:
    parsed = torch.device(device)
    if parsed.type != "cuda" or not torch.cuda.is_available():
        return False, False, False

    device_index = torch.cuda.current_device() if parsed.index is None else parsed.index
    total_memory_gb = torch.cuda.get_device_properties(device_index).total_memory / (1024**3)

    offload_t5 = total_memory_gb < 40
    offload_transformer_during_vae = total_memory_gb < 32
    offload_vae = total_memory_gb < 12
    return offload_t5, offload_vae, offload_transformer_during_vae


def _load_module(module_name: str, module_path: Path, *, is_package: bool = False):
    existing = sys.modules.get(module_name)
    expected_path = (module_path / "__init__.py") if is_package else module_path
    if existing is not None:
        existing_file = getattr(existing, "__file__", None)
        if existing_file is not None and Path(existing_file).resolve() == expected_path.resolve():
            return existing

    if is_package:
        spec = importlib.util.spec_from_file_location(
            module_name,
            expected_path,
            submodule_search_locations=[str(module_path)],
        )
    else:
        spec = importlib.util.spec_from_file_location(module_name, expected_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module {module_name} from {expected_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _load_flashworld_modules():
    global _FLASHWORLD_APP, _FLASHWORLD_UTILS
    if _FLASHWORLD_APP is not None and _FLASHWORLD_UTILS is not None:
        return _FLASHWORLD_APP, _FLASHWORLD_UTILS

    _ensure_flashworld_torch_compat()

    flashworld_root = Path(__file__).resolve().parents[1] / "FlashWorld"
    if not flashworld_root.exists():
        raise FileNotFoundError(f"FlashWorld directory not found: {flashworld_root}")

    if str(flashworld_root) not in sys.path:
        sys.path.insert(0, str(flashworld_root))

    _load_module("models", flashworld_root / "models", is_package=True)
    _load_module("utils", flashworld_root / "utils.py")
    _load_module("quant", flashworld_root / "quant.py")

    _FLASHWORLD_APP = _load_module("embedded_flashworld_app", flashworld_root / "app.py")
    _FLASHWORLD_UTILS = sys.modules["utils"]
    return _FLASHWORLD_APP, _FLASHWORLD_UTILS


class Flashworld:
    def __init__(
        self,
        device: str = "cuda:0",
        ckpt_path: str | Path | None = None,
        offload_t5: bool | None = None,
        offload_vae: bool | None = None,
        offload_transformer_during_vae: bool | None = None,
        video_fps: int = 15,
    ):
        app_module, utils_module = _load_flashworld_modules()

        repo_root = Path(__file__).resolve().parents[1]
        ckpt_path = _resolve_flashworld_checkpoint(repo_root, ckpt_path)

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("FlashWorld embedded inference requires CUDA, but no GPU is available.")
        self.device = torch.device(device)

        auto_offload_t5, auto_offload_vae, auto_offload_transformer = _default_flashworld_offload_flags(device)
        if offload_t5 is None:
            offload_t5 = auto_offload_t5
        if offload_vae is None:
            offload_vae = auto_offload_vae
        if offload_transformer_during_vae is None:
            offload_transformer_during_vae = auto_offload_transformer

        self.video_fps = int(video_fps)
        self._utils = utils_module
        self._generation_system = app_module.GenerationSystem(
            ckpt_path=str(ckpt_path),
            device=self.device,
            offload_t5=offload_t5,
            offload_vae=offload_vae,
            offload_transformer_during_vae=offload_transformer_during_vae,
        )

    @staticmethod
    def _prepare_image_tensor(
        image: np.ndarray | None,
        cameras: list[dict],
        image_height: int,
        image_width: int,
    ):
        cameras = [dict(cam) for cam in cameras]
        if image is None:
            return None, cameras

        image_np = np.asarray(image)
        if image_np.dtype != np.uint8:
            if image_np.max() <= 1.0:
                image_np = np.clip(image_np, 0.0, 1.0) * 255.0
            image_np = np.clip(image_np, 0.0, 255.0).astype(np.uint8)

        pil_image = Image.fromarray(image_np).convert("RGB")
        w, h = pil_image.size

        scale = max(image_height / h, image_width / w)
        new_h = int(image_height / scale)
        new_w = int(image_width / scale)

        left = (w - new_w) // 2
        top = (h - new_h) // 2
        pil_image = pil_image.crop(
            (left, top, left + new_w, top + new_h)
        ).resize((image_width, image_height))

        for cam in cameras:
            cam["fx"] = cam["fx"] * scale
            cam["fy"] = cam["fy"] * scale
            cam["cx"] = (cam["cx"] - left) * scale
            cam["cy"] = (cam["cy"] - top) * scale

        image_tensor = (
            torch.from_numpy(np.array(pil_image))
            .float()
            .permute(2, 0, 1)
            / 255.0
            * 2
            - 1
        )
        return image_tensor, cameras

    @staticmethod
    def _stack_cameras(cameras: list[dict], image_width: int, image_height: int) -> torch.Tensor:
        camera_tensors = [
            np.array(
                [
                    cam["quaternion"][0],
                    cam["quaternion"][1],
                    cam["quaternion"][2],
                    cam["quaternion"][3],
                    cam["position"][0],
                    cam["position"][1],
                    cam["position"][2],
                    cam["fx"] / image_width,
                    cam["fy"] / image_height,
                    cam["cx"] / image_width,
                    cam["cy"] / image_height,
                ],
                dtype=np.float32,
            )
            for cam in cameras
        ]
        return torch.from_numpy(np.stack(camera_tensors, axis=0))

    def _sample_generation_cameras(self, cameras_tensor: torch.Tensor, n_frame: int) -> torch.Tensor:
        cameras_tensor = cameras_tensor.to(self.device)
        if cameras_tensor.shape[0] == n_frame:
            return cameras_tensor

        sample_t = torch.linspace(0, 1, n_frame, device=self.device)
        return self._utils.sample_from_dense_cameras(cameras_tensor, sample_t)

    def _build_render_cameras(
        self,
        cameras_tensor: torch.Tensor,
        n_frame: int,
    ):
        cameras_batched = cameras_tensor.unsqueeze(0)
        _, ref_w2c, t_norm = self._utils.normalize_cameras(
            cameras_batched,
            return_meta=True,
            n_frame=None,
        )

        render_count = max((n_frame - 1) * self.video_fps + 1, 1)
        if render_count == 1:
            render_t = torch.tensor([0.0], device=self.device)
        else:
            mid_idx = render_count // 2
            render_t = torch.tensor(
                [0.0, mid_idx / float(render_count - 1), 1.0],
                dtype=torch.float32,
                device=self.device,
            )

        sampled_cameras = self._utils.sample_from_dense_cameras(cameras_tensor, render_t).unsqueeze(0)
        render_cameras = self._utils.normalize_cameras(
            sampled_cameras,
            ref_w2c=ref_w2c,
            T_norm=t_norm,
            n_frame=None,
        )
        # The sampled first pose is the reference pose, so its exact relative
        # transform is identity. float32 inverse(R,t) @ (R,t) can nevertheless
        # leave translation cancellation error, amplified by a short T_norm.
        # Preserve the established output unless this roundoff would violate
        # the consumer contract. Correct BEFORE rendering RGB/depth together.
        first = render_cameras[0, 0, :7]
        identity = first.new_tensor([1., 0., 0., 0., 0., 0., 0.])
        residual = first.clone()
        residual[0] = first[0].abs() - 1.
        limit = 1e-5 * (1 - 4 * torch.finfo(torch.float32).eps)
        if not bool(torch.isfinite(first).all()):
            raise ValueError("nonfinite first render camera")
        if bool((residual.abs() > limit).any()):
            reference = cameras_tensor[0, :7].double()
            sampled = sampled_cameras[0, 0, :7].double()
            q_ref = torch.nn.functional.normalize(reference[:4], dim=0)
            q_sample = torch.nn.functional.normalize(sampled[:4], dim=0)
            same_rotation = torch.minimum((q_ref-q_sample).abs().max(),
                                          (q_ref+q_sample).abs().max()) <= 2e-7
            if not (torch.equal(reference[4:], sampled[4:]) and bool(same_rotation)):
                raise ValueError("first render input differs from reference camera")
            # Bound cancellation by float32 arithmetic at the input world
            # coordinate scale; do not admit arbitrary noncanonical outputs.
            eps = torch.finfo(torch.float32).eps
            bound = 64 * eps * max(1., float(reference[4:].abs().max())) / (float(t_norm) + 1e-2)
            if not (bool((residual[:4].abs() <= 64 * eps).all())
                    and bool((residual[4:].abs() <= bound).all())):
                raise ValueError("first render camera residual exceeds float32 roundoff bound")
            print("CANONICAL_CAMERA_ROUNDOFF_REPAIR "
                  f"before={first.detach().cpu().tolist()} translation_bound={bound:.9g}",
                  flush=True)
            render_cameras[0, 0, :7] = identity
        return render_cameras, t_norm

    @torch.no_grad()
    def generate_trajectory(
        self,
        cameras: list[dict],
        image: np.ndarray | None,
        depth_real: np.ndarray,
        text_prompt: str = "",
        resolution: tuple[int, int, int] = (24, 480, 704),
        image_index: int = 0,
        video_path: str | Path | None = None,
    ) -> FlashworldTrajectoryOutput:
        video_path_str = None
        if video_path is not None:
            video_path = Path(video_path)
            video_path.parent.mkdir(parents=True, exist_ok=True)
            video_path_str = str(video_path)

        n_frame, image_height, image_width = resolution
        image_tensor, cameras = self._prepare_image_tensor(
            image,
            cameras,
            image_height,
            image_width,
        )
        cameras_tensor = self._stack_cameras(cameras, image_width, image_height)
        dense_cameras = self._sample_generation_cameras(cameras_tensor, n_frame)

        scene_params, _, t_norm = self._generation_system.generate(
            dense_cameras,
            n_frame,
            image_tensor,
            text_prompt,
            image_index,
            image_height,
            image_width,
            video_path=video_path_str,
            video_fps=self.video_fps,
        )

        render_cameras, render_t_norm = self._build_render_cameras(dense_cameras, n_frame)
        rgb_pred, depth_pred = self._generation_system.recon_decoder.render(
            scene_params.unsqueeze(0).unbind(0),
            render_cameras,
            image_height,
            image_width,
            bg_mode="white",
        )

        rgb_np = (
            rgb_pred[0].clamp(-1, 1).add(1).div(2).permute(0, 2, 3, 1).detach().cpu().numpy()
            * 255.0
        ).astype(np.uint8)
        cams_np = render_cameras[0].detach().cpu().numpy().astype(np.float32)
        depths_np = depth_pred[0, :, 0].detach().cpu().numpy().astype(np.float32)
        depth0_np = depths_np[0]
        scene_params_cpu = scene_params.detach().cpu()

        coordinate_norm = t_norm if t_norm is not None else render_t_norm
        simplified_gs, alignment_scale = process_scene_params_to_simplified_gs(
            scene_params=scene_params_cpu,
            depth_real=depth_real,
            depth_gs=depth0_np,
            t_norm=coordinate_norm,
            return_scale=True,
        )

        # GS xyz already received both factors. Match camera translations and
        # same-view rendered depths to that coordinate system for semantic projection.
        coordinate_scale = alignment_scale
        if coordinate_norm is not None:
            coordinate_scale *= float(torch.as_tensor(coordinate_norm).detach().cpu().item())
        cams_np[:, 4:7] *= coordinate_scale
        depths_np *= coordinate_scale

        return FlashworldTrajectoryOutput(
            simplified_gs=simplified_gs,
            rgbs=rgb_np,
            cams=cams_np,
            video_path=video_path_str,
            depths=depths_np,
            alignment_scale=float(alignment_scale),
            coordinate_scale=float(coordinate_scale),
        )
