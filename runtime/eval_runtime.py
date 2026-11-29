"""Portable resources and strict manifest identities; no model imports or downloads."""
from contextlib import contextmanager
import importlib.util
import json
import os
import re
import shlex
from pathlib import Path

from runtime.episode_io import ResumeError

ROOT = Path(__file__).resolve().parents[1]


def load_repo_dotenv():
    """Load optional .env assignments without running shell commands.

    Existing exported variables win. Values may reference earlier .env entries
    (e.g. HABITAT_SCENES_DIR="$NAV_DATA_ROOT/scenes").
    """
    path = ROOT / ".env"
    if not path.is_file():
        return
    for number, source in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = source.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        name, separator, raw_value = line.partition("=")
        name = name.strip()
        if not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError(f".env:{number}: expected NAME=value")
        try:
            words = shlex.split(raw_value, posix=True)
        except ValueError as exc:
            raise ValueError(f".env:{number}: malformed quoted value") from exc
        if len(words) > 1 and not words[1].startswith("#"):
            raise ValueError(f".env:{number}: quote values containing spaces")
        if name not in os.environ:
            os.environ[name] = os.path.expandvars(words[0] if words else "")


def resources():
    """Explicit environment > defaults relative to data/source root.

    Relative environment paths resolve against the invocation directory before
    a worker changes directory. CLI --config remains above HM3D_CONFIG_PATH.
    """
    def path(name, default):
        return str(Path(os.environ.get(name, default)).expanduser().resolve())
    data = path("NAV_DATA_ROOT", ROOT / "data")
    return dict(
        NAV_DATA_ROOT=data,
        HABITAT_SCENES_DIR=path("HABITAT_SCENES_DIR", Path(data) / "scenes"),
        HM3D_DATA_PATH=path("HM3D_DATA_PATH", Path(data) / "habitat_task/objectnav_hm3d_v2/{split}/{split}.json.gz"),
        HM3D_SCENE_DATASET=path("HM3D_SCENE_DATASET", Path(data) / "scenes/hm3d_v0.2/val/hm3d_annotated_basis.scene_dataset_config.json"),
        GLEE_CONFIG_PATH=path("GLEE_CONFIG_PATH", ROOT / "thirdparty/GLEE/configs/SwinL.yaml"),
        GLEE_CHECKPOINT_PATH=path("GLEE_CHECKPOINT_PATH", ROOT / "weights/GLEE_SwinL_Scaleup10m.pth"),
        FLASHWORLD_CHECKPOINT_PATH=path("FLASHWORLD_CHECKPOINT_PATH", ROOT / "ckpt/FlashWorld/model.ckpt"),
        GLEE_CLIP_PATH=os.environ.get("GLEE_CLIP_PATH", "openai/clip-vit-base-patch32"),
        WAN_MODEL_PATH=os.environ.get("WAN_MODEL_PATH", "Wan-AI/Wan2.2-TI2V-5B-Diffusers"),
    )


def prepare_environment(args):
    resolved = resources()
    for name, value in resolved.items():
        if name in ("GLEE_CLIP_PATH", "WAN_MODEL_PATH"):
            if Path(value).expanduser().is_dir():
                value = str(Path(value).expanduser().resolve())
            else:
                continue  # Preserve existing hub defaults; preflight explains pinning.
        os.environ[name] = value
    if Path(args.config).expanduser().is_file():
        args.config = str(Path(args.config).expanduser().resolve())
    return resources()


def scene_key(scene_id, scenes_dir):
    """Canonical identity relative to the actual Habitat scenes directory."""
    root = Path(scenes_dir).expanduser().resolve()
    scene = Path(scene_id)
    # Habitat already joins scenes_dir. Relative paths are resolved from cwd.
    try:
        return scene.resolve().relative_to(root).as_posix()
    except ValueError as exc:
        raise ResumeError("Dataset scene_id escapes HABITAT_SCENES_DIR") from exc


def validate_portable_manifest(manifest):
    if not isinstance(manifest, dict):
        raise ResumeError("Manifest must be an object.")
    if manifest.get("split") != "val":
        raise ResumeError("Portable manifest requires the validation split.")
    episodes = manifest.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ResumeError("Manifest requires nonempty episodes.")
    if type(manifest.get("seed")) is not int or manifest["seed"] < 0:
        raise ResumeError("Manifest seed must be a nonnegative integer.")
    seen = set()
    for index, item in enumerate(episodes):
        if not isinstance(item, dict) or any(not isinstance(item.get(k), str) or not item[k] for k in ("scene_id", "episode_id")):
            raise ResumeError("Manifest identities must be nonempty strings.")
        if type(item.get("global_index")) is not int or item["global_index"] != index:
            raise ResumeError("Manifest global_index must match canonical order.")
        scene = Path(item["scene_id"])
        key = (str(item["episode_id"]), scene.as_posix())
        if (scene.is_absolute() or ".." in scene.parts or scene.as_posix() != item["scene_id"]
                or not scene.parts or "\\" in item["scene_id"] or "\0" in item["scene_id"]):
            raise ResumeError("Manifest scene identities must be canonical relative paths.")
        if not key[0] or key in seen:
            raise ResumeError("Duplicate/empty portable episode identity.")
        seen.add(key)
    # Only fields consumed by evaluation belong to the manifest identity.
    return {key: manifest[key] for key in ("split", "seed", "selection", "episodes") if key in manifest}


def validate_dataset(manifest, resolved):
    validate_portable_manifest(manifest)
    if not Path(resolved["HM3D_DATA_PATH"].format(split=manifest["split"])).is_file():
        raise ResumeError("Missing HM3D_DATA_PATH; obtain the HM3D ObjectNav dataset first.")


def preflight(args, manifest):
    """Read-only CPU checks. Never constructs Habitat Env or downloads models."""
    from runtime.optimizations import configure_threads
    configure_threads()
    resolved = resources()
    validate_dataset(manifest, resolved)
    expected_backend = "shared" if getattr(args, "mode", "independent") == "shared" else "local"
    if os.environ.get("NAV_MODEL_BACKEND", "local") != expected_backend or os.environ.get("NAV_SHARED_CONFIG"):
        raise ResumeError("Backend must match the launcher mode; service configuration is coordinator-owned.")
    if args.output_dir is None:
        raise ResumeError("--output-dir is required; choose an independent run directory.")
    if args.flashworld_device != "cuda:0":
        raise ResumeError("Manifest evaluation requires --flashworld_device cuda:0.")
    missing = []
    for name in ("HM3D_SCENE_DATASET", "GLEE_CONFIG_PATH", "GLEE_CHECKPOINT_PATH", "FLASHWORLD_CHECKPOINT_PATH"):
        if not Path(resolved[name]).is_file():
            missing.append(name)
    for name in ("GLEE_CLIP_PATH", "WAN_MODEL_PATH"):
        marker = "model_index.json" if name == "WAN_MODEL_PATH" else "config.json"
        if not (Path(resolved[name]) / marker).is_file():
            missing.append(name + " (local snapshot required for evaluation)")
    for item in manifest["episodes"]:
        p = Path(resolved["HABITAT_SCENES_DIR"]) / item["scene_id"]
        if not p.is_file():
            missing.append("scene:" + item["scene_id"])
    for name in ("habitat", "habitat_sim", "torch", "open3d", "detectron2", "transformers", "diffusers", "gsplat"):
        if importlib.util.find_spec(name) is None:
            missing.append("dependency:" + name)
    if missing:
        raise ResumeError("Preflight missing resources/dependencies: " + ", ".join(sorted(set(missing))))
    # Validate every identity against Habitat's actual resolved dataset on CPU.
    import habitat
    from runtime.habitat_config import hm3d_config
    config = hm3d_config(path=args.config, stage=manifest["split"], episodes=-1)
    dataset = habitat.make_dataset(config.habitat.dataset.type, config=config.habitat.dataset)
    identities = {(str(e.episode_id), scene_key(e.scene_id, config.habitat.dataset.scenes_dir))
                  for e in dataset.episodes}
    if len(identities) != len(dataset.episodes):
        raise ResumeError("Duplicate identities in the Habitat dataset.")
    if any((item["episode_id"], item["scene_id"]) not in identities for item in manifest["episodes"]):
        raise ResumeError("Manifest episode is absent from the resolved Habitat dataset.")
    return dict(status="CPU_PREFLIGHT_OK", episodes=len(manifest["episodes"]),
                models_loaded=0, content_hashing="Disabled; resources are checked by path and dataset episode identity.")


@contextmanager
def output_lock(directory):
    import fcntl
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (directory / ".run.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ResumeError("Output directory is already locked by another process.") from exc
        yield
