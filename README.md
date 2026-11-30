# Schrödinger's Navigator: Imagining an Ensemble of Futures for Zero-Shot Object Navigation

**Accepted to CoRL 2026**

[**Project Page**](https://heyu322.github.io/Schrodinger-Navigator.github.io/) · [**Paper (arXiv)**](https://arxiv.org/abs/2512.21201) · [**PDF**](https://arxiv.org/pdf/2512.21201.pdf) · [**Video**](https://heyu322.github.io/Schrodinger-Navigator.github.io/static/videos/supp-optimized.mp4) · [**Code**](https://github.com/HEYU322/Schrodingers-Navigator)

<p align="center">
  <a href="https://heyu322.github.io/Schrodinger-Navigator.github.io/"><img src="https://heyu322.github.io/Schrodinger-Navigator.github.io/static/images/teaser.webp" alt="Schrödinger's Navigator paper teaser" width="900"></a>
</p>

## Supplementary Video

[![Watch the supplementary video: HM3D and Unitree Go2 navigation](https://heyu322.github.io/Schrodinger-Navigator.github.io/static/images/supp-poster.jpg)](https://heyu322.github.io/Schrodinger-Navigator.github.io/static/videos/supp-optimized.mp4)

*Click the preview to watch the [supplementary video](https://heyu322.github.io/Schrodinger-Navigator.github.io/static/videos/supp-optimized.mp4), featuring HM3D rollouts and Unitree Go2 demonstrations. The video is also available on the [project page](https://heyu322.github.io/Schrodinger-Navigator.github.io/).*

## Installation

**Requirements:** Linux x86_64 with Conda, Git, GCC/CMake/Ninja, EGL/OpenGL development headers and an NVIDIA CUDA toolkit (`nvcc`). The verified platform was Ubuntu 22.04, Python 3.10, CUDA toolkit 12.4 and RTX 4090 (compute capability 8.9).

From the repository root:

```bash
bash setup/install.sh
conda activate snav-paper
```

The installer creates a **new Conda environment** and builds Habitat-Sim, Detectron2, GLEE CUDA ops and gsplat against the pinned PyTorch stack. The installer detects GPU compute capabilities via `nvidia-smi` once before CUDA extension compilation, including mixed architectures. If no GPU is detectable or the target is different, use an explicit override such as `TORCH_CUDA_ARCH_LIST="8.9" bash setup/install.sh` (replace `8.9` with your target). It does **not** install model weights, HM3D data or configure an API key. The underlying commands were validated in a fresh environment; this consolidated installer still requires its own end-to-end verification. For manual build details or other toolchains, see [ENVIRONMENT.md](ENVIRONMENT.md). **Do not install `FlashWorld/requirements.txt`** alongside the root requirements.

## Models, data and API

Download the required datasets and model weights using the links below, then configure their paths in `.env`:

| Resource | Configuration key |
| --- | --- |
| [HM3D scenes and scene config](https://aihabitat.org/datasets/hm3d/) (`hm3d_annotated_basis.scene_dataset_config.json`) | `NAV_DATA_ROOT`, `HABITAT_SCENES_DIR`, `HM3D_SCENE_DATASET` |
| [HM3D ObjectNav v2 episodes](https://github.com/facebookresearch/habitat-lab/blob/v0.3.1/DATASETS.md) | `HM3D_DATA_PATH` |
| [GLEE Swin-L](https://github.com/FoundationVision/GLEE) | `GLEE_CHECKPOINT_PATH` |
| [CLIP](https://huggingface.co/openai/clip-vit-base-patch32) | `GLEE_CLIP_PATH` |
| [FlashWorld checkpoint](https://huggingface.co/imlixinyang/FlashWorld) | `FLASHWORLD_CHECKPOINT_PATH` |
| [Wan 2.2 TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) | `WAN_MODEL_PATH` |

### Recommended data and checkpoint layout

The following example matches the default **validation-split** paths in [`.env.example`](.env.example). Keep the original HM3D scene and episode archive structure under the indicated roots; the scene folder names and assets depend on the downloaded release.

```text
Schr-dinger-Navigator/
├── data/
│   ├── scenes/
│   │   └── hm3d_v0.2/
│   │       └── val/
│   │           ├── hm3d_annotated_basis.scene_dataset_config.json
│   │           └── <HM3D scene directories and assets>/
│   └── habitat_task/
│       └── objectnav_hm3d_v2/
│           └── val/
│               ├── val.json.gz
│               └── content/                      # if included in the episode archive
│                   └── ...                       # per-scene episode files
├── weights/
│   ├── GLEE_SwinL_Scaleup10m.pth
│   ├── clip-vit-base-patch32/
│   │   ├── config.json
│   │   └── ...                                   # complete CLIP model snapshot
│   └── Wan2.2-TI2V-5B-Diffusers/
│       ├── model_index.json
│       └── ...                                   # complete Wan Diffusers snapshot
├── ckpt/
│   └── FlashWorld/
│       └── model.ckpt
├── thirdparty/
│   └── GLEE/
│       └── configs/
│           └── SwinL.yaml                       # already included in this repository
└── .env                                          # create from .env.example
```

The names `val.json.gz`, `hm3d_annotated_basis.scene_dataset_config.json`, `GLEE_SwinL_Scaleup10m.pth` and `model.ckpt` match the default configuration. If your resources are stored elsewhere, edit the matching paths in `.env`; all commands assume you launch from the repository root.

Model weights and HM3D datasets are **not** shipped or downloaded by `setup/install.sh`. Evaluation expects locally available model snapshots; `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` are enabled by default. Download files using the upstream links above before running the benchmark.
```bash
cp .env.example .env
# Edit .env: model/data paths, NAV_API_BASE_URL, NAV_TEXT_MODEL,
# NAV_VISION_MODEL and a credential (NAV_API_KEY or ignored api.key).
```

The launcher and direct benchmark CLI automatically read the repository-root `.env` on startup; no `source` command is needed. Already-exported environment variables take precedence over `.env`, and explicit CLI options retain their existing priority.

### Deploy Qwen3.6-35B-A3B

For the text planner, panoramic direction selector and target verifier, serve
[Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)
with vLLM in a **separate environment** (example: two GPUs with sufficient VRAM):

```bash
conda create -n snav-qwen python=3.11 -y
conda activate snav-qwen
pip install "vllm>=0.19.0"
export QWEN_API_KEY="change-me"
CUDA_VISIBLE_DEVICES=0,1 vllm serve Qwen/Qwen3.6-35B-A3B \
  --served-model-name qwen3.6-35b-a3b --tensor-parallel-size 2 \
  --max-model-len 8192 --host 127.0.0.1 --port 8000 \
  --api-key "$QWEN_API_KEY"
```

Configure the repository-root `.env` using the same API key:

```dotenv
NAV_API_BASE_URL=http://127.0.0.1:8000/v1
NAV_API_KEY=change-me
NAV_TEXT_MODEL=qwen3.6-35b-a3b
NAV_VISION_MODEL=qwen3.6-35b-a3b
NAV_TEXT_THINKING=0
NAV_VISION_THINKING=0
```

The endpoint must support JSON Schema output, `chat_template_kwargs` and
multi-image requests.

## Full1000 evaluation

First create the Full1000 manifest from **all 1,000 HM3D v0.2 validation episodes** in a deterministic scene/episode order (no random sampling). The manifest is generated locally and is not shipped with the repository:

```bash
python launch_parallel_eval.py --prepare-only \
  --episode-manifest manifests/full1000.json
```

Smaller subsets can still use `--episodes N --seed S` for reproducible sampling.

Choose **one** evaluation mode below. Independent mode runs one worker per GPU with a full local model stack; shared inference lets multiple navigation workers share GLEE/FlashWorld services.

### Recommended hardware

For evaluation, we recommend an NVIDIA **RTX 4090 with 48 GB VRAM (memory-upgraded variant)** or an NVIDIA GPU with **more VRAM**. The standard RTX 4090 has 24 GB VRAM. The default launcher no longer rejects GPUs based on a fixed free-memory or utilization threshold; actual model loading still requires sufficient VRAM. Optional `--min-free-memory-mib` and `--max-gpu-utilization` allow explicit admission limits. Self-hosted Qwen inference requires additional GPU resources.

### Independent evaluation (1–8 GPUs)

Each GPU runs one navigation worker and locally loads GLEE and FlashWorld. With one GPU, episodes execute sequentially; with multiple GPUs, workers evaluate different episodes concurrently.

#### Single GPU (sequential)

Use one navigation worker without shared model services:

```bash
python launch_parallel_eval.py --mode independent --gpus 0 \
  --episode-manifest manifests/full1000.json \
  --output-dir outputs/full1000_single

python merge_eval_results.py --output-dir outputs/full1000_single
```

#### Multiple GPUs (parallel)

For example, run four independent workers on GPUs 0–3 (one worker and one local model stack per GPU):

```bash
python launch_parallel_eval.py --mode independent --gpus 0-3 \
  --episode-manifest manifests/full1000.json \
  --output-dir outputs/full1000_independent4

python merge_eval_results.py --output-dir outputs/full1000_independent4
```

### Shared inference evaluation

In this mode, multiple navigation workers share persistent GLEE/FlashWorld model services instead of loading the complete model stack in every worker. No estimated per-replica VRAM budget is enforced at startup; actual model loading may still fail if GPU memory is insufficient. Optional `--min-free-memory-mib` and `--max-gpu-utilization` apply equally to shared and independent modes.

#### Four GPUs

This example starts 3 FlashWorld and 2 GLEE service replicas with 6 navigation workers. In shared mode, `--workers` specifies the number of navigation workers **per shared group**:

```bash
python launch_parallel_eval.py --config-file configs/eval/shared4.yaml \
  --workers 6 --episode-manifest manifests/full1000.json \
  --output-dir outputs/full1000

python merge_eval_results.py --output-dir outputs/full1000
```

#### Eight GPUs

Instead of the four-GPU launch command, use the following to create two service groups sharing the global episode queue (12 navigation workers total, or 16 with `--workers 8`):

```bash
python launch_parallel_eval.py --config-file configs/eval/shared8.yaml \
  --workers 6 --episode-manifest manifests/full1000.json \
  --output-dir outputs/full1000

python merge_eval_results.py --output-dir outputs/full1000
```

To **resume**, stop the previous launcher, wait for its children to exit and rerun your chosen launch command with `--resume`. The launcher validates existing canonical episode records once and reuses the result for scheduling. When all episodes are already complete, it returns without GPU discovery, loading models, rescanning the Habitat dataset, or recording a redundant new attempt; final metrics still come from `merge_eval_results.py`. Full1000 merge requires exactly 1000 validated, distinct episodes; small CPU/smoke runs must explicitly set `--expected-episodes`. Each executing attempt checks the resolved dataset once on CPU. Full1000 can consume substantial GPU time and paid API calls.

## Run output and visualization

**Evaluation metrics are saved regardless of visualization mode.** The default behavior keeps the console concise, writes canonical per-episode results as they finish, and disables videos and point-cloud export. You can customize output without changing the navigation method.

### Run options and visualization

For the four-GPU Full1000 run above, the output options can be made explicit:

```bash
python launch_parallel_eval.py --config-file configs/eval/shared4.yaml \
  --workers 6 --episode-manifest manifests/full1000.json \
  --output-dir outputs/full1000 \
  --visualization off --log-level normal --progress-every 25
```

Choose `--visualization basic` or `--visualization full` when media is needed. Visualization mode is recorded in the run settings and **must stay unchanged when using `--resume`**. Use a new `--output-dir` for a separate experiment, including changes to the navigation method or evaluation mode.

| Setting | Outputs |
| --- | --- |
| `--visualization off` **(default)** | Metrics and logs only; no videos or point clouds |
| `--visualization basic` | Per-episode `rgb.mp4`, `depth.mp4`, `segmentation.mp4`, `topdown.mp4`, plus `panoramas/*.jpg` |
| `--visualization full` | Everything in basic, plus planning/scene `.ply` maps, FlashWorld trajectory videos, merged imagined `.ply` point clouds and LLM/VLM plan histories |

Each episode's visualization files are isolated by attempt and worker:

```text
outputs/full1000/
  episodes/000000.json                 # canonical result
  attempts/<attempt-id>/worker_0/
    worker.log
    visualizations/episode_000000/
      rgb.mp4  depth.mp4  segmentation.mp4  topdown.mp4
      panoramas/                       # basic and full
      maps/                            # full only: 3D scene and value-map PLY files
      world_model/step_XXXX/            # full only: FlashWorld videos and merged PLY
      llm_plan_history.txt              # full only
      vlm_direction_history.txt         # full only
```

Full visualization can consume substantial disk space and additional processing time; keep it off for performance benchmarks unless needed.

### Console and progress

The default `normal` log level prints the run configuration, a progress summary every 25 **newly committed** episodes, and a final attempt summary. For example, the following values are **illustrative, not experimental results**:

```text
[eval] start mode=shared gpus=[0, 1, 2, 3] workers=6 groups=1 viz=off
[eval] run=... attempt=... resume=False completed=0/1000 output=...
[eval] 25/1000 episodes | SR=0.640 SPL=0.310 DTG=2.10m (provisional)
...
[eval] finish status=complete completed=1000/1000 new=1000 elapsed=... rate=...ep/h
```

An intermediate `progress.json` stores these **provisional** cumulative metrics at startup, at each progress interval, and when the attempt ends. It is **not** the final Full1000 result and is **never** used as the resume authority. The authoritative completion records are `episodes/*.json`; only a successful `merge_eval_results.py` produces the final SR/SPL/DTG summary.

Logging controls: `--log-level quiet|normal|verbose` (default `normal`); `--progress-every N` (default `25`, must be positive). `quiet` suppresses routine coordinator progress but retains error reporting and worker logs. `verbose` also prints a line for each committed episode and enables detailed planning messages, including raw LLM/VLM responses, in worker logs. Log level and progress interval can be changed between resume attempts.

### Saved results and logs

| Path inside `--output-dir` | Purpose |
| --- | --- |
| `run_info.json` | Run settings, run identity and attempt metadata |
| `episodes/000000.json`, ... | Atomic per-episode metrics (SR/SPL/DTG), termination and steps; **resume authority** |
| `progress.json` | Interim completed count and provisional running SR/SPL/DTG |
| `merged_metrics.csv`, `merged_results.json` | Final per-episode results after a complete merge |
| `metrics_summary.json` | Final aggregate SR, SPL and DTG after a complete merge |
| `merge_report.json` | Completeness, missing-episode and validation report |
| `attempts/<attempt-id>/worker_<id>/worker.log` | Detailed individual worker output and errors |
| `attempts/<attempt-id>/services/*.log` | Shared GLEE and FlashWorld service output |

After the launcher completes, run `python merge_eval_results.py --output-dir outputs/full1000` (as shown above). It prints a short summary by default; use `--format json` for the full machine-readable report. **An incomplete or inconsistent set of episodes is rejected, not reported as completed Full1000.**

## Acknowledgements

This project builds on and adapts components from [InstructNav](https://github.com/LYX0501/InstructNav), including navigation, mapping, perception wrappers and prompts. It also integrates [FlashWorld](https://github.com/imlixinyang/FlashWorld) for imagined futures and [GLEE](https://github.com/FoundationVision/GLEE) for open-vocabulary perception. We thank the authors of these projects for making their research and code available.

See [THIRD_PARTY.md](THIRD_PARTY.md) for third-party source attribution and integration details.

## Citation

```bibtex
@misc{he2026schrodingersnavigatorimaginingensemble,
  title         = {Schr\"odinger's Navigator: Imagining an Ensemble of Futures for Zero-Shot Object Navigation},
  author        = {Yu He and Da Huang and Zhenyang Liu and Zixiao Gu and Qiang Sun and Guangnan Ye and Yanwei Fu and Yu-Gang Jiang},
  year          = {2026},
  eprint        = {2512.21201},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2512.21201}
}
```
