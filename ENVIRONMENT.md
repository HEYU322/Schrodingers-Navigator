# Installation recipe and verification boundary

The [README](README.md#installation) uses `setup/install.sh` for all deployment modes. The build recipe and a small four-GPU shared run were previously exercised in a fresh environment; those historical checks are deployment evidence, not prerequisites enforced by the evaluator. The consolidated script has not been run end to end. The root [requirements.txt](requirements.txt) is the Python dependency list; do not install the conflicting upstream `FlashWorld/requirements.txt` alongside it.

## Supported environment

The release targets Linux x86_64, Python 3.10.18, torch 2.2.2+cu121, torchvision 0.17.2+cu121, Habitat-Lab/Sim 0.3.1 and NumPy 1.23.5. The source-build recipe uses CUDA Toolkit 12.4, GCC 11, and NVIDIA GPUs with matching `TORCH_CUDA_ARCH_LIST`. Other platforms may require adjustment. The installer in `setup/install.sh` creates a new Conda environment rather than overwriting a working environment.

Model weights, HM3D data, API credentials and available VRAM remain the user's responsibility. The launcher checks run identity, dataset and model paths; resource-budget admission checks are optional. Keep hardware validation separate from code installation.

## Required dependency map

The pinned packages below are required by the implementation. Verify installation with `pip check` and import/load checks appropriate to your machine.

| Layer / dependency | Pin | Why and installation method | Actual verification |
| --- | --- | --- | --- |
| Python / build frontend | 3.10.18; pip 25.1, setuptools 60.2.0, wheel 0.45.1 | Fresh Conda Python; pip build tooling compatible with the older extension setup files. | PASS: new interpreter and build tools |
| torch / torchvision | 2.2.2+cu121 / 0.17.2+cu121 | Tensor inference and GLEE ops; official PyTorch cu121 wheels before source builds. | PASS: import, CPU tensor and four-GPU smoke |
| NumPy / SciPy / numpy-quaternion / numba | 1.23.5 / 1.15.3 / 2023.0.3 / 0.60.0 | Habitat ABI, geometry, rotations and JIT helpers; pip under root constraints. | PASS: installed; NumPy/quaternion and navigation imports |
| PyYAML / OmegaConf | 6.0.2 / 2.3.0 | Launcher YAML (`yaml.safe_load`) and model/config parsing; pip. | PASS: installed, YAML/config parsing |
| Habitat-Sim | 0.3.1, `3d6d67d6deae4ab2472cc84df7a3cef1503f606d` | Headless simulator and Magnum bindings; source build for Python 3.10. | PASS: source build, habitat_sim and magnum imports |
| Habitat-Lab | `142616776544f918c19e7f0392b65cc8cc69fa13` (`v0.3.1`), `habitat-lab` subdirectory | ObjectNav dataset/config/runtime; pip from source. No Habitat-Baselines needed. | PASS: import and actual HM3D dataset/preflight |
| Detectron2 | 0.6, `18f69583391e5040043ca4f4bebd2c60f0ebfde0` | GLEE configuration/backbone/layers and `_C`; compile with active torch. | PASS: CUDA wheel build and native _C import |
| GLEE DeformAttn | 1.0, bundled source at this repository revision | `MultiScaleDeformableAttention`; compile the included pixel-decoder ops. | PASS: CUDA wheel build and native extension import |
| timm / fvcore / fairscale / einops | 0.4.12 / 0.1.5.post20221221 / 0.4.4 / 0.8.0 | Retained GLEE/FlashWorld backbone and tensor utilities; pip. | PASS: installed; GLEE/FlashWorld imports |
| transformers / huggingface-hub | 4.57.1 / 0.36.0 | GLEE CLIP and FlashWorld UMT5/tokenizer, snapshot loading; pip. | PASS: imports and local snapshot loading during smoke |
| accelerate / safetensors / sentencepiece / ftfy | 1.10.1 / 0.6.2 / 0.2.0 / 6.3.1 | Model loading, tokenization; pip. | PASS: installed, pip check and model loading during smoke |
| diffusers | 0.36.0.dev0, `447e8322f76efea55d4769cd67c372edbf0715b8` | Embedded Wan layers and scheduler; pip at exact source revision. | PASS: source wheel and embedded Wan loader import |
| gsplat | 1.5.2, `32f2a54d21c7ecb135320bb02b136b7407ae5712` | Gaussian renderer and `gsplat.csrc`; compile at exact revision, including source submodules. | PASS: CUDA wheel build and csrc import |
| Open3D / OpenCV / Pillow / plyfile | 0.18.0 / 4.11.0.86 / 10.4.0 / 1.1.2 | Point clouds, RGB/depth and Gaussian I/O; pip. | PASS: installed; navigation mapper/agent imports |
| matplotlib / imageio / imageio-ffmpeg / tqdm | 3.8.4 / 2.34.1 / 0.6.0 / 4.65.2 | Visualization, optional video output, progress; pip. | PASS: installed and pip check |
| pathfinding / requests | 1.0.9 / 2.32.3 | A* and retained text/vision HTTP client; pip. | PASS: imports and real navigation/API responses during smoke |
| ninja / psutil | 1.13.0 / 7.2.2 | Extension build tool / dependency of Accelerate; pip. | PASS: installed and pip check; builds used system Ninja 1.10.1 |
| Model/data/API resources | Configured externally, no package version substitutes | Local GLEE, CLIP, Wan, FlashWorld snapshots; HM3D scenes/episodes; API endpoint/model IDs/credentials. Presence is separate from model-load or authentication success. | PASS: CPU checks plus actual loading, RGB-D navigation and text/vision API responses in the two-episode smoke |

The bundled FlashWorld Gradio app dependencies, SPZ export, SageAttention and other optional backbones are not added merely because they appear upstream. The retained path uses its existing optional-import behavior. The unused OpenAI SDK was removed from the navigation list: the retained API client uses `requests`. Source packages still need their declared transitive dependencies: the recipe allows pip to resolve them under the root constraints rather than hiding missing packages with `--no-deps`. Wheel construction uses `--no-deps` to build the pinned source in the active torch environment; the subsequent wheel installation resolves declared dependencies under the root constraints. `pip check` is required at the end; it is not an ABI or model-load test. This is not a fully frozen transitive lockfile; the exact resolved environment is retained privately for this verification.

## Habitat: the original Conda command is incompatible

The original command was tested with an explicit Python 3.10.18 guard:

```bash
conda install --dry-run -n snav-paper --override-channels -c conda-forge -c aihabitat \
  python=3.10.18 habitat-sim=0.3.1 headless
```

It failed with `LibMambaUnsatisfiableError`: the available 0.3.1 Linux packages require `python_abi 3.9.* *_cp39`. The [official package metadata](https://conda.anaconda.org/aihabitat/linux-64/repodata.json) confirms this. Omitting the Python pin can let a solver change the interpreter. A Python 3.9 extension cannot validate a Python 3.10 environment.

The old Python 3.10 installation instead contains a source-built `habitat_sim-0.3.1-py3.10-linux-x86_64.egg`. Rebuild the same [v0.3.1 source](https://github.com/facebookresearch/habitat-sim/tree/v0.3.1) using `setup/install.sh` or the archived verified manual commands. Do not copy that egg or its shared objects. The upstream [build instructions](https://github.com/facebookresearch/habitat-sim/blob/v0.3.1/BUILD_FROM_SOURCE.md) describe headless/Bullet builds and system prerequisites. Request missing system packages from the machine administrator; the recipe does not run `sudo` or change drivers.

The pinned source asserts Python >=3.9 and constrains NumPy <1.24. Its `setup.py` also installs the just-built Magnum Python bindings. A successful `import habitat_sim` requires those bindings and the native shared libraries; a pip distribution entry alone is insufficient. Preserve the dependency source directory through validation. Git submodule failure is a source-acquisition blocker, not an excuse to change revisions.

## CUDA and ABI build order

Install torch/torchvision and the pinned NumPy before compiling Detectron2, gsplat or DeformAttn. Install the required Python dependencies before importing their setup modules. Use `--no-build-isolation` for these torch extensions so builds see the active environment's torch; otherwise a temporary build environment can be missing torch or select another ABI. Set a small `MAX_JOBS` explicitly.

`torch.version.cuda` reports the wheel runtime (12.1), while `nvcc --version` reports the compiler (12.4 in this verification). A same-major minor-version mismatch may emit a warning; that warning does not establish extension compatibility. This combination built and imported the actual compiled extensions successfully and passed the subsequent four-GPU smoke. Different CUDA major versions, missing compilers/headers, unsupported GCC or wrong architecture flags require diagnosis before continuing. Do not change torch/Habitat/model versions to suppress errors.

`TORCH_CUDA_ARCH_LIST=8.9` targets the verification GPU family. Set the architecture for the GPUs that will actually run the build; do not guess it from GPU count. `FORCE_CUDA=1` lets Detectron2/GLEE compile without a visible GPU. Compile with `CUDA_VISIBLE_DEVICES=''` when sharing a machine; compilation itself does not run inference. gsplat must have its CUDA extension built; a lazy Python import that silently defers compilation is not sufficient for acceptance.

`import dream_utils.flashworld` alone is also insufficient: it defers the embedded Wan/diffusers imports. The original installation acceptance called `_load_flashworld_modules()`, the same adapter loader used by model construction, which applies the repository's existing torch feature-probe compatibility shim. Do not test only the standalone upstream app and then upgrade torch to make it import. These imports create no model instances, read no checkpoints and make no API requests. Checkpoint loading/rendering was verified separately by the user's GPU smoke; import-only checks on another deployment cannot inherit that result.

## Validation

Use `python launch_parallel_eval.py --prepare-only --episode-manifest manifests/full1000.json` to prepare the canonical manifest, followed by `--preflight` to check local resources and selected devices without loading models. Run the chosen independent or shared evaluation configuration, then `python merge_eval_results.py --output-dir <your-output-directory>`. Resume by rerunning the same configuration with `--resume`; do not mix different algorithm settings or evaluation modes within the same output directory.

CPU/config checks do not establish full GPU model compatibility. Full1000 results require all 1,000 canonical per-episode records and a successful merge.
