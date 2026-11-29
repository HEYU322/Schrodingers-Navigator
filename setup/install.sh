#!/usr/bin/env bash
# Rebuild the verified Python 3.10 navigation stack in a NEW Conda environment.
# This script consolidates the previously verified manual build commands.
# It has not yet been revalidated as an end-to-end installer.
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$ROOT"
ENV_NAME="${SNAV_ENV_NAME:-snav-paper}"
[[ "$ENV_NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || { echo 'Invalid SNAV_ENV_NAME' >&2; exit 2; }
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || { echo 'Requires Linux x86_64' >&2; exit 2; }
for tool in conda git nvcc gcc cmake ninja; do
  command -v "$tool" >/dev/null || { echo "Missing $tool; see ENVIRONMENT.md" >&2; exit 2; }
done

export CUDA_HOME="${CUDA_HOME:-$(cd "$(dirname "$(command -v nvcc)")/.." && pwd -P)}"
# Determine compile targets before individual build subprocesses hide CUDA GPUs.
# An explicit override supports headless builds and targeting other GPU architectures.
if [[ -n "${TORCH_CUDA_ARCH_LIST:-}" ]]; then
  export TORCH_CUDA_ARCH_LIST
  echo "CUDA architectures (explicit override): $TORCH_CUDA_ARCH_LIST"
else
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "Cannot auto-detect GPU compute capabilities (nvidia-smi unavailable)." >&2
    echo "Set TORCH_CUDA_ARCH_LIST explicitly (e.g. 8.9) and retry." >&2
    exit 2
  fi
  if ! gpu_caps="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader,nounits 2>/dev/null)"; then
    echo "GPU architecture query failed; set TORCH_CUDA_ARCH_LIST explicitly." >&2
    exit 2
  fi
  detected_arches=""
  while IFS= read -r cap; do
    cap="${cap//[[:space:]]/}"
    [[ -z "$cap" ]] && continue
    if [[ ! "$cap" =~ ^[0-9]+[.][0-9]+$ ]]; then
      echo "Unexpected GPU compute capability: $cap; set TORCH_CUDA_ARCH_LIST explicitly." >&2
      exit 2
    fi
    if [[ " $detected_arches " != *" $cap "* ]]; then
      detected_arches="${detected_arches:+$detected_arches }$cap"
    fi
  done <<< "$gpu_caps"
  if [[ -z "$detected_arches" ]]; then
    echo "No CUDA GPUs detected; set TORCH_CUDA_ARCH_LIST for a headless build." >&2
    exit 2
  fi
  export TORCH_CUDA_ARCH_LIST="$detected_arches"
  echo "CUDA architectures (detected from nvidia-smi): $TORCH_CUDA_ARCH_LIST"
fi
export MAX_JOBS="${MAX_JOBS:-2}"
export PYTHONNOUSERSITE=1
unset PYTHONPATH || true
BUILD_ROOT="${SNAV_BUILD_ROOT:-$(mktemp -d -t snav-build.XXXXXXXX)}"
mkdir -p "$BUILD_ROOT" "$BUILD_ROOT/compiled"
echo "Build sources/artifacts: $BUILD_ROOT"
trap 'echo "Install failed; saved build directory: $BUILD_ROOT" >&2' ERR

# Fail if the environment already exists rather than modifying a working setup.
if conda env list --json | grep -Eq '"[^" ]*/'"$ENV_NAME"'"'; then
  echo "Conda environment '$ENV_NAME' already exists; select a NEW SNAV_ENV_NAME." >&2
  exit 2
fi

conda create -n "$ENV_NAME" --override-channels -c conda-forge python=3.10.18 pip=25.1 -y
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
python -m pip install --index-url https://pypi.org/simple pip==25.1 setuptools==60.2.0 wheel==0.45.1
python -m pip install --resume-retries 3 torch==2.2.2 torchvision==0.17.2 \
  --index-url https://download.pytorch.org/whl/cu121 -c requirements.txt
python -m pip install -c requirements.txt 'numpy==1.23.5' 'PyYAML==6.0.2'

# Habitat-Sim 0.3.1 has no compatible Python 3.10 Linux Conda build: compile the same release.
git clone --branch v0.3.1 --depth 1 https://github.com/facebookresearch/habitat-lab.git "$BUILD_ROOT/habitat-lab"
git clone --branch v0.3.1 --depth 1 https://github.com/facebookresearch/habitat-sim.git "$BUILD_ROOT/habitat-sim"
git -C "$BUILD_ROOT/habitat-sim" submodule update --init --recursive --depth 1 --jobs 2
python -m pip install -c "$ROOT/requirements.txt" -r "$BUILD_ROOT/habitat-sim/requirements.txt"
(
  cd "$BUILD_ROOT/habitat-sim"
  CUDA_VISIBLE_DEVICES='' python setup.py build_ext --parallel 2 install --headless --bullet --no-update-submodules
)
python -m pip install -c "$ROOT/requirements.txt" "$BUILD_ROOT/habitat-lab/habitat-lab"

for spec in \
  'detectron2 https://github.com/facebookresearch/detectron2.git 18f69583391e5040043ca4f4bebd2c60f0ebfde0' \
  'diffusers https://github.com/huggingface/diffusers.git 447e8322f76efea55d4769cd67c372edbf0715b8' \
  'gsplat https://github.com/nerfstudio-project/gsplat.git 32f2a54d21c7ecb135320bb02b136b7407ae5712'
do
  read -r package url revision <<< "$spec"
  git init -q "$BUILD_ROOT/$package"
  git -C "$BUILD_ROOT/$package" remote add origin "$url"
  git -C "$BUILD_ROOT/$package" fetch --depth 1 origin "$revision"
  git -C "$BUILD_ROOT/$package" checkout --detach FETCH_HEAD
done
git -C "$BUILD_ROOT/gsplat" submodule update --init --recursive --depth 1 --jobs 2
CUDA_VISIBLE_DEVICES='' FORCE_CUDA=1 python -m pip wheel --no-deps --no-build-isolation \
  --wheel-dir "$BUILD_ROOT/compiled" "$BUILD_ROOT/detectron2"
CUDA_VISIBLE_DEVICES='' python -m pip wheel --no-index --no-deps --no-build-isolation \
  --wheel-dir "$BUILD_ROOT/compiled" "$BUILD_ROOT/gsplat"
CUDA_VISIBLE_DEVICES='' FORCE_CUDA=1 python -m pip wheel --no-index --no-deps --no-build-isolation \
  --wheel-dir "$BUILD_ROOT/compiled" "$ROOT/thirdparty/GLEE/glee/models/pixel_decoder/ops"
python -m pip wheel --no-index --no-deps --no-build-isolation \
  --wheel-dir "$BUILD_ROOT/compiled" "$BUILD_ROOT/diffusers"
python -m pip install -r requirements.txt
python -m pip install -c requirements.txt "$BUILD_ROOT/compiled/"*.whl
python -m pip check

echo "Installation finished. Activate in your current shell: conda activate $ENV_NAME"
echo "Set your paths/API credentials using .env.example; model weights and HM3D are not downloaded."
