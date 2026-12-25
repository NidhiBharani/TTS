#!/usr/bin/env bash
# Run TTS test suites sequentially in GPU-enabled Docker containers.
#
# Requirements:
#   - Docker with the NVIDIA Container Toolkit (`--gpus all`)
#   - An NVIDIA GPU visible to the host
#
# Usage:
#   ./scripts/validate_gpu.sh [suite ...]
#
# Suites: inference aux data text tts vocoder zoo (default: all, sequentially)
#
# Environment:
#   TTS_GPU_IMAGE          Image tag to build/run (default: tts-gpu:local)
#   TTS_GPU_MIN_FREE_MIB   Minimum free VRAM required before each suite (default: 4096)
#   TTS_GPU_WAIT_SECONDS   Seconds to wait if GPU is busy; 0 fails fast (default: 0)
#   TTS_GPU_SKIP_BUILD     1 skips `docker build` (default: 0)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${TTS_GPU_IMAGE:-tts-gpu:local}"
MIN_FREE_MIB="${TTS_GPU_MIN_FREE_MIB:-4096}"
WAIT_SECONDS="${TTS_GPU_WAIT_SECONDS:-0}"
SKIP_BUILD="${TTS_GPU_SKIP_BUILD:-0}"

ALL_SUITES=(inference aux data text tts vocoder zoo)

usage() {
  sed -n "2,20p" "${BASH_SOURCE[0]}" | sed "s/^# \{0,1\}//"
}

suite_target() {
  case "$1" in
    inference) echo inference_tests ;;
    aux) echo test_aux ;;
    data) echo data_tests ;;
    text) echo test_text ;;
    tts) echo test_tts ;;
    vocoder) echo test_vocoder ;;
    zoo) echo test_zoo ;;
    *) return 1 ;;
  esac
}

gpu_free_mib() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi was not found; an NVIDIA GPU and driver are required" >&2
    return 1
  fi
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sort -n | head -n 1
}

wait_for_gpu() {
  while true; do
    local free
    free="$(gpu_free_mib || true)"
    if [ -n "${free:-}" ] && [ "$free" -ge "$MIN_FREE_MIB" ]; then
      echo "GPU free VRAM: ${free} MiB"
      return 0
    fi
    if [ "$WAIT_SECONDS" -le 0 ]; then
      echo "GPU has ${free:-unknown} MiB free; need ${MIN_FREE_MIB} MiB. Set TTS_GPU_WAIT_SECONDS to wait instead of contending." >&2
      return 1
    fi
    echo "GPU busy (${free:-unknown} MiB free); waiting ${WAIT_SECONDS}s for ${MIN_FREE_MIB} MiB..." >&2
    sleep "$WAIT_SECONDS"
  done
}

cleanup() {
  local ids
  ids="$(docker ps -aq --filter "name=^/tts-gpu-val-" 2>/dev/null || true)"
  if [ -n "$ids" ]; then
    docker rm -f $ids >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  usage
  exit 0
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "docker was not found" >&2
  exit 1
fi

if ! docker info --format "{{json .Runtimes}}" 2>/dev/null | grep -q "nvidia"; then
  echo "NVIDIA Container Toolkit runtime is not available to Docker" >&2
  exit 1
fi

if [ "$SKIP_BUILD" != "1" ]; then
  echo "Building ${IMAGE} from Dockerfile.gpu"
  docker build -f "${ROOT_DIR}/Dockerfile.gpu" -t "$IMAGE" "$ROOT_DIR"
else
  if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "Image ${IMAGE} not found and TTS_GPU_SKIP_BUILD=1" >&2
    exit 1
  fi
fi

if [ "$#" -eq 0 ]; then
  SUITES=("${ALL_SUITES[@]}")
else
  SUITES=("$@")
fi

for suite in "${SUITES[@]}"; do
  if ! suite_target "$suite" >/dev/null; then
    echo "Unknown suite: ${suite}" >&2
    usage >&2
    exit 2
  fi
done

status=0
for suite in "${SUITES[@]}"; do
  target="$(suite_target "$suite")"
  wait_for_gpu
  name="tts-gpu-val-${suite}-$$"
  echo "==> Running ${suite} (${target}) in GPU container ${name}"
  if docker run --rm --name "$name" --gpus all -e "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}" -e "NVIDIA_VISIBLE_DEVICES=all" -e "PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" "$IMAGE" bash -c '
        set -euo pipefail
        python -c "import torch; assert torch.cuda.is_available(), \"CUDA GPU not available\"; print(\"CUDA:\", torch.cuda.get_device_name(0))"
        make "$1"
      ' _ "$target"; then
    echo "PASS ${suite}"
  else
    echo "FAIL ${suite}" >&2
    status=1
    break
  fi
done

exit "$status"
