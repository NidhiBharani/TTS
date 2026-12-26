# Agent and validation instructions

## GPU validation policy

All test, inference, audio, and dependency/runtime validation for this repository must run on an NVIDIA GPU through the NVIDIA Container Toolkit (`--gpus all`).

- Use `./scripts/validate_gpu.sh` (or `make gpu-test`) from a fresh clone on `nidhi@thalassa:~/agents` or another GPU host with Docker and the NVIDIA Container Toolkit.
- Run suites **sequentially**, one container at a time, to preserve VRAM. Never run multiple TTS test suites/containers concurrently.
- Confirm the GPU is free before starting (`nvidia-smi`) and do not contend with another workload. If VRAM is insufficient, wait (for example with `TTS_GPU_WAIT_SECONDS=60`) instead of launching a CPU fallback or a parallel run.
- The validation script checks `torch.cuda.is_available()` inside the container and fails if CUDA is unavailable.
- Clean up temporary containers, images, clones, logs, and other artifacts after validation.

Examples:

```bash
# Build Dockerfile.gpu and run every suite sequentially on GPU
./scripts/validate_gpu.sh

# Run selected suites sequentially
./scripts/validate_gpu.sh tts vocoder

# Wait up to N seconds between checks when the GPU is busy
TTS_GPU_WAIT_SECONDS=60 ./scripts/validate_gpu.sh tts
```

GitHub-hosted CI workflows remain CPU-only for pull-request checks; use the GPU workflow above for validation on a GPU host.
