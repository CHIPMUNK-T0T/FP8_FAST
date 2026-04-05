#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/mnt/d/AI/FP8_fast"
WORK_DIR="${HOME}/vllm-018"
VENV_DIR="${WORK_DIR}/vllm-env"
PYTHON_BIN="${VENV_DIR}/bin/python"
SCRIPT_PATH="${ROOT_DIR}/scripts/run_blog_benchmark.py"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python not found in virtual environment: ${PYTHON_BIN}" >&2
  exit 1
fi

if [[ ! -f "${SCRIPT_PATH}" ]]; then
  echo "Benchmark script not found: ${SCRIPT_PATH}" >&2
  exit 1
fi

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "HF_TOKEN is not set." >&2
  echo "Example: export HF_TOKEN=hf_xxx" >&2
  exit 1
fi

export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}"

cd "${WORK_DIR}"
source "${VENV_DIR}/bin/activate"

echo "Using python: $(which python)"
echo "Working directory: $(pwd)"
echo "Benchmark config: ${ROOT_DIR}/benchmark_suite.json"
echo "HF_TOKEN: set"

exec "${PYTHON_BIN}" "${SCRIPT_PATH}" "$@"
