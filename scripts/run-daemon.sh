#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PY="${PROJECT_DIR}/.venv/bin/python"
export PATH="${PROJECT_DIR}/.venv/bin:${PATH}"

CUDA_DIRS=()
for base in \
  "${PROJECT_DIR}/.venv/lib/python3.12/site-packages/nvidia" \
  "${HOME}/.local/share/kokoro-fastapi/.venv/lib/python3.12/site-packages/nvidia"; do
  if [ -d "${base}" ]; then
    for libdir in "${base}"/*/lib; do
      if [ -d "${libdir}" ]; then
        CUDA_DIRS+=("${libdir}")
      fi
    done
  fi
done

if [ ${#CUDA_DIRS[@]} -gt 0 ]; then
  JOINED=$(IFS=:; echo "${CUDA_DIRS[*]}")
  export LD_LIBRARY_PATH="${JOINED}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

cd "${PROJECT_DIR}"
exec "${VENV_PY}" -m telegram_call_mcp.daemon
