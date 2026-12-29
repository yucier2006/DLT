#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export LOKY_MAX_CPU_COUNT=1 PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1
for py in "$PWD/.venv/bin/python" "$PWD/../DLT_V221_Fix/.venv/bin/python" "$PWD/../DLT_Model_V221/.venv/bin/python" "$PWD/../DLT_Model_V1.1/.venv/bin/python" "$HOME/Desktop/LETOU/DLT_Model_V221/.venv/bin/python" "$HOME/Desktop/LETOU/DLT_Model_V1.1/.venv/bin/python" "$(command -v python3 || true)"; do
  if [ -x "$py" ]; then
    exec "$py" -u monitor.py "$@"
  fi
done
echo "找不到 Python。请保留原来的 DLT_Model_V1.1 文件夹和虚拟环境。"
exit 1
