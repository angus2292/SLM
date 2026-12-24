#!/bin/bash

cd "$(dirname "${BASH_SOURCE[0]}")/.."

# train.sh logs to ${OUTPUT_ROOT}/tensorboard_logs
LOG_DIR="${LOG_DIR:-${OUTPUT_ROOT:-/models}/tensorboard_logs}"
PORT="${PORT:-6006}"

nohup tensorboard --logdir="${LOG_DIR}" --port="${PORT}" --bind_all > tensorboard.log 2>&1 &
echo "TensorBoard on port ${PORT} (logdir ${LOG_DIR}), output in tensorboard.log"
