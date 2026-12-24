#!/bin/bash

cd "$(dirname "${BASH_SOURCE[0]}")/.."

MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-model/slm}"
ONNX_PATH="${ONNX_PATH:-audio_adapter.onnx}"

python utils/export.py \
    --model_name_or_path "${MODEL_NAME_OR_PATH}" \
    --onnx_path "${ONNX_PATH}"
