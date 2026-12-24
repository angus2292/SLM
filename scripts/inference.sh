#!/bin/bash

cd "$(dirname "${BASH_SOURCE[0]}")/.."

DATA_PATH="${DATA_PATH:-configs/datasets/inference.yaml}"
# Created by: python utils/convert_original_to_safetensors.py --src original --out model/slm
# (the tokenizer is copied into the same directory)
MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-model/slm}"

# Set RESUME=true to resume an interrupted run
RESUME=${RESUME:-true}
PROGRESS_PATH=${PROGRESS_PATH:-inference_checkpoint.json}

python inference.py \
    --model_name_or_path ${MODEL_NAME_OR_PATH} \
    --data_config ${DATA_PATH} \
    --repetition_penalty 1.2 \
    --save_predictions true \
    --resume ${RESUME} \
    --progress_path ${PROGRESS_PATH}
