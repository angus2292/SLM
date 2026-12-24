#!/bin/bash

cd "$(dirname "${BASH_SOURCE[0]}")/.."

set -e
set -x

#export NCCL_NET=IB

#export NCCL_SOCKET_IFNAME="bond1"
#export GLOO_SOCKET_IFNAME="bond1"
#export NCCL_DEBUG=INFO
#export NCCL_IB_QPS_PER_CONNECTION=2

#export GLOO_SOCKET_IFNAME=eth0
#export NCCL_DEBUG=INFO
#export NCCL_IB_QPS_PER_CONNECTION=2

#export NCCL_IB_DISABLE=1

export DISTRIBUTED_BACKEND="nccl"
export CUDA_DEVICE_MAX_CONNECTIONS=1

# Single node by default; for multi-node set WORLD_SIZE (nodes), RANK (node index) and MASTER_ADDR.
export NNODES=${WORLD_SIZE:-1}
export NODE_RANK=${RANK:-0}
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export MASTER_PORT=${MASTER_PORT:-34567}
export NPROC_PER_NODE=${NPROC_PER_NODE:-2}

export TOKENIZERS_PARALLELISM=True

######################################################################
DATA_PATH="${DATA_PATH:-configs/datasets/stage4.yaml}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/models}"
MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-model/slm}"
PRETRAINED_WEIGHT="${PRETRAINED_WEIGHT:-${MODEL_NAME_OR_PATH}}" ## tokenizer source
TARGET_DIR="${TARGET_DIR:-$(date +%Y%m%d_%H%M)}" ## run name under OUTPUT_ROOT
ENABLE_QAT="${ENABLE_QAT:-False}" ## must not be empty: a bare --enable_qat parses as True
######################################################################
DISTRIBUTED_ARGS="
    --nproc_per_node $NPROC_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"


torchrun $DISTRIBUTED_ARGS train.py \
    --output_dir "${OUTPUT_ROOT}/${TARGET_DIR}" \
    --report_to "tensorboard" --logging_dir "${OUTPUT_ROOT}/tensorboard_logs/${TARGET_DIR}" \
    --model_name_or_path ${MODEL_NAME_OR_PATH} \
    --tokenizer_name_or_path ${PRETRAINED_WEIGHT} \
    --log_level "info" \
    --do_train \
    --do_eval \
    --bf16 True \
    --tf32 True \
    --torch_dtype bfloat16 \
    --num_train_epochs 10 \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 32 \
    --save_strategy "steps" --eval_strategy "steps" --save_steps 0.05 --eval_steps 0.05 --metric_for_best_model "eval_loss" \
    --load_best_model_at_end True --greater_is_better False --eval_accumulation_steps 1 --per_device_eval_batch_size 1 \
    --save_total_limit 4 \
    --data_config ${DATA_PATH} \
    --learning_rate 1.00e-5 \
    --speech_lr_scale 1.0 \
    --freeze_decoder False --freeze_speech_fuser True --freeze_speech_head True \
    --max_grad_norm 1.0 \
    --weight_decay 0.1 \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --adam_epsilon 1e-8 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine_with_min_lr" --lr_scheduler_kwargs '{"min_lr_rate":0.1}' \
    --logging_steps 1 \
    --deepspeed configs/deepspeed/ds_config_zero2.json \
    --ddp_timeout 7200 \
    --ddp_backend ${DISTRIBUTED_BACKEND} \
    --include_num_input_tokens_seen \
    --dataloader_num_workers 20 \
    --remove_unused_columns False \
    --seed 42 \
    --enable_qat ${ENABLE_QAT}
    # --lora_r 16 --lora_alpha 64 --lora_dropout 0.1
    # --resume_from_checkpoint trainer_output/checkpoint-15930 \

set +x
