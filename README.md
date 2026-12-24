# SLM — a speech language model that listens and talks

SLM is a small end-to-end speech language model. It takes speech (or text) in and produces **text and
speech out at the same time**, token by token, from a single decoder. It is built from:

| Part | What it is |
|---|---|
| Decoder | Qwen2-0.5B (24 layers, hidden 896) |
| Speech encoder | Whisper-small encoder, frozen, plus a small `audio_adapter` MLP |
| Speech codec | [SNAC 24 kHz](https://huggingface.co/hubertsiuzdak/snac_24khz), 7 codebook tokens per frame |

The repo covers training (4 stages, full-parameter / LoRA / DeepSpeed / QAT), inference for four task
types, and export utilities.

## How the model works

Every sequence position carries **8 parallel token streams**: 7 SNAC codebook streams and 1 text stream.
Their 8 embeddings are averaged into one input vector. The single `lm_head` covers both vocabularies, and
its output is split into text logits and 7 codebook slices, so each step predicts all 8 streams at once.

```
vocab id range           meaning
0      .. 151935         Qwen2 text vocabulary
151936 .. 151999         text control tokens (EOS, PAD, BOS, ANSWER, <asr>, <tts>, …)
152000 .. 181119         7 codebooks × (4096 codes + 64 control tokens)
```

- **Speech in:** Whisper features (one per 20 ms) are written into the 7 codebook streams over the
  question span; the text stream there holds `TEXT_PAD`.
- **Speech out:** codebook *i* is delayed by *i + 1* steps relative to codebook 0, so coarse codes come
  out before fine ones and audio can be streamed as it is generated.
- **Text and speech together:** the text stream runs ahead of the audio. Once the text answer ends
  (`TEXT_EOS`), the text stream is filled with `TEXT_PAD` while the audio finishes.

### Batch parallel decoding

For spoken answers, inference runs each question as a batch of 2:

- **row 0** asks for a spoken + text reply (training type `SQA`);
- **row 1** asks for a text-only reply (training type `SQA_TEXT`).

Row 1's text, which is the model's stronger modality, is fed into row 0's text stream, and row 0's audio is
what gets played. This moves the model's text reasoning into its speech. **Both rows must be trained**, so
a speech-QA stage should always include `SQA` and `SQA_TEXT` (see `configs/datasets/stage4.yaml`).

Because of the 8-stream input and tuple logits, `model.generate()` and vLLM can't drive this model;
`slm/inference/generate.py` has the hand-written decode loop.

## Repository layout

```
train.py                 training entry point (HF Trainer + optional LoRA / QAT)
trainer.py               SLMTrainer: text/codec loss logging, optimizer groups, dataloaders
inference.py             inference entry point (CLI options + dispatch per task type)
slm/
  models/                SLMConfig, SLMForCausalLM, audio adapter
  data/                  token-id constants, prompt builders, example encoding, dataset, collator
  inference/             decode loop (generate.py), per-task prep and runners (tasks.py), result I/O
  quantization.py        Q8 block fake-quant modules for QAT
  callback.py            ThroughputCallback (step time, tokens/s, memory)
configs/
  datasets/              dataset mixes per stage (stage1-4.yaml templates; fill in data_paths) + inference.yaml
  deepspeed/             ZeRO-2 config
  models/slm.json        reference model config
scripts/                 train.sh, inference.sh, export.sh, start_tensorboard.sh
utils/                   checkpoint conversion, LoRA merge, ONNX export, QAT bake, codec helpers
```

## Setup

```bash
conda create -n slm python=3.10 -y && conda activate slm
pip install -r requirements.txt
pip install flash-attn --no-build-isolation   # optional; falls back to sdpa without it
```

### Build the starting checkpoint

Training and inference start from `model/slm`, converted from the original litgpt checkpoint
(`lit_model.pth` + `model_config.yaml` + tokenizer files) placed in `original/`:

```bash
python utils/convert_original_to_safetensors.py --src original --out model/slm
```

This splits the fused attention weights, renames everything to SLM names, adds the Whisper-small encoder,
and writes `model.safetensors`, `config.json`, the model code and the tokenizer into one self-contained
folder.

> **Keep `model/slm` in sync with the code.** `trust_remote_code=True` loads the copy of
> `modeling_slm.py` / `configuration_slm.py` inside the checkpoint folder, not the one in `slm/models/`.
> After editing either file, copy it into `model/slm/` and clear the HF module cache:
> ```bash
> cp slm/models/modeling_slm.py slm/models/configuration_slm.py model/slm/
> rm -rf ~/.cache/huggingface/modules/transformers_modules/slm
> ```
> Don't clear that cache while a training run is going: `save_pretrained` copies the model code from it
> when the run saves, and fails if it's gone.

## Data

### Records

Each dataset is a `.jsonl` file with one dialog per line. Which fields are used depends on the type the
dataset is given in its config:

| Type | Task | `user` message | `assistant` message |
|---|---|---|---|
| `ASR` | speech → transcript | `audio` (wav) | `content` |
| `TTS` | text → speech | `content` | `audio` (`.snac`) |
| `TQA` | text question → text answer | `content` | `content` |
| `SQA` | speech question → text + speech answer | `audio` | `content` + `audio` |
| `SQA_TEXT` | speech question → text-only answer | `audio` | `content` |

```json
{"id": 0, "messages": [
  {"role": "user", "audio": "/data/wavs/q0.wav", "content": "What items are on the menu?"},
  {"role": "assistant", "content": "The menu includes burgers, fries and shakes.", "audio": "/data/snac/a0.snac"}]}
```

`SQA` and `SQA_TEXT` read the same record format, so one jsonl can feed both.

- **Audio input:** any format `torchaudio` reads; it is resampled to 16 kHz. Clips over 30 s (1500
  frames) and examples over 2048 positions are skipped.
- **`.snac` targets:** raw `int16`, shape `7 × T`, one row per codebook, **already delayed**. Row *i*
  starts with *i + 1* `CODEC_PAD` (4097) tokens, matching what inference undoes in
  `utils/codec_utils.py`.

### Dataset configs

A config mixes several jsonl files, each with a type and an optional sampling ratio:

```yaml
dataset:
  my_sqa:
    type: SQA
    ratio: 1.0          # fraction of the file to use
    data_paths:
      - data/train/sqa.jsonl
  my_sqa_text:
    type: SQA_TEXT
    data_paths:
      - data/train/sqa.jsonl
```

## Training

### Stages

Training goes in four stages, each unfreezing more of the model. `configs/datasets/stage1-4.yaml` list the
datasets for each stage with empty `data_paths`; fill in your jsonl files before training:

| Stage | Data | Purpose | Freeze flags |
|---|---|---|---|
| 1 | ASR | align speech input with the text space | `--freeze_decoder True` |
| 2 | TTS | learn to speak | `--freeze_decoder False` |
| 3 | ASR + TTS + TQA | multi-task | `--freeze_decoder False --train_codec_on_text_tasks False` |
| 4 | SQA + SQA_TEXT | spoken dialog | `--freeze_decoder False --freeze_speech_fuser True` |

`--freeze_decoder True` freezes the decoder layers and the Whisper encoder, and also the **text rows**
of `embed_tokens` and `lm_head`. The codec rows stay trainable, since they act as the speech
input/output adapter. Frozen rows stay bit-identical, including under weight decay and ZeRO-2.

### Running

Single GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --model_name_or_path model/slm --output_dir runs/stage4 \
  --data_config configs/datasets/stage4.yaml \
  --freeze_decoder False --freeze_speech_fuser True \
  --do_train --bf16 True --torch_dtype bfloat16 \
  --num_train_epochs 10 --per_device_train_batch_size 2 --gradient_accumulation_steps 4 \
  --learning_rate 5e-5 --weight_decay 0.1 --warmup_ratio 0.03 \
  --lr_scheduler_type cosine_with_min_lr --lr_scheduler_kwargs '{"min_lr_rate":0.1}' \
  --logging_steps 1 --include_num_input_tokens_seen --remove_unused_columns False \
  --save_strategy no --report_to none
```

Multi-GPU always goes through `torchrun`: `train.py` refuses plain `python` with several GPUs visible,
because `nn.DataParallel` mis-splits the speech inputs. For multi-GPU and the full production recipe, use
[`scripts/train.sh`](#scriptstrainsh).

### Useful options

| Option | Default | Meaning |
|---|---|---|
| `--freeze_decoder` / `--freeze_speech_fuser` / `--freeze_speech_head` | True / False / True | see Stages |
| `--train_codec_on_text_tasks` | True | for ASR / TQA / SQA_TEXT, train the codec heads to output silence (`CODEC_PAD`); `False` ignores codec loss there |
| `--text_loss_weight` | 1.0 | weight of the text loss against the sum of the 7 codebook losses |
| `--speech_lr_scale` | 1.0 | learning-rate multiplier for speech encoder / adapter / speech head |
| `--eval_ratio` | 0.05 | fraction of data held out for eval |
| `--lora_r --lora_alpha --lora_dropout` | off | train DoRA adapters on the decoder and audio adapter |
| `--enable_qat` | False | quantization-aware training of the Linear layers (Q8 block fake-quant) |
| `--attn_implementation` | flash_attention_2 if installed, else sdpa | |

### Reading the logs

- `text_loss` is one stream's average. `codec_loss` is the **sum** of 7 codebook losses, so divide it by
  7 to compare it with `text_loss`.
- Audio codes are much less predictable than text, so codec loss staying well above text loss is normal.
- `--logging_steps 1` and `--include_num_input_tokens_seen` are required by `ThroughputCallback`.
- Each GPU needs at least `gradient_accumulation_steps` micro-batches per epoch; `train.py` stops with
  an error otherwise.
- On a small dataset, the 1e-5 production learning rate barely moves the model. Use something like
  5e-5 or more epochs.

### After training

- **Merge a LoRA adapter:** `python utils/merge_lora.py <base_model> <adapter_dir> <output_dir>`.
- **Bake a QAT checkpoint:** `BASE_MODEL_PATH=... QAT_CHECKPOINT=... OUTPUT_PATH=... python utils/bake_qat_to_fp16.py`.

Checkpoints saved by `train.py` and `merge_lora.py` include the model code and tokenizer, so they load
anywhere with `trust_remote_code=True`.

## Inference

Inference takes a dataset config like training. Here the `type` selects the task:

| `type` | Input | Output |
|---|---|---|
| `asr` | user audio | transcript |
| `tqa` | user text | text answer |
| `tts` | user text | `tts_outputs/tts_<id>.wav` |
| `sqa-batch` | user audio | text answer + `sqa_outputs/<input name>.wav` (batch parallel decoding) |

```bash
python inference.py \
  --model_name_or_path model/slm \
  --data_config configs/datasets/inference.yaml \
  --save_predictions True
```

[`scripts/inference.sh`](#scriptsinferencesh) runs the same command with resume turned on.

- `--save_predictions True` writes `<dataset>_infer_results.jsonl` per dataset, with predictions next
  to the reference answers.
- `--resume True --progress_path ...` skips datasets already finished by an interrupted run.
- `--repetition_penalty` (default 1.2) discourages repeated tokens in the spoken-reply decode.
- Decoding is greedy.

From Python:

```python
from slm.inference.tasks import build_model_and_processors, prepare_sqa_inputs, run_sqa_paired
```

## Scripts

All scripts can be run from any directory (they `cd` to the repo root first) and are configured through
environment variables, so nothing needs editing for a normal run.

### `scripts/train.sh`

Multi-GPU training with `torchrun` + DeepSpeed ZeRO-2. It runs the production recipe: 10 epochs, lr 1e-5,
per-GPU batch 2 × gradient accumulation 32, eval and a checkpoint every 5% of training, keeping the best 4
by eval loss, TensorBoard logging.

```bash
NPROC_PER_NODE=8 \
DATA_PATH=configs/datasets/stage4.yaml \
MODEL_NAME_OR_PATH=model/slm \
OUTPUT_ROOT=runs TARGET_DIR=stage4 \
bash scripts/train.sh
```

| Variable | Default | Meaning |
|---|---|---|
| `NPROC_PER_NODE` | 2 | GPUs on this node |
| `DATA_PATH` | `configs/datasets/stage4.yaml` | dataset config |
| `MODEL_NAME_OR_PATH` | `model/slm` | starting checkpoint (the previous stage's output for stages 2–4) |
| `PRETRAINED_WEIGHT` | same as `MODEL_NAME_OR_PATH` | where the tokenizer is loaded from |
| `OUTPUT_ROOT` | `/models` | root for checkpoints and TensorBoard logs |
| `TARGET_DIR` | current date and time | run name: checkpoints go to `$OUTPUT_ROOT/$TARGET_DIR`, logs to `$OUTPUT_ROOT/tensorboard_logs/$TARGET_DIR` |
| `ENABLE_QAT` | False | quantization-aware training |
| `WORLD_SIZE`, `RANK`, `MASTER_ADDR`, `MASTER_PORT` | 1, 0, 127.0.0.1, 34567 | multi-node: node count, this node's index, rank-0 address, port |

The freeze flags in the script are stage 4's (`--freeze_decoder False --freeze_speech_fuser True`). For
other stages, edit that line to match the [Stages](#stages) table. Other hyperparameters (epochs, learning
rate, batch size) and LoRA (a commented-out line at the end) are also edited in the script.

Run a stage chain by pointing each stage at the previous one's output, e.g.
`MODEL_NAME_OR_PATH=runs/stage1 DATA_PATH=configs/datasets/stage2.yaml TARGET_DIR=stage2 …`.
With `load_best_model_at_end`, `$OUTPUT_ROOT/$TARGET_DIR` holds the best checkpoint when the run ends.

### `scripts/start_tensorboard.sh`

```bash
OUTPUT_ROOT=runs bash scripts/start_tensorboard.sh   # then open http://<host>:6006
```

Starts TensorBoard in the background on `$OUTPUT_ROOT/tensorboard_logs`, the folder `train.sh` writes to.
Set `LOG_DIR` to point it elsewhere and `PORT` to change the port. Its output goes to `tensorboard.log`.

### `scripts/inference.sh`

```bash
MODEL_NAME_OR_PATH=runs/stage4 DATA_PATH=configs/datasets/inference.yaml bash scripts/inference.sh
```

Runs `inference.py` with `--save_predictions true` and `--repetition_penalty 1.2`, writing results to the
current directory. **Resume is on by default:** datasets listed in `PROGRESS_PATH`
(`inference_checkpoint.json`) are skipped. Delete that file, or set `RESUME=false`, to rerun them.

| Variable | Default |
|---|---|
| `MODEL_NAME_OR_PATH` | `model/slm` |
| `DATA_PATH` | `configs/datasets/inference.yaml` |
| `RESUME` | true |
| `PROGRESS_PATH` | `inference_checkpoint.json` |

### `scripts/export.sh`

```bash
pip install onnx    # not in requirements.txt
MODEL_NAME_OR_PATH=runs/stage4 ONNX_PATH=audio_adapter.onnx bash scripts/export.sh
```

Exports the `audio_adapter` to ONNX: input `audio_encoder_output` (the Whisper encoder's output), output
`projected_features`. This is for on-device front ends that run the encoder separately. Needs one GPU.
