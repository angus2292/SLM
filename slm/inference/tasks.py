import logging
import os
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from transformers import AutoModelForCausalLM, AutoTokenizer, WhisperProcessor

from slm.data.audio import resample_to_16k
from slm.data.constants import CODEC_VOCAB_SIZE, TEXT_ASR_TASK_ID, TEXT_EOS_ID, TEXT_TTS_TASK_ID
from slm.data.prompts import (
    build_speech_to_speech_prompt_pair,
    build_speech_to_text_prompt,
    build_text_to_speech_prompt_pair,
    build_text_to_text_prompt,
)
from slm.inference.generate import generate_speech_reply_paired, generate_transcript
from utils.codec_utils import frames_to_snac_codes, interleave_codec_frames

logger = logging.getLogger(__name__)


def build_model_and_processors(model_path, opts):
    """Load an SLM checkpoint (e.g. the output of utils/convert_original_to_safetensors.py)."""
    torch_dtype = opts.torch_dtype
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
        attn_implementation=opts.attn_implementation,
    ).to("cuda")

    tokenizer = AutoTokenizer.from_pretrained(
        opts.tokenizer_name_or_path or model_path,
        use_fast=opts.use_fast_tokenizer,
    )
    feature_extractor = WhisperProcessor.from_pretrained(model.config.speech_encoder_path)

    return model, tokenizer, feature_extractor


def read_waveform(wav_path):
    waveform, sample_rate = torchaudio.load(wav_path)
    waveform = resample_to_16k(waveform, sample_rate, "cuda")
    duration_ms = (len(waveform) / 16000) * 1000
    num_frames = int(duration_ms / 20) + 1
    return waveform, num_frames


def prepare_asr_inputs(records, feature_extractor):
    model_inputs, references = [], []
    for d in records:
        msg = d["messages"]
        user_msg = next((m for m in msg if m.get("role") == "user"), None)
        waveform, num_frames = read_waveform(user_msg["audio"])
        if num_frames > 1500:
            continue
        input_ids = build_speech_to_text_prompt(num_frames, task_token_id=TEXT_ASR_TASK_ID)
        ## arrange input with size (b, h, s)
        input_ids = input_ids.reshape(1, input_ids.shape[0], input_ids.shape[1])
        speech_features = feature_extractor(
            waveform, sampling_rate=16000, return_tensors="pt", device="cuda"
        ).input_features
        speech_spans = [(0, 1, num_frames)]
        device = "cuda"
        model_inputs.append(
            {
                "input_ids": torch.tensor(input_ids).to(device),
                "speech_features": speech_features.clone()
                .detach()
                .to(device=device, dtype=torch.bfloat16),
                "speech_spans": torch.tensor(speech_spans).to(device),
            }
        )
        assistant_content = next((m for m in msg if m.get("role") == "assistant"), None)
        references.append(assistant_content["content"])
    return model_inputs, references


def prepare_tqa_inputs(records, tokenizer):
    """Text-only counterpart of `prepare_asr_inputs`: no audio input, so `speech_features`/
    `speech_spans` stay None and the fuser just passes the text/codec-pad embeddings through."""
    model_inputs, references = [], []
    for d in records:
        msg = d["messages"]
        user_msg = next((m for m in msg if m.get("role") == "user"), None)
        input_ids = build_text_to_text_prompt(user_msg["content"], tokenizer)
        input_ids = input_ids.reshape(1, input_ids.shape[0], input_ids.shape[1])
        model_inputs.append(
            {
                "input_ids": torch.tensor(input_ids).to("cuda"),
                "speech_features": None,
                "speech_spans": None,
            }
        )
        assistant_content = next((m for m in msg if m.get("role") == "assistant"), None)
        references.append(assistant_content["content"])
    return model_inputs, references


def prepare_sqa_inputs(records, feature_extractor):
    for item in records:
        msg = item["messages"]
        user_msg = next((m for m in msg if m.get("role") == "user"), None)
        if user_msg:
            waveform, num_frames = read_waveform(user_msg["audio"])

        if num_frames > 1500:
            continue

        input_ids = build_speech_to_speech_prompt_pair(num_frames)
        speech_features = feature_extractor(
            waveform, sampling_rate=16000, return_tensors="pt", device="cuda"
        ).input_features

        device = "cuda"

        stacked_speech_features = torch.cat((speech_features, speech_features), dim=0)
        stacked_speech_spans = torch.tensor([(0, 1, num_frames), (1, 1, num_frames)])

        item["model_inputs"] = {
            "input_ids": torch.tensor(input_ids).to(device),
            "speech_features": stacked_speech_features.clone()
            .detach()
            .to(device=device, dtype=torch.bfloat16),
            "speech_spans": stacked_speech_spans.to(device),
        }
    return records


def prepare_tts_inputs(records, tokenizer):
    """Text-only counterpart of `prepare_sqa_inputs`: builds the duplicated-pair input
    `step_paired` expects, but with no audio features since TTS has no speech input."""
    for item in records:
        msg = item["messages"]
        user_msg = next((m for m in msg if m.get("role") == "user"), None)
        input_ids = build_text_to_speech_prompt_pair(user_msg["content"], tokenizer, TEXT_TTS_TASK_ID)
        item["model_inputs"] = {
            "input_ids": torch.tensor(input_ids).to("cuda"),
            "speech_features": None,
            "speech_spans": None,
        }
    return records


def run_asr(model, batch_inputs, tokenizer):
    """Reused as-is for TQA (text-only question answering): `generate_transcript` only cares
    about `input_ids`/`speech_features`/`speech_spans` in each item, and TQA inputs just carry
    `speech_features=speech_spans=None`."""
    results = []
    with torch.no_grad():
        for idx, item in enumerate(batch_inputs):
            tokens = generate_transcript(
                model,
                input_ids=item["input_ids"],
                speech_features=item["speech_features"],
                speech_spans=item["speech_spans"],
                max_total_tokens=2048,
                text_eos_id=TEXT_EOS_ID,
            )
            output = tokenizer.decode(torch.tensor(tokens)).strip()
            logger.info(f"####### Inference {idx} #######")
            logger.info(f"Output Text: {output}")
            results.append(output)
    return results


def _run_speech_reply_generation(model, codec_model, tokenizer, records, repetition_penalty, output_dir, save_name_fn):
    """Shared decode loop for any task that produces a paired speech+text reply (SQA, TTS):
    runs the paired generation loop, decodes the codec stream through `codec_model`, and writes
    a .wav next to the text prediction. `save_name_fn(item, idx)` picks the output file's stem."""
    successful_items = []
    with torch.no_grad():
        for idx, item in enumerate(records):
            try:
                save_name = save_name_fn(item, idx)
                logger.info(f"{save_name} is now inferring")
                outputs = generate_speech_reply_paired(
                    model,
                    input_ids=item["model_inputs"]["input_ids"],
                    speech_features=item["model_inputs"]["speech_features"],
                    speech_spans=item["model_inputs"]["speech_spans"],
                    max_total_tokens=2048,
                    repetition_penalty=repetition_penalty,
                )
                text_tokens = outputs[-1]
                text_tokens = torch.tensor(
                    [t for t in text_tokens if not isinstance(t, list)]
                )
                decoded_content = tokenizer.decode(text_tokens).strip()
                logger.info(decoded_content)
                item["text_prediction"] = decoded_content

                audio_tokens = outputs[:-1]

                audio_list = interleave_codec_frames(audio_tokens)
                audio = frames_to_snac_codes(audio_list)
                ## Zero out ids outside the codebook (special tokens)
                for layer in range(len(audio)):
                    mask = audio[layer] >= CODEC_VOCAB_SIZE
                    audio[layer][mask] = 0
                with torch.inference_mode():
                    audio_hat = codec_model.decode(audio)
                save_path = os.path.join(output_dir, f"{save_name}.wav")
                Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                sf.write(
                    save_path,
                    audio_hat.squeeze().cpu().numpy(),
                    24000,
                )
                item["audio_prediction"] = save_path

                successful_items.append(item)
            except Exception as e:
                logger.warning(
                    f"Pass! Index {idx} have some problem while inferring. Error: {e}"
                )
                continue
        return successful_items


def run_sqa_paired(model, codec_model, tokenizer, records, repetition_penalty: float = 1.2):
    def save_name_fn(item, idx):
        user_msg = next((m for m in item["messages"] if m.get("role") == "user"), None)
        return os.path.splitext(os.path.basename(user_msg["audio"]))[0]

    return _run_speech_reply_generation(
        model, codec_model, tokenizer, records, repetition_penalty, "./sqa_outputs", save_name_fn
    )


def run_tts(model, codec_model, tokenizer, records, repetition_penalty: float = 1.2):
    def save_name_fn(item, idx):
        return f"tts_{item.get('id', idx)}"

    return _run_speech_reply_generation(
        model, codec_model, tokenizer, records, repetition_penalty, "./tts_outputs", save_name_fn
    )
