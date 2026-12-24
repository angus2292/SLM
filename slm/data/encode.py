from collections import defaultdict

import numpy as np
import torchaudio

from slm.data.audio import resample_to_16k
from slm.data.constants import TEXT_ANSWER_ID, TEXT_ASR_TASK_ID, TEXT_PAD_ID, TEXT_TTS_TASK_ID
from slm.data.prompts import (
    build_speech_to_speech_prompt,
    build_speech_to_text_prompt,
    build_target_ids,
    build_text_to_speech_prompt,
    build_text_to_text_prompt,
)

SPEECH_INPUT_TYPES = ("ASR", "SQA", "SQA_TEXT")
TEXT_ONLY_ANSWER_TYPES = ("ASR", "TQA", "SQA_TEXT")


def encode_example(record, tokenizer, device, train_codec_on_text_tasks=True):
    messages = record["messages"]
    stype = record["type"]

    ret = defaultdict(dict)
    waveform = None
    speech_span = None
    if stype in SPEECH_INPUT_TYPES:
        waveform, sample_rate = torchaudio.load(messages[0]["audio"])
        waveform = resample_to_16k(waveform, sample_rate, device)
        duration_ms = (len(waveform) / 16000) * 1000
        num_frames = int(duration_ms / 20) + 1
        speech_span = [1, num_frames]
        if num_frames > 1500:
            return {}

    match stype:
        case "TTS":
            input_ids = build_text_to_speech_prompt(
                messages[0]["content"],
                tokenizer,
                task_token_id=TEXT_TTS_TASK_ID,
            )
            output_ids = build_target_ids(
                reply_text=None, reply_codec_path=messages[1]["audio"], tokenizer=tokenizer
            )

        case "ASR":
            input_ids = build_speech_to_text_prompt(num_frames, task_token_id=TEXT_ASR_TASK_ID)
            output_ids = build_target_ids(
                reply_text=messages[1]["content"], reply_codec_path=None, tokenizer=tokenizer
            )

        case "TQA":
            input_ids = build_text_to_text_prompt(messages[0]["content"], tokenizer)
            output_ids = build_target_ids(
                reply_text=messages[1]["content"], reply_codec_path=None, tokenizer=tokenizer
            )

        case "SQA":
            input_ids = build_speech_to_speech_prompt(num_frames)
            output_ids = build_target_ids(
                reply_text=messages[1]["content"],
                reply_codec_path=messages[1]["audio"],
                tokenizer=tokenizer,
            )

        case "SQA_TEXT":
            # Speech question -> text-only answer: the second row of batch parallel decoding
            # (build_speech_to_speech_prompt_pair), whose text inference actually reads.
            input_ids = build_speech_to_text_prompt(num_frames, task_token_id=TEXT_ANSWER_ID)
            output_ids = build_target_ids(
                reply_text=messages[1]["content"], reply_codec_path=None, tokenizer=tokenizer
            )

        case _:
            raise ValueError(f"Unknown data type {stype!r}")

    labels = np.hstack([input_ids, output_ids])
    labels[:, : len(input_ids[0])] = -100
    # Inference forces TEXT_PAD after the text EOS, so the text stream never needs to predict it.
    labels[-1][labels[-1] == TEXT_PAD_ID] = -100
    if stype in TEXT_ONLY_ANSWER_TYPES and not train_codec_on_text_tasks:
        # No real codec answer here; build_target_ids only padded it with CODEC_PAD_ID, so ignore it.
        labels[:-1, input_ids.shape[1] :] = -100
    ret["input_ids"] = np.hstack([input_ids, output_ids])
    ret["labels"] = labels
    ret["waveform"] = waveform
    ret["speech_span"] = speech_span

    if ret["input_ids"].shape[1] > 2048:
        return {}

    return ret
