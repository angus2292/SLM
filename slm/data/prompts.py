import numpy as np

from slm.data.constants import (
    CODEC_ANSWER_ID,
    CODEC_BOS_ID,
    CODEC_EOS_ID,
    CODEC_PAD_ID,
    TEXT_ANSWER_ID,
    TEXT_BOS_ID,
    TEXT_EOS_ID,
    TEXT_PAD_ID,
    offset_codec_token,
    offset_codec_tokens,
)


def build_text_to_speech_prompt(prompt_text, tokenizer, task_token_id):
    input_ids = []

    text_tokens = tokenizer.encode(prompt_text)
    text_length = len(text_tokens) + 2  # start and end tokens

    for layer in range(7):
        audio_sequence = [offset_codec_token(CODEC_PAD_ID, layer)] * text_length
        audio_sequence.append(offset_codec_token(CODEC_ANSWER_ID, layer))
        input_ids.append(audio_sequence)

    text_sequence = (
        [TEXT_BOS_ID] + text_tokens + [TEXT_EOS_ID] + [task_token_id]
    )
    input_ids.append(text_sequence)

    return np.array(input_ids)


def build_speech_to_text_prompt(num_frames, task_token_id):
    input_ids = []
    for layer in range(7):
        audio_sequence = [offset_codec_token(CODEC_BOS_ID, layer)]
        audio_sequence += [offset_codec_token(CODEC_PAD_ID, layer)] * num_frames
        audio_sequence += [
            (offset_codec_token(CODEC_EOS_ID, layer)),
            offset_codec_token(CODEC_PAD_ID, layer),
        ]
        input_ids.append(audio_sequence)

    text_sequence = (
        [TEXT_BOS_ID]
        + [TEXT_PAD_ID] * num_frames
        + [TEXT_EOS_ID]
        + [task_token_id]
    )
    input_ids.append(text_sequence)

    return np.array(input_ids)


def build_text_to_text_prompt(prompt_text, tokenizer):
    input_ids = []

    text_tokens = tokenizer.encode(prompt_text)
    text_length = len(text_tokens) + 3  # start, end and answer tokens

    for layer in range(7):
        audio_sequence = [offset_codec_token(CODEC_PAD_ID, layer)] * text_length
        input_ids.append(audio_sequence)

    text_sequence = (
        [TEXT_BOS_ID]
        + text_tokens
        + [TEXT_EOS_ID]
        + [TEXT_ANSWER_ID]
    )
    input_ids.append(text_sequence)

    return np.array(input_ids)


def build_speech_to_speech_prompt(num_frames):
    input_ids = []
    for layer in range(7):
        audio_sequence = [offset_codec_token(CODEC_BOS_ID, layer)]
        audio_sequence += [offset_codec_token(CODEC_PAD_ID, layer)] * num_frames
        audio_sequence += [
            (offset_codec_token(CODEC_EOS_ID, layer)),
            offset_codec_token(CODEC_ANSWER_ID, layer),
        ]
        input_ids.append(audio_sequence)

    text_sequence = (
        [TEXT_BOS_ID]
        + [TEXT_PAD_ID] * num_frames
        + [TEXT_EOS_ID]
        + [TEXT_ANSWER_ID]
    )
    input_ids.append(text_sequence)

    return np.array(input_ids)


def build_text_to_speech_prompt_pair(prompt_text, tokenizer, task_token_id):
    """Stacks two identical copies of `build_text_to_speech_prompt`, batch-shaped the same way
    `build_speech_to_speech_prompt_pair` is, so TTS can reuse `step_paired`'s batch=2 indexing.
    Unlike the SQA pair there's no reply-mode ambiguity to resolve (a TTS prompt always asks for
    speech), so both copies are the same prompt rather than two distinct variants."""
    single = build_text_to_speech_prompt(prompt_text, tokenizer, task_token_id)
    return np.stack([single, single])


def build_speech_to_speech_prompt_pair(num_frames):
    """Batch parallel decoding input: row 0 asks for a spoken reply (SQA format),
    row 1 for a text-only reply (SQA_TEXT format). Inference streams row 0's audio but feeds it
    row 1's text, so both rows must be trained formats."""
    return np.stack([
        build_speech_to_speech_prompt(num_frames),
        build_speech_to_text_prompt(num_frames, task_token_id=TEXT_ANSWER_ID),
    ])


def build_target_ids(reply_text, reply_codec_path, tokenizer):
    assert (
        reply_text is not None or reply_codec_path is not None
    ), "At least one of reply_text or reply_codec_path must be provided"

    audio_len = -1
    if reply_codec_path is not None:
        audio_sequence = np.fromfile(reply_codec_path, dtype=np.int16).reshape(7, -1)
        audio_sequence = np.hstack(
            [audio_sequence, np.array([CODEC_EOS_ID] * 7).reshape(7, 1)]
        )
        audio_len = audio_sequence.shape[1]

    text_len = -1
    if reply_text is not None:
        text_tokens = tokenizer.encode(reply_text)
        text_sequence = text_tokens + [TEXT_EOS_ID]
        text_len = len(text_sequence)

    if audio_len == -1:
        audio_sequence = np.full((7, text_len), CODEC_PAD_ID)

    elif text_len == -1:
        # Same EOS-then-PAD convention as SQA, which is what inference feeds back after EOS.
        text_sequence = [TEXT_EOS_ID] + [TEXT_PAD_ID] * (audio_len - 1)

    elif audio_len <= text_len:
        pad_length = text_len - audio_len
        audio_padding = np.full((7, pad_length), CODEC_PAD_ID)
        audio_sequence = np.concatenate([audio_sequence, audio_padding], axis=1)

    else:  # audio_len > text_len
        text_padding = [TEXT_PAD_ID] * (audio_len - text_len)
        text_sequence.extend(text_padding)

    text_sequence = np.array(text_sequence)[None, :]
    indices = np.indices(audio_sequence.shape)[0]
    audio_sequence = offset_codec_tokens(audio_sequence, indices)
    output_ids = np.concatenate([audio_sequence, text_sequence])

    return output_ids
