from typing import Any

import torch
from tqdm import tqdm

from slm.data.constants import (
    CODEC_EOS_ID,
    CODEC_PAD_ID,
    CODEC_VOCAB_PADDED,
    TEXT_EOS_ID,
    TEXT_PAD_ID,
    offset_codec_token,
)

# `SLMForCausalLM` returns logits as a (text_logits, codec_logits) tuple over 8 parallel token
# streams, which `transformers.GenerationMixin.generate()` cannot decode on its own (it assumes
# a single (batch, seq, vocab) logits tensor). These step_*/generate_* functions are the
# hand-rolled replacement: each step runs one forward pass and manually argmaxes every stream.


def step_text_only(
    model,
    input_ids,
    speech_features=None,
    speech_spans=None,
    past_key_values=None,
    **kwargs: Any,
):
    if past_key_values is None:
        outputs = model(
            input_ids=input_ids,
            speech_features=speech_features,
            speech_spans=speech_spans,
            past_key_values=None,
            use_cache=True,
        )
    else:
        outputs = model(
            input_ids=input_ids,
            past_key_values=past_key_values,
            use_cache=True,
        )
    lt, la = outputs.logits  ## lt logit shape (1, xxx, 152000)
    past_key_values = outputs.past_key_values
    logits = lt[0, -1]
    next_t = torch.argmax(logits, dim=-1)
    return next_t, past_key_values


def apply_repetition_penalty(logits, history_ids, repetition_penalty):
    """Push the logits of already-generated tokens toward zero so they're less likely to repeat."""
    if repetition_penalty == 1.0:
        return logits

    # Only the already-generated tokens' scores need adjusting.
    score = torch.gather(logits, -1, history_ids)

    # Shrink positive scores, and push negative scores further negative.
    score = torch.where(
        score < 0, score * repetition_penalty, score / repetition_penalty
    )

    logits.scatter_(-1, history_ids, score)

    return logits


def step_paired(
    model,
    input_ids,
    speech_features=None,
    speech_spans=None,
    past_key_values=None,
    repetition_penalty: float = 1.2,
    codec_history: list = None,
    text_history: list = None,
    **kwargs: Any,
):
    if past_key_values is None:
        outputs = model(
            input_ids=input_ids,
            speech_features=speech_features,
            speech_spans=speech_spans,
            past_key_values=None,
            use_cache=True,
        )
    else:
        outputs = model(
            input_ids=input_ids,
            past_key_values=past_key_values,
            use_cache=True,
        )

    lt, la = outputs.logits
    logits_a = [la[..., CODEC_VOCAB_PADDED * i : CODEC_VOCAB_PADDED * (i + 1)] for i in range(7)]
    for i in range(7):
        logits_a[i] = logits_a[i][0].unsqueeze(0)
    logit_t = lt[1]
    logit_t = logit_t.reshape(1, logit_t.shape[0], logit_t.shape[1])
    logit_t = logit_t[0, -1]
    logit_t_next = logit_t

    if repetition_penalty != 1.0:
        device = logit_t_next.device

        # Discourage repeating text tokens already emitted.
        if text_history and text_history[0] is not None:
            text_history_ids = (
                torch.tensor(text_history, device=device).unsqueeze(0).long()
            )

            # apply_repetition_penalty wants a batch dim.
            logit_t_next = apply_repetition_penalty(
                logit_t_next.unsqueeze(0), text_history_ids, repetition_penalty
            ).squeeze(0)

        # Same, per codec stream.
        if codec_history and codec_history[0] is not None:
            for i in range(7):
                logit_a_next = logits_a[i][0, -1]

                codec_history_ids = (
                    torch.tensor(codec_history[i], device=device)
                    .unsqueeze(0)
                    .long()
                )

                penalized_logit = apply_repetition_penalty(
                    logit_a_next.unsqueeze(0), codec_history_ids, repetition_penalty
                ).squeeze(0)

                logits_a[i][0, -1] = penalized_logit

    next_audio_tokens = [torch.argmax(logit_a[0, -1], dim=-1) for logit_a in logits_a]
    next_t = torch.argmax(logit_t, dim=-1)
    return next_audio_tokens, next_t, outputs.past_key_values


@torch.inference_mode()
def generate_transcript(
    model,
    input_ids,
    speech_features,
    speech_spans,
    temperature: float = 1.0,
    max_total_tokens: int = 2048,
    text_eos_id=TEXT_EOS_ID,
) -> torch.Tensor:
    T = input_ids[0].size(1)
    device = input_ids[0].device

    output = []
    token_T, past_kv = step_text_only(
        model,
        input_ids,
        speech_features,
        speech_spans,
    )
    output.append(token_T.clone().tolist())
    for _ in range(2, max_total_tokens - T + 1):
        model_input_ids = []
        for i in range(7):
            model_input_ids.append(
                torch.tensor([offset_codec_token(CODEC_PAD_ID, i)])
                .view(1, -1)
                .to(torch.int32)
                .to(device)
            )
        model_input_ids.append(token_T.clone().view(1, -1).to(torch.int32).to(device))
        model_input_ids = torch.cat(model_input_ids, dim=1).unsqueeze(-1)
        token_T, past_kv = step_text_only(model, model_input_ids, None, None, past_kv)
        if token_T == text_eos_id:
            break
        output.append(token_T.clone().tolist())
    return output


@torch.inference_mode()
def generate_speech_reply_paired(
    model,
    input_ids,
    speech_features,
    speech_spans,
    temperature: float = 1.0,
    repetition_penalty: float = 1.2,
    max_total_tokens: int = 2048,
    text_eos_id=TEXT_EOS_ID,
    codec_eos_id=CODEC_EOS_ID,
    text_pad_id=TEXT_PAD_ID,
):
    T = input_ids[0].size(1)
    device = input_ids[0].device

    list_output = [[] for i in range(8)]

    # 7 lists for codec-stream history (one per codebook) and 1 for text history, used by
    # the repetition penalty above.
    codec_history = [[] for _ in range(7)]
    text_history = []

    tokens_A, token_T, past_kv = step_paired(
        model,
        input_ids,
        speech_features,
        speech_spans,
        None,
        repetition_penalty=repetition_penalty,
        codec_history=codec_history,
        text_history=text_history,
    )

    for i in range(7):
        list_output[i].append(tokens_A[i].clone().tolist())
        codec_history[i].append(tokens_A[i].item())
    list_output[7].append(token_T.clone().tolist())
    text_history.append(token_T.item())

    model_input_ids = [[] for i in range(8)]
    for i in range(7):
        model_input_ids[i].append(
            offset_codec_token(tokens_A[i].clone(), i).view(1, -1).to(torch.int32).to(device)[0]
        )
        model_input_ids[i].append(torch.tensor([offset_codec_token(CODEC_PAD_ID, i)], device=device))
        model_input_ids[i] = torch.stack(model_input_ids[i])
    model_input_ids[-1].append(token_T.clone().to(torch.int32))
    model_input_ids[-1].append(token_T.clone().to(torch.int32))
    model_input_ids[-1] = torch.stack(model_input_ids[-1]).reshape(2, 1)
    model_input_ids = torch.cat(model_input_ids, dim=1).reshape(2, 8, 1)

    text_end = False
    for _ in tqdm(range(2, max_total_tokens - T + 1)):
        tokens_A, token_T, past_kv = step_paired(
            model,
            model_input_ids,
            None,
            None,
            past_kv,
            repetition_penalty=repetition_penalty,
            codec_history=codec_history,
            text_history=text_history,
        )
        if text_end:
            token_T = torch.tensor([text_pad_id], device=device)

        if tokens_A[-1] == codec_eos_id:
            break
        if token_T == text_eos_id:
            text_end = True

        for i in range(7):
            list_output[i].append(tokens_A[i].clone().tolist())
            codec_history[i].append(tokens_A[i].item())
        list_output[7].append(token_T.clone().tolist())
        # Only track text history while it wasn't padded due to text_end.
        if not text_end:
            text_history.append(token_T.item())

        model_input_ids = [[] for i in range(8)]
        for i in range(7):
            model_input_ids[i].append(
                offset_codec_token(tokens_A[i].clone(), i)
                .view(1, -1)
                .to(torch.int32)
                .to(device)[0]
            )
            model_input_ids[i].append(
                torch.tensor([offset_codec_token(CODEC_PAD_ID, i)], device=device)
            )
            model_input_ids[i] = torch.stack(model_input_ids[i])
        model_input_ids[-1].append(token_T.clone().to(torch.int32))
        model_input_ids[-1].append(token_T.clone().to(torch.int32))
        model_input_ids[-1] = torch.stack(model_input_ids[-1]).reshape(2, 1)
        model_input_ids = torch.cat(model_input_ids, dim=1).reshape(2, 8, 1)

    return list_output
