from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch

from slm.data.constants import CODEC_PAD_ID, offset_codec_token


def pad_sequences(
    tensors: list[torch.Tensor],
    padding_axis: int = 0,
    padding_value: int = 0,
    padding_side: str = "right",
    pad_to_multiple_of: Optional[int] = None,
) -> torch.Tensor:
    """
    Pads a list of tensors to the same shape along the first dimension.

    Args:
        tensors (`list[torch.Tensor]`):
            List of input tensors to pad.
        padding_value (`int`):
            Value to use for padding. Default is 0.
        padding_side (`str`):
            Side on which to add padding. Must be 'left' or 'right'. Default is 'right'.
        pad_to_multiple_of (`int`, *optional*, defaults to `None`):
            If set will pad the sequence to a multiple of the provided value.

    Returns:
        `torch.Tensor`:
            A single tensor containing the padded tensors.

    Examples:
        >>> import torch
        >>> pad_sequences([torch.tensor([1, 2, 3]), torch.tensor([4, 5])])
        tensor([[1, 2, 3],
                [4, 5, 0]])
        >>> pad_sequences([torch.tensor([[1, 2], [3, 4]]), torch.tensor([[5, 6]])])
        tensor([[[1, 2],
                [3, 4]],

                [[5, 6],
                [0, 0]]])
    """
    # Determine the maximum shape for each dimension
    output_shape = np.max([t.shape for t in tensors], 0).tolist()

    # Apply pad_to_multiple_of to the first (sequence) dimension
    if pad_to_multiple_of is not None:
        remainder = output_shape[padding_axis] % pad_to_multiple_of
        if remainder != 0:
            output_shape[padding_axis] += pad_to_multiple_of - remainder

    # Create an output tensor filled with the padding value
    output = torch.full(
        (len(tensors), *output_shape),
        padding_value,
        dtype=tensors[0].dtype,
        device=tensors[0].device,
    )

    for i, t in enumerate(tensors):
        if padding_side == "left":
            seq_start = output_shape[padding_axis] - t.shape[padding_axis]
        elif padding_side == "right":
            seq_start = 0
        else:
            raise ValueError("padding_side must be 'left' or 'right'")

        # Define the slices
        seq_slice = slice(seq_start, seq_start + t.shape[padding_axis])
        slices = tuple(slice(0, s) for s in t.shape[:padding_axis]) + (seq_slice,)
        output[i][slices] = t

    return output


@dataclass
class SpeechCollator:
    pad_token_id: int
    feature_extractor: Any
    pad_to_multiple_of: Optional[int] = None
    return_tensors: str = "pt"

    def __call__(self, examples):
        examples = [example for example in examples if example]
        input_ids = [torch.tensor(example["input_ids"]) for example in examples]
        labels = [torch.tensor(example["labels"]) for example in examples]
        waveforms = [example["waveform"] for example in examples]
        example_spans = [example["speech_span"] for example in examples]
        lengths = [ids.shape[1] for ids in input_ids]

        # Pad
        batch = {}
        batch["input_ids"] = pad_sequences(
            input_ids,
            padding_axis=1,
            padding_value=self.pad_token_id,
            padding_side="right",
            pad_to_multiple_of=self.pad_to_multiple_of,
        )
        # The 7 codec rows shouldn't be padded with the text pad id; overwrite each one's
        # padding tail with that codebook's own offset pad token instead.
        for layer in range(7):
            codec_pad_id = offset_codec_token(CODEC_PAD_ID, layer)
            for i, length in enumerate(lengths):
                batch["input_ids"][i, layer, length:] = codec_pad_id

        batch["labels"] = pad_sequences(
            labels,
            padding_axis=1,
            padding_value=-100,
            padding_side="right",
            pad_to_multiple_of=self.pad_to_multiple_of,
        )

        # Right-padding means no real token ever attends into the padding that follows it under
        # causal masking, but an explicit mask is still more correct and lets flash/sdpa attention
        # skip the padded keys outright.
        attention_mask = torch.zeros(
            batch["input_ids"].shape[0], batch["input_ids"].shape[2], dtype=torch.long
        )
        for i, length in enumerate(lengths):
            attention_mask[i, :length] = 1
        batch["attention_mask"] = attention_mask

        speech_spans = []
        waveform_list = []
        for batch_idx, (waveform, span) in enumerate(zip(waveforms, example_spans)):
            if waveform is None or span is None:
                continue
            start_idx, num_frames = span
            waveform_list.append(waveform)
            speech_spans.append((batch_idx, start_idx, num_frames))

        device = "cpu"

        speech_features = None
        if len(waveform_list):
            speech_features = self.feature_extractor(
                waveform_list,
                sampling_rate=16000,
                return_tensors="pt",
                device=device,
            ).input_features

        batch["speech_features"] = speech_features
        batch["speech_spans"] = speech_spans

        return batch
