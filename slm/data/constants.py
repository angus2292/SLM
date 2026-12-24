import numpy as np

TEXT_VOCAB_SIZE = 151936
TEXT_SPECIAL_TOKENS = 64
TEXT_VOCAB_PADDED = TEXT_VOCAB_SIZE + TEXT_SPECIAL_TOKENS

CODEC_VOCAB_SIZE = 4096
CODEC_SPECIAL_TOKENS = 64
CODEC_VOCAB_PADDED = CODEC_VOCAB_SIZE + CODEC_SPECIAL_TOKENS

TEXT_EOS_ID = TEXT_VOCAB_SIZE  # "<|end_of_text|>"
TEXT_PAD_ID = TEXT_VOCAB_SIZE + 1  # "<|pad_of_text|>"
TEXT_BOS_ID = TEXT_VOCAB_SIZE + 2  # "<|begin_of_text|>"
TEXT_ANSWER_ID = TEXT_VOCAB_SIZE + 3  # "<|answer_of_text|>"
TEXT_ASR_TASK_ID = TEXT_VOCAB_SIZE + 4  # "<|asr|>"
TEXT_TTS_TASK_ID = TEXT_VOCAB_SIZE + 5  # "<|tts|>"

CODEC_EOS_ID = CODEC_VOCAB_SIZE  # <|end_of_audio_%d|>
CODEC_PAD_ID = CODEC_VOCAB_SIZE + 1  # <|pad_of_audio_%d|>
CODEC_BOS_ID = CODEC_VOCAB_SIZE + 2  # <|begin_of_audio_%d|>
CODEC_ANSWER_ID = CODEC_VOCAB_SIZE + 3  # <|answer_of_audio_%d|>


def offset_codec_token(
    token, codebook, codebook_stride=CODEC_VOCAB_PADDED, text_offset=TEXT_VOCAB_PADDED
):
    return token + text_offset + codebook * codebook_stride


offset_codec_tokens = np.vectorize(offset_codec_token)
