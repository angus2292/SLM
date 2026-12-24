from dataclasses import dataclass
from functools import partial
from typing import Optional, Union

import torch
from torch import nn
from transformers import WhisperConfig, WhisperForConditionalGeneration
from transformers.models.whisper.modeling_whisper import WhisperEncoder
from transformers.cache_utils import (
    Cache,
    DynamicCache,
    SlidingWindowCache,
    StaticCache,
)
from transformers.generation import GenerationMixin
from transformers.modeling_attn_mask_utils import AttentionMaskConverter
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)
from transformers.modeling_utils import PreTrainedModel
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2Model, Qwen2DecoderLayer, Qwen2RMSNorm, Qwen2RotaryEmbedding
)
from transformers.processing_utils import Unpack
from transformers.utils import can_return_tuple, logging
from .configuration_slm import SLMConfig
from .adapter import AudioAdapter

logger = logging.get_logger(__name__)


@dataclass
class SLMCausalLMOutputWithPast(CausalLMOutputWithPast):
    """`CausalLMOutputWithPast` plus the two loss components, for logging.

    `loss = text_loss + codec_loss`, where `codec_loss` is the sum of the per-codebook losses.
    """

    text_loss: Optional[torch.FloatTensor] = None
    codec_loss: Optional[torch.FloatTensor] = None


def _shifted_stream_loss(logits, labels):
    """Next-token cross entropy for one stream, averaged over its own non-ignored (-100) labels.

    Returns a zero that is still attached to the graph when the stream has no valid labels,
    so every rank runs the same backward graph under DDP/DeepSpeed.
    """
    shift_logits = logits[..., :-1, :]
    shift_labels = labels[..., 1:].to(logits.device)
    if not (shift_labels != -100).any():
        return shift_logits.sum() * 0.0
    return nn.functional.cross_entropy(
        shift_logits.float().reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        ignore_index=-100,
    )

class SLMPreTrainedModel(PreTrainedModel):
    config_class = SLMConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen2DecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn_2 = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _supports_cache_class = True
    _supports_quantized_cache = True
    _supports_static_cache = True
    _supports_attention_backend = True

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

def _build_speech_encoder(config: SLMConfig) -> WhisperEncoder:
    """Build the Whisper encoder from the embedded config, or download it if no config is embedded."""
    if config.speech_encoder_config is not None:
        whisper_config = WhisperConfig(**config.speech_encoder_config)
        whisper_config._attn_implementation = config._attn_implementation
        return WhisperEncoder(whisper_config).to(config.torch_dtype or torch.float32)

    encoder = WhisperForConditionalGeneration.from_pretrained(
        config.speech_encoder_path,
        torch_dtype=config.torch_dtype,
        attn_implementation=config._attn_implementation,
    ).get_encoder()
    # Embed the encoder config so the saved checkpoint is self-contained.
    config.speech_encoder_config = encoder.config.to_dict()
    return encoder


class SpeechEmbeddingFuser(nn.Module):
    """Writes projected speech features into the token embeddings, then averages the streams."""

    def __init__(self, config: SLMConfig):
        super().__init__()
        self.fuse_into_text_stream = config.fuse_speech_into_text_stream
        self.speech_encoder = _build_speech_encoder(config)
        self.audio_adapter = AudioAdapter(
            self.speech_encoder.config.d_model,
            config.hidden_size,
            config.intermediate_size,
        )

    def forward(
        self,
        inputs_embeds: torch.FloatTensor,
        speech_features: Optional[torch.FloatTensor] = None,
        speech_spans: Optional[torch.LongTensor] = None,
    ):
        batch_size, num_streams, seq_len, _ = inputs_embeds.shape
        # The text stream is the last one.
        target_streams = num_streams if self.fuse_into_text_stream else num_streams - 1

        if speech_features is not None:
            with torch.no_grad():
                # The collator emits fp32 features; don't rely on autocast to match the encoder dtype.
                speech_features = speech_features.to(self.speech_encoder.dtype)
                speech_embeds = self.speech_encoder(speech_features).last_hidden_state

            speech_embeds = self.audio_adapter(speech_embeds)

            for speech_embed, span in zip(speech_embeds, speech_spans):
                batch_idx, start_idx, num_frames = span
                if not (0 <= batch_idx < batch_size and 0 <= start_idx < seq_len):
                    raise IndexError("speech_spans out of range")

                inputs_embeds[batch_idx, :target_streams, start_idx : start_idx + num_frames] = (
                    speech_embed[:num_frames].unsqueeze(0).expand(target_streams, -1, -1)
                )

        elif self.training:
            # Fake run to ensure consistent forward graph across ranks
            dummy_speech_embed = self.audio_adapter(
                torch.zeros(
                    1,
                    1,
                    self.speech_encoder.config.d_model,
                    dtype=inputs_embeds.dtype,
                    device=inputs_embeds.device,
                )
            )
            inputs_embeds[:, :, 1:2] += (
                dummy_speech_embed.expand(batch_size, num_streams, -1, -1) * 0.0
            )

        return inputs_embeds.mean(dim=1)


class SLMDecoder(Qwen2Model):
    @can_return_tuple
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **flash_attn_kwargs: Unpack[FlashAttentionKwargs],
    ) -> BaseModelOutputWithPast:
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You must specify exactly one of input_ids or inputs_embeds"
            )

        if self.gradient_checkpointing and self.training and use_cache:
            logger.warning_once(
                "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`."
            )
            use_cache = False

        # TODO (joao): remove this exception in v4.56 -- it exists for users that try to pass a legacy cache
        if not isinstance(past_key_values, (type(None), Cache)):
            raise ValueError(
                "The `past_key_values` should be either a `Cache` object or `None`."
            )

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()

        if cache_position is None:
            past_seen_tokens = (
                past_key_values.get_seq_length() if past_key_values is not None else 0
            )
            cache_position = torch.arange(
                past_seen_tokens,
                past_seen_tokens + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        causal_mask = self._update_causal_mask(
            attention_mask,
            inputs_embeds,
            cache_position,
            past_key_values,
            output_attentions,
        )

        hidden_states = inputs_embeds

        # create position embeddings to be shared across the decoder layers
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None

        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    partial(decoder_layer.__call__, **flash_attn_kwargs),
                    hidden_states,
                    causal_mask,
                    position_ids,
                    past_key_values,
                    output_attentions,
                    use_cache,
                    cache_position,
                    position_embeddings,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_values,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                    **flash_attn_kwargs,
                )

            hidden_states = layer_outputs[0]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )

class SLMSpeechHead(SLMPreTrainedModel):
    def __init__(self, config: SLMConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        # SLMForCausalLM.forward shares one `past_key_values` cache between `self.decoder` and
        # this module. Cache entries are keyed by `layer_idx`, so these layers must use indices
        # past the decoder's own (0..num_hidden_layers-1) or they'd overwrite the decoder's KV
        # cache entries instead of getting their own.
        self.layers = nn.ModuleList(
            [
                Qwen2DecoderLayer(config, config.num_hidden_layers + layer_idx)
                for layer_idx in range(config.speech_head_layers)
            ]
        )
        self.norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen2RotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        # Initialize weights and apply final processing
        self.post_init()
        
    @can_return_tuple
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **flash_attn_kwargs: Unpack[FlashAttentionKwargs],
    ) -> BaseModelOutputWithPast:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if self.gradient_checkpointing and self.training and use_cache:
            logger.warning_once(
                "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`."
            )
            use_cache = False

        # TODO (joao): remove this exception in v4.56 -- it exists for users that try to pass a legacy cache
        if not isinstance(past_key_values, (type(None), Cache)):
            raise ValueError("The `past_key_values` should be either a `Cache` object or `None`.")

        if inputs_embeds is None:
            # This module has no embedding table of its own: it only ever consumes the shared
            # decoder's hidden states, handed down as `inputs_embeds` by SLMForCausalLM.forward.
            raise NotImplementedError(
                "SLMSpeechHead has no embed_tokens; call it with inputs_embeds, not input_ids."
            )

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        causal_mask = self._update_causal_mask(
            attention_mask, inputs_embeds, cache_position, past_key_values, output_attentions
        )

        hidden_states = inputs_embeds

        # create position embeddings to be shared across the decoder layers
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None

        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    partial(decoder_layer.__call__, **flash_attn_kwargs),
                    hidden_states,
                    causal_mask,
                    position_ids,
                    past_key_values,
                    output_attentions,
                    use_cache,
                    cache_position,
                    position_embeddings,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_values,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                    **flash_attn_kwargs,
                )

            hidden_states = layer_outputs[0]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )

    def _update_causal_mask(
        self,
        attention_mask: torch.Tensor,
        input_tensor: torch.Tensor,
        cache_position: torch.Tensor,
        past_key_values: Cache,
        output_attentions: bool = False,
    ):
        if self.config._attn_implementation == "flash_attention_2":
            if attention_mask is not None and past_key_values is not None:
                is_padding_right = attention_mask[:, -1].sum().item() != input_tensor.size()[0]
                if is_padding_right:
                    raise ValueError(
                        "You are attempting to perform batched generation with padding_side='right'"
                        " this may lead to unexpected behaviour for Flash Attention version of Qwen2. Make sure to "
                        " call `tokenizer.padding_side  = 'left'` before tokenizing the input. "
                    )
            if attention_mask is not None and 0.0 in attention_mask:
                return attention_mask
            return None

        # For SDPA, when possible, we will rely on its `is_causal` argument instead of its `attn_mask` argument, in
        # order to dispatch on Flash Attention 2. This feature is not compatible with static cache, as SDPA will fail
        # to infer the attention mask.
        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        using_static_cache = isinstance(past_key_values, StaticCache)
        using_sliding_window_cache = isinstance(past_key_values, SlidingWindowCache)

        # When output attentions is True, sdpa implementation's forward method calls the eager implementation's forward
        if (
            self.config._attn_implementation == "sdpa"
            and not (using_static_cache or using_sliding_window_cache)
            and not output_attentions
        ):
            if AttentionMaskConverter._ignore_causal_mask_sdpa(
                attention_mask,
                inputs_embeds=input_tensor,
                past_key_values_length=past_seen_tokens,
                sliding_window=self.config.sliding_window,
                is_training=self.training,
            ):
                return None

        dtype, device = input_tensor.dtype, input_tensor.device
        min_dtype = torch.finfo(dtype).min
        sequence_length = input_tensor.shape[1]
        # SlidingWindowCache or StaticCache
        if using_sliding_window_cache or using_static_cache:
            target_length = past_key_values.get_max_cache_shape()
        # DynamicCache or no cache
        else:
            target_length = (
                attention_mask.shape[-1]
                if isinstance(attention_mask, torch.Tensor)
                else past_seen_tokens + sequence_length + 1
            )

        # In case the provided `attention` mask is 2D, we generate a causal mask here (4D).
        # SLMSpeechHead extends SLMPreTrainedModel, not Qwen2Model, so it doesn't inherit this
        # staticmethod — call it straight off Qwen2Model instead of duplicating ~40 lines of masking logic.
        causal_mask = Qwen2Model._prepare_4d_causal_attention_mask_with_cache_position(
            attention_mask,
            sequence_length=sequence_length,
            target_length=target_length,
            dtype=dtype,
            device=device,
            cache_position=cache_position,
            batch_size=input_tensor.shape[0],
            config=self.config,
            past_key_values=past_key_values,
        )

        if (
            self.config._attn_implementation == "sdpa"
            and attention_mask is not None
            and attention_mask.device.type in ["cuda", "xpu"]
            and not output_attentions
        ):
            # Attend to all tokens in fully masked rows in the causal_mask, for example the relevant first rows when
            # using left padding. This is required by F.scaled_dot_product_attention memory-efficient attention path.
            # Details: https://github.com/pytorch/pytorch/issues/110213
            causal_mask = AttentionMaskConverter._unmask_unattended(causal_mask, min_dtype)

        return causal_mask
    
class SLMForCausalLM(SLMPreTrainedModel, GenerationMixin):
    # The loss is normalised per stream inside `forward`, so the Trainer must not rely on
    # `num_items_in_batch` and must apply its usual gradient-accumulation scaling.
    accepts_loss_kwargs = False

    _tp_plan = {"lm_head": "colwise_rep", "speech_lm_head": "colwise_rep"}
    _pp_plan = {
        "lm_head": (["hidden_states"], ["logits"]),
        "speech_lm_head": (["hidden_states"], ["logits"]),
    }

    def __init__(self, config):
        super().__init__(config)
        self.fuser = SpeechEmbeddingFuser(config)
        self.decoder = SLMDecoder(config)
        self.text_vocab_padded = config.text_vocab_padded
        self.num_codebooks = config.num_codebooks
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        # Extra codec-logit layers exist only when the config asks for them.
        if config.speech_head_layers > 0:
            self.speech_head = SLMSpeechHead(config)
            self.speech_lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        else:
            self.speech_head = None
            self.speech_lm_head = None

        self.speech_head_layers = config.speech_head_layers
        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.decoder.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    @can_return_tuple
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        speech_features: Optional[torch.FloatTensor] = None,
        speech_spans: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs,
    ) -> SLMCausalLMOutputWithPast:
        """`input_ids` has shape [batch, num_codebooks + 1, seq_len]; the last stream is text.

        Returns `logits` as a tuple `(text_logits, codec_logits)`.
        """
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )

        # The Trainer counts non-ignored labels over all 8 streams together and passes the total
        # as `num_items_in_batch`. Each stream is normalised by its own count below instead.
        kwargs.pop("num_items_in_batch", None)

        if self.training:
            # A cache has no use in a one-shot teacher-forced forward pass, and leaving it on
            # makes Qwen2Model auto-create an empty `DynamicCache`, which makes `_update_causal_mask`
            # think this is incremental generation and reject right-padded attention masks.
            use_cache = False

        inputs_embeds = self.decoder.embed_tokens(input_ids)
        inputs_embeds = self.fuser(inputs_embeds, speech_features, speech_spans)

        outputs: BaseModelOutputWithPast = self.decoder(
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state

        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = (
            slice(-logits_to_keep, None)
            if isinstance(logits_to_keep, int)
            else logits_to_keep
        )

        logits = self.lm_head(hidden_states[:, slice_indices, :])
        text_logits = logits[..., : self.text_vocab_padded]

        if self.speech_head is not None:
            speech_outputs: BaseModelOutputWithPast = self.speech_head(
                input_ids=None,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=hidden_states,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                cache_position=cache_position,
                **kwargs,
            )
            speech_hidden_states = speech_outputs.last_hidden_state
            logits = self.speech_lm_head(speech_hidden_states[:, slice_indices, :])

        codec_logits = logits[..., self.text_vocab_padded :]

        loss = text_loss = codec_loss = None
        if labels is not None:
            codec_labels = labels[..., :-1, :]  # [batch, num_codebooks, seq_len]
            text_labels = labels[..., -1, :]  # [batch, seq_len]

            text_loss = _shifted_stream_loss(text_logits, text_labels)

            codebook_size = self.config.codec_vocab_size // self.num_codebooks
            codec_loss = 0.0
            for i in range(self.num_codebooks):
                codebook_logits = codec_logits[
                    ..., i * codebook_size : (i + 1) * codebook_size
                ]
                raw = codec_labels[..., i, :]
                # Labels hold absolute vocab ids (text_vocab_padded + i * codebook_size + code).
                # Map them to 0..codebook_size-1 and keep -100 (prompt / padding) ignored.
                codebook_labels = torch.where(
                    raw == -100,
                    raw,
                    raw - self.text_vocab_padded - i * codebook_size,
                )
                codec_loss = codec_loss + _shifted_stream_loss(
                    codebook_logits, codebook_labels
                )

            # The codec side sums 7 per-codebook losses, so text is ~1/8 of the gradient at weight 1.0.
            loss = getattr(self.config, "text_loss_weight", 1.0) * text_loss + codec_loss

        return SLMCausalLMOutputWithPast(
            loss=loss,
            text_loss=None if text_loss is None else text_loss.detach(),
            codec_loss=None if codec_loss is None else codec_loss.detach(),
            logits=(text_logits, codec_logits),
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
