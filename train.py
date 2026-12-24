import importlib.util
from dataclasses import dataclass
from typing import Optional
import torch
import transformers
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    WhisperProcessor,
    set_seed,
)

from slm.callback import ThroughputCallback
from slm.data.collate import SpeechCollator
from slm.data.constants import TEXT_VOCAB_SIZE
from slm.data.dataset import SpeechDialogDataset
from trainer import SLMTrainer
from torch.utils.data import random_split

from peft import LoraConfig, get_peft_model, TaskType
from slm.quantization import (convert_linears_to_qat, ObserverFreezeCallback, QATOnlyTrainer, Q8BlockQATLinear)

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

# flash-attn isn't installed everywhere; fall back to sdpa (always available) rather than
# crashing at model load. Still overridable via --attn_implementation.
_DEFAULT_ATTN_IMPLEMENTATION = "flash_attention_2" if importlib.util.find_spec("flash_attn") else "sdpa"


@dataclass
class ModelOptions:
    model_name_or_path: str
    tokenizer_name_or_path: Optional[str] = None
    init_lm_path: Optional[str] = None
    use_fast_tokenizer: bool = True
    torch_dtype: str = "bfloat16"
    attn_implementation: str = _DEFAULT_ATTN_IMPLEMENTATION
    freeze_decoder: bool = True
    freeze_speech_head: bool = True
    freeze_speech_fuser: bool = False
    lora_r: Optional[int] = None
    lora_alpha: Optional[int] = None
    lora_dropout: Optional[float] = None
    enable_qat: bool = False
    text_loss_weight: float = 1.0

@dataclass
class DataOptions:
    data_config: str
    train_codec_on_text_tasks: bool = True
    eval_ratio: float = 0.05


@dataclass
class TrainOptions(transformers.TrainingArguments):
    speech_lr_scale: float = 1.0


def _freeze_rows(param, num_rows):
    """Zero-grad the first `num_rows` rows instead of detaching them, so `param` stays a
    single trainable leaf for DDP/ZeRO; SLMTrainer.create_optimizer must also zero its
    weight_decay or AdamW will still drift the frozen rows."""
    param.register_hook(lambda g: g.index_fill(0, torch.arange(num_rows, device=g.device), 0))
    param._slm_frozen_rows = num_rows


def main():
    parser = transformers.HfArgumentParser(
        (TrainOptions, ModelOptions, DataOptions)
    )
    train_opts, model_opts, data_opts = parser.parse_args_into_dataclasses()

    # speech_spans carry global batch indices and speech_features only has rows for audio examples,
    # so nn.DataParallel's per-row scatter hands each GPU mismatched inputs.
    if train_opts.n_gpu > 1:
        raise ValueError(
            "Multiple GPUs visible without a distributed launch (nn.DataParallel is unsupported). "
            "Use torchrun / scripts/train.sh, or set CUDA_VISIBLE_DEVICES to one GPU."
        )

    set_seed(train_opts.seed)

    if model_opts.tokenizer_name_or_path is None:
        model_opts.tokenizer_name_or_path = model_opts.model_name_or_path

    # load model and tokenizer
    config_kwargs = {
        "attn_implementation": model_opts.attn_implementation,
    }
    config = AutoConfig.from_pretrained(model_opts.model_name_or_path, trust_remote_code = True, **config_kwargs)

    torch_dtype = model_opts.torch_dtype
    
    model = AutoModelForCausalLM.from_pretrained(model_opts.model_name_or_path,  trust_remote_code = True,torch_dtype = torch_dtype, **config_kwargs)
    # Without this, save_pretrained() never copies modeling_slm.py/configuration_slm.py into
    # a checkpoint, so trainer.save_model() output can't reload via trust_remote_code=True
    # outside this environment's HF dynamic-module cache.
    model.config.text_loss_weight = model_opts.text_loss_weight
    model.register_for_auto_class("AutoModelForCausalLM")
    model.config.register_for_auto_class("AutoConfig")
    tokenizer_kwargs = {
        "use_fast": model_opts.use_fast_tokenizer,
    }
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_opts.tokenizer_name_or_path, **tokenizer_kwargs
    )
    feature_extractor = WhisperProcessor.from_pretrained(config.speech_encoder_path)
    
    checkpoint = None
    if train_opts.resume_from_checkpoint is not None:
        checkpoint = train_opts.resume_from_checkpoint

    # load pretrained weight
    if model_opts.init_lm_path:
        pretrained = AutoModelForCausalLM.from_pretrained(
            model_opts.init_lm_path, torch_dtype=torch_dtype
        ).state_dict()
        embed_tokens = pretrained.pop("model.embed_tokens.weight")
        lm_head = pretrained.pop("lm_head.weight")

        model.load_state_dict(pretrained, strict=False)
        model.get_input_embeddings().weight.data[:TEXT_VOCAB_SIZE] = embed_tokens
        model.get_output_embeddings().weight.data[:TEXT_VOCAB_SIZE] = lm_head

    # freeze
    ## core decoder + speech encoder
    if model_opts.freeze_decoder:
        for name, param in model.named_parameters():
            if "speech_encoder" in name:
                param.requires_grad_(False)
            elif name.startswith("decoder."):
                if "embed_tokens" in name:
                    _freeze_rows(param, TEXT_VOCAB_SIZE)
                else:
                    param.requires_grad_(False)
            elif "lm_head" in name:  # lm_head and speech_lm_head
                _freeze_rows(param, TEXT_VOCAB_SIZE)
    ## input adapter (speech -> text embedding space)
    if model_opts.freeze_speech_fuser:
        for param in model.fuser.parameters():
            param.requires_grad = False

    ## output adapter (speech generation head, only exists when speech_head_layers > 0)
    if model_opts.freeze_speech_head and model.speech_head is not None:
        for param in model.speech_head.parameters():
            param.requires_grad = False
    if model_opts.lora_r and model_opts.lora_alpha:
        target_modules = []
        for name, module in model.fuser.audio_adapter.named_modules():
            if isinstance(module, (torch.nn.Linear, torch.nn.Embedding, torch.nn.Conv2d)):
                target_modules.append(name)
        for name, module in model.decoder.named_modules():
            if isinstance(module, (torch.nn.Linear, torch.nn.Embedding, torch.nn.Conv2d)):
                target_modules.append(name)
                
        config = LoraConfig(
            r=model_opts.lora_r,
            task_type=TaskType.CAUSAL_LM,
            target_modules=target_modules,
            lora_alpha=model_opts.lora_alpha,
            lora_dropout=model_opts.lora_dropout,
            use_dora=True,
        )
        model = get_peft_model(model, config)
        model.print_trainable_parameters()
        
    ## You should put this into training args for peft.
    train_opts.label_names = ['labels']

    if model_opts.enable_qat:
        # 1. Put the model in training mode
        model.train()
        # 2. Insert QAT modules (skipping sensitive layers)
        model = convert_linears_to_qat(model)

        # 3. Freeze all non-QAT parameters (critical!)
        # We only want to train Linear weights to adapt to quantization, without changing the audio encoder or LayerNorm
        for name, param in model.named_parameters():
            if "weight_quantizer" in name:
                # QAT statistics (scale/zero point): updated by the observer, not by gradients
                param.requires_grad = False 
            elif isinstance(model.get_submodule(name.rsplit('.', 1)[0]), Q8BlockQATLinear) and "weight" in name:
                # Only the QAT Linear weights are fine-tuned
                param.requires_grad = True
            else:
                # Freeze everything else (including lm_head, speech_encoder, layernorm)
                param.requires_grad = False
        
        # Verify trainable params
        # trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        # print(f"Trainable parameters: {trainable_params}")
        
    # load data    
    dataset = SpeechDialogDataset(
        data_opts.data_config,
        tokenizer=tokenizer,
        train_codec_on_text_tasks=data_opts.train_codec_on_text_tasks,
    )
    
    total_size = len(dataset)
    # At least 1 eval example whenever eval_ratio > 0, so small datasets don't round down to 0.
    eval_size = max(1, int(total_size * data_opts.eval_ratio)) if data_opts.eval_ratio > 0 else 0
    train_size = total_size - eval_size
    
    train_dataset, eval_dataset = random_split(
        dataset, 
        lengths=[train_size, eval_size],
        generator=torch.Generator().manual_seed(42) 
    )


    # Otherwise HF Trainer never completes an accumulation window and silently trains nothing.
    micro_batches_per_rank = -(-train_size // (train_opts.world_size * train_opts.per_device_train_batch_size))
    if micro_batches_per_rank < train_opts.gradient_accumulation_steps:
        raise ValueError(
            f"Only {micro_batches_per_rank} micro-batches per rank per epoch, fewer than "
            f"gradient_accumulation_steps={train_opts.gradient_accumulation_steps}; lower it or add data."
        )

    data_collator = SpeechCollator(
        pad_token_id=tokenizer.pad_token_id, feature_extractor=feature_extractor
    )

    if model_opts.enable_qat:
        # 5. Initialize the Trainer
        total_steps = len(train_dataset) // train_opts.per_device_train_batch_size
        qat_callback = ObserverFreezeCallback(planned_steps=total_steps, frozen_tail_ratio=0.2)

        trainer = QATOnlyTrainer(
            model=model,
            args=train_opts,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            processing_class=tokenizer,
            callbacks=[qat_callback],
        )

    else:
        trainer = SLMTrainer(
            model=model,
            args=train_opts,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            processing_class=tokenizer,
            callbacks=[ThroughputCallback()],
        )
    
    trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_model()


if __name__ == "__main__":
    main()
