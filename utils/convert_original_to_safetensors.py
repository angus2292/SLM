"""Convert the original litgpt checkpoint into an SLM safetensors checkpoint.

The output directory loads with
    AutoModelForCausalLM.from_pretrained(out_dir, trust_remote_code=True)
and is what inference.py expects for --model_name_or_path.

The original ships only the LLM + whisper adapter (lit_model.pth); the Whisper-small encoder is
taken from --whisper and stored in the same file so the checkpoint is self-contained.

Usage:
    python utils/convert_original_to_safetensors.py --src original --out model/slm [--dtype bf16]
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
import yaml
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from slm.models import SLMConfig, SLMForCausalLM  # noqa: E402

MODEL_CODE_FILES = ["configuration_slm.py", "modeling_slm.py", "adapter.py"]
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json"]
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
DTYPE_NAMES = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}
NUM_CODEBOOKS = 7
QWEN2_BOS_ID, QWEN2_EOS_ID = 151643, 151645


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=REPO_ROOT / "original",
                    help="Original checkpoint directory with lit_model.pth and model_config.yaml")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "model" / "slm", help="Output directory")
    ap.add_argument("--dtype", choices=sorted(DTYPES), default="bf16", help="Stored weight dtype")
    ap.add_argument("--whisper", default="openai/whisper-small",
                    help="HF Whisper checkpoint for the speech encoder (the original uses whisper 'small')")
    ap.add_argument("--force", action="store_true", help="Overwrite a non-empty output directory")
    return ap.parse_args()


def build_config(lit: dict, whisper_path: str, whisper_config: dict, dtype: str) -> SLMConfig:
    if lit.get("post_adapter"):
        raise ValueError("post_adapter checkpoints are not supported (SLM reads codec logits from lm_head)")
    if lit.get("mlp_class_name") != "LLaMAMLP" or lit.get("norm_class_name") != "RMSNorm":
        raise ValueError("expected a Qwen2-style litgpt config (LLaMAMLP + RMSNorm)")
    if lit["n_embd"] != lit["n_head"] * lit["head_size"]:
        raise ValueError("n_embd must equal n_head * head_size")
    if lit["audio_vocab_size"] * NUM_CODEBOOKS != lit["cat_audio_vocab_size"]:
        raise ValueError("cat_audio_vocab_size must be 7 x audio_vocab_size")
    if lit["text_vocab_size"] + lit["cat_audio_vocab_size"] != lit["padded_vocab_size"]:
        raise ValueError("padded_vocab_size must be text_vocab_size + cat_audio_vocab_size")

    return SLMConfig(
        vocab_size=lit["padded_vocab_size"],
        hidden_size=lit["n_embd"],
        intermediate_size=lit["intermediate_size"],
        num_hidden_layers=lit["n_layer"],
        num_attention_heads=lit["n_head"],
        num_key_value_heads=lit["n_query_groups"],
        max_position_embeddings=131072,
        max_window_layers=lit["n_layer"],
        rms_norm_eps=lit["norm_eps"],
        rope_theta=float(lit["rope_base"]),
        sliding_window=None,
        use_sliding_window=False,
        tie_word_embeddings=False,
        bos_token_id=QWEN2_BOS_ID,
        eos_token_id=QWEN2_EOS_ID,
        text_vocab_padded=lit["text_vocab_size"],
        codec_vocab_size=lit["cat_audio_vocab_size"],
        num_codebooks=NUM_CODEBOOKS,
        speech_head_layers=0,
        speech_encoder_path=whisper_path,
        speech_encoder_config=whisper_config,
        fuse_speech_into_text_stream=False,  # the original writes speech features to the codec streams only
        torch_dtype=DTYPE_NAMES[dtype],
        architectures=["SLMForCausalLM"],
        auto_map={
            "AutoConfig": "configuration_slm.SLMConfig",
            "AutoModelForCausalLM": "modeling_slm.SLMForCausalLM",
        },
    )


def split_qkv(fused: torch.Tensor, n_head: int, n_groups: int, head_size: int):
    """litgpt stores qkv grouped per KV head: [group][q_per_kv q heads, 1 k, 1 v][head_size]."""
    q_per_kv = n_head // n_groups
    tail = fused.shape[1:]  # (in_features,) for weights, () for biases
    grouped = fused.reshape(n_groups, q_per_kv + 2, head_size, *tail)
    q = grouped[:, :q_per_kv].reshape(n_head * head_size, *tail)
    k = grouped[:, q_per_kv].reshape(n_groups * head_size, *tail)
    v = grouped[:, q_per_kv + 1].reshape(n_groups * head_size, *tail)
    return q, k, v


def convert_lit_weights(sd: dict, lit: dict) -> dict:
    out = {}
    used = set()

    def take(key):
        used.add(key)
        return sd[key]

    out["decoder.embed_tokens.weight"] = take("transformer.wte.weight")
    out["decoder.norm.weight"] = take("transformer.ln_f.weight")
    out["lm_head.weight"] = take("lm_head.weight")
    for src, dst in [("fc_1", "gate_proj"), ("fc_2", "up_proj"), ("proj", "down_proj")]:
        out[f"fuser.audio_adapter.{dst}.weight"] = take(f"whisper_adapter.{src}.weight")

    for i in range(lit["n_layer"]):
        s, d = f"transformer.h.{i}", f"decoder.layers.{i}"
        out[f"{d}.input_layernorm.weight"] = take(f"{s}.norm_1.weight")
        out[f"{d}.post_attention_layernorm.weight"] = take(f"{s}.norm_2.weight")
        for kind in ("weight", "bias"):
            q, k, v = split_qkv(take(f"{s}.attn.attn.{kind}"), lit["n_head"], lit["n_query_groups"], lit["head_size"])
            out[f"{d}.self_attn.q_proj.{kind}"] = q
            out[f"{d}.self_attn.k_proj.{kind}"] = k
            out[f"{d}.self_attn.v_proj.{kind}"] = v
        out[f"{d}.self_attn.o_proj.weight"] = take(f"{s}.attn.proj.weight")
        out[f"{d}.mlp.gate_proj.weight"] = take(f"{s}.mlp.fc_1.weight")
        out[f"{d}.mlp.up_proj.weight"] = take(f"{s}.mlp.fc_2.weight")
        out[f"{d}.mlp.down_proj.weight"] = take(f"{s}.mlp.proj.weight")

    leftover = sorted(set(sd) - used)
    if leftover:
        raise ValueError(f"unconverted tensors in lit_model.pth: {leftover[:10]}")
    return out


def load_whisper_encoder(whisper_path: str):
    from transformers import WhisperForConditionalGeneration

    whisper = WhisperForConditionalGeneration.from_pretrained(whisper_path, torch_dtype=torch.float32)
    encoder = whisper.get_encoder()
    weights = {f"fuser.speech_encoder.{k}": v for k, v in encoder.state_dict().items()}
    return weights, encoder.config.to_dict()


def check_against_model(config: SLMConfig, tensors: dict):
    """Build SLMForCausalLM on the meta device and require an exact key/shape match."""
    with torch.device("meta"):
        model = SLMForCausalLM(config)
    expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    got = {k: tuple(v.shape) for k, v in tensors.items()}
    missing = sorted(set(expected) - set(got))
    unexpected = sorted(set(got) - set(expected))
    wrong = sorted(k for k in set(expected) & set(got) if expected[k] != got[k])
    if missing or unexpected or wrong:
        raise ValueError(
            f"state dict mismatch: missing={missing[:10]} unexpected={unexpected[:10]} "
            f"shape={[(k, got[k], expected[k]) for k in wrong[:10]]}"
        )


def convert():
    args = parse_args()
    src, out = args.src, args.out
    if out.exists() and any(out.iterdir()) and not args.force:
        sys.exit(f"{out} is not empty; pass --force to overwrite")

    lit = yaml.safe_load((src / "model_config.yaml").read_text())
    print(f"Loading {src / 'lit_model.pth'}")
    lit_sd = torch.load(src / "lit_model.pth", map_location="cpu", weights_only=True, mmap=True)

    print(f"Loading speech encoder from {args.whisper}")
    encoder_weights, whisper_config = load_whisper_encoder(args.whisper)

    config = build_config(lit, args.whisper, whisper_config, args.dtype)
    tensors = convert_lit_weights(lit_sd, lit)
    tensors.update(encoder_weights)
    check_against_model(config, tensors)

    dtype = DTYPES[args.dtype]
    tensors = {k: v.to(dtype).contiguous() for k, v in tensors.items()}

    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, out / "model.safetensors", metadata={"format": "pt"})
    config_dict = config.to_dict()
    (out / "config.json").write_text(json.dumps(config_dict, indent=2, sort_keys=True) + "\n")
    for name in MODEL_CODE_FILES:
        shutil.copy2(REPO_ROOT / "slm" / "models" / name, out / name)
    for name in TOKENIZER_FILES:
        shutil.copy2(src / name, out / name)

    n_params = sum(t.numel() for t in tensors.values())
    print(f"Wrote {len(tensors)} tensors ({n_params / 1e6:.1f}M params, {args.dtype}) to {out}")


if __name__ == "__main__":
    convert()
