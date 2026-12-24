import os

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

from slm.quantization import Q8BlockQATLinear, convert_linears_to_qat


@torch.no_grad()
def bake_q8_block_qat(model, out_file):
    print(f"Baking Q8 block-quantized weights to {out_file}...")
    model.eval()
    state_dict = model.state_dict()

    for name, module in model.named_modules():
        if isinstance(module, Q8BlockQATLinear):
            # module(x) can't be used here; we fake-quantize the weight itself, which
            # returns w + (w_recon - w).detach(), numerically equal to the dequantized weight.
            state_dict[f"{name}.weight"] = module.weight_quantizer(module.weight).to(torch.float16)

    for key in [k for k in state_dict if "weight_quantizer" in k]:
        del state_dict[key]  # already baked into the weight above; GGUF doesn't need these

    save_file(state_dict, out_file)
    print("Done!")


if __name__ == "__main__":
    # Base model: only its structure is needed, since the QAT checkpoint overwrites the weights.
    base_model_path = os.environ.get("BASE_MODEL_PATH", "model/slm")
    qat_checkpoint = os.environ.get("QAT_CHECKPOINT", "trainer_output/checkpoint-1/model.safetensors")
    output_path = os.environ.get("OUTPUT_PATH", "model/slm_baked/model.safetensors")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    print(f"1. Loading base model structure from {base_model_path}...")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map="cpu",  # baking is cheap; avoid burning VRAM on it
    )

    print("2. Converting Linear layers to the QAT structure used during training...")
    model = convert_linears_to_qat(model)

    print(f"3. Loading QAT checkpoint from {qat_checkpoint}...")
    state_dict = load_file(qat_checkpoint) if qat_checkpoint.endswith(".safetensors") else (
        torch.load(qat_checkpoint, map_location="cpu")
    )
    state_dict = state_dict.get("state_dict", state_dict)  # Lightning vs. HF Trainer format
    # Strip torch.compile / DDP wrapper prefixes so keys match the plain model.
    state_dict = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in state_dict.items()}

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"Load complete. Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}")

    print("4. Baking and exporting...")
    bake_q8_block_qat(model, output_path)
