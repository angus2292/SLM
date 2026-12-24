import argparse
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def merge_adapter():
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into original model")
    parser.add_argument("base_model", help="The base model the adapter was trained on.")
    parser.add_argument("adapter", help="The trained LoRA adapter.")
    parser.add_argument("output_dir", help="Where to save the merged model.")
    args = parser.parse_args()

    base_model = AutoModelForCausalLM.from_pretrained(args.base_model,
                                                      trust_remote_code = True,
                                                      torch_dtype = "bfloat16")
    # Without this, save_pretrained() never copies modeling_slm.py/configuration_slm.py, so the
    # merged model can't reload via trust_remote_code=True outside this env's HF dynamic-module cache.
    base_model.register_for_auto_class("AutoModelForCausalLM")
    base_model.config.register_for_auto_class("AutoConfig")

    # Load LoRA adapter on top
    model = PeftModel.from_pretrained(base_model, args.adapter)

    # Merge adapter weights into base model
    model = model.merge_and_unload()

    # Save the merged model and its tokenizer
    model.save_pretrained(args.output_dir)
    AutoTokenizer.from_pretrained(args.base_model).save_pretrained(args.output_dir)

if __name__ == "__main__":
    merge_adapter()