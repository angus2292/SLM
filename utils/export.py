import os
import sys
import torch
import transformers
import yaml
from dataclasses import dataclass, field # Import the dataclass decorator and field
from typing import List

# inference.py lives at the repo root, one level up from this file.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from inference import ModelOptions
from slm.inference.tasks import build_model_and_processors


@dataclass
class OnnxExportOptions:
    """Arguments for the ONNX export configuration."""
    onnx_path: str = field(
        default="audio_projector_zh_f32.onnx",
        metadata={"help": "Path to save the exported ONNX model."}
    )
    input_names: List[str] = field(
        default_factory=lambda: ["audio_encoder_output"],
        metadata={"help": "Input names for the ONNX graph."}
    )
    output_names: List[str] = field(
        default_factory=lambda: ["projected_features"],
        metadata={"help": "Output names for the ONNX graph."}
    )

def extract_adapter_with_dummy_input(model, num_frames=500):
    """
    Pulls the audio adapter submodule out of the full model and builds a
    matching dummy tensor so it can be traced for ONNX export.

    Args:
        model: Full model instance; its fuser holds the audio submodules.
        num_frames (int): Sequence length to use for the synthetic input.

    Returns:
        tuple: (projector, dummy_input)
            projector (torch.nn.Module): The audio_adapter, moved to the target device.
            dummy_input (torch.Tensor): A randomly generated tensor sized to match it.
    """
    # Pick a device: GPU if one is available, otherwise fall back to CPU.
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Grab the adapter submodule and cast it to FP32 on that device, since
    # that's the precision the ONNX exporter expects.
    projector = model.fuser.audio_adapter.to(device).float()

    # Work out the encoder's feature width so the dummy tensor's last axis lines up.
    try:
        encoder_dim = model.fuser.speech_encoder.config.d_model
    except AttributeError:
        # d_model wasn't found at the expected config path.
        print("Warning: Could not dynamically find encoder_dim. Using default of 384.")
        encoder_dim = 384

    # Random tensor shaped (batch=1, frames, encoder_dim) to stand in for real audio features.
    dummy_input = torch.randn(
        1,
        num_frames,
        encoder_dim,
        dtype=torch.float32 # ONNX export wants float32 here
    ).to(device)
    
    return projector, dummy_input

def export_audio_adapter_onnx(model, onnx_opts: OnnxExportOptions):
    # Representative sequence length to use for the dummy trace input
    dummy_num_frames = 500
    prepared_model, dummy_input = extract_adapter_with_dummy_input(model, dummy_num_frames)
    
    onnx_path = onnx_opts.onnx_path
    input_names = onnx_opts.input_names
    output_names = onnx_opts.output_names

    try:
        torch.onnx.export(
            prepared_model,
            dummy_input,
            onnx_path, # <-- Using the parsed argument
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=input_names, # <-- Using the parsed argument
            output_names=output_names, # <-- Using the parsed argument
        )
        print(f"Successfully exported ONNX model to {onnx_path}")
    except Exception as e:
        print(f"ONNX export failed: {e}")

if __name__ == "__main__":
    # Create the parser and register both dataclasses
    parser = transformers.HfArgumentParser((ModelOptions, OnnxExportOptions))
    
    # Parse all arguments into their respective dataclass instances
    model_opts, onnx_opts = parser.parse_args_into_dataclasses()
    
    torch.cuda.set_device(0)

    ## Load Model
    # HfArgumentParser hands back one populated instance per registered dataclass,
    # unpacked here in the same order they were passed in above.
    model, tokenizer, feature_extractor = build_model_and_processors(
        model_opts.model_name_or_path, model_opts
    )

    model.eval()
    
    # Pass the parsed onnx_opts object to the export function
    export_audio_adapter_onnx(model, onnx_opts)