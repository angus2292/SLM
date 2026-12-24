import importlib.util
import logging
import os
from dataclasses import dataclass
from typing import Optional

import transformers
import yaml
from snac import SNAC

from slm.data.dataset import read_jsonl
from slm.inference.io import load_progress, save_progress, write_jsonl
from slm.inference.tasks import (
    build_model_and_processors,
    prepare_asr_inputs,
    prepare_sqa_inputs,
    prepare_tqa_inputs,
    prepare_tts_inputs,
    run_asr,
    run_sqa_paired,
    run_tts,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%s",
    handlers=[logging.StreamHandler()],  # Optionally, print logs to the console
)
logger = logging.getLogger(__name__)

# flash-attn isn't installed everywhere; fall back to sdpa (always available) rather than
# crashing at model load. Still overridable via --attn_implementation.
_DEFAULT_ATTN_IMPLEMENTATION = "flash_attention_2" if importlib.util.find_spec("flash_attn") else "sdpa"


@dataclass
class ModelOptions:
    model_name_or_path: str
    tokenizer_name_or_path: Optional[str] = None  # defaults to model_name_or_path
    attn_implementation: str = _DEFAULT_ATTN_IMPLEMENTATION
    init_lm_path: Optional[str] = None
    use_fast_tokenizer: bool = True
    torch_dtype: str = "bfloat16"
    freeze_decoder: bool = True
    repetition_penalty: float = 1.2


@dataclass
class DataOptions:
    data_config: str


@dataclass
class EvalOptions:
    save_predictions: Optional[bool] = False
    resume: Optional[bool] = False
    progress_path: Optional[str] = "inference_checkpoint.json"


if __name__ == "__main__":
    parser = transformers.HfArgumentParser(
        (ModelOptions, DataOptions, EvalOptions)
    )
    model_opts, data_opts, eval_opts = parser.parse_args_into_dataclasses()
    ## Load Model
    model, tokenizer, feature_extractor = build_model_and_processors(
        model_opts.model_name_or_path, model_opts
    )

    ## Load Data
    with open(data_opts.data_config, "r", encoding="utf8") as cfg_file:
        cfg_data = cfg_file.read()
    cfg = yaml.load(cfg_data, Loader=yaml.CLoader)
    datasets = cfg["dataset"]

    model.eval()
    batch_size = 1000
    infer_results = {}

    # Load checkpoint if resuming
    checkpoint = None
    if eval_opts.resume:
        checkpoint = load_progress(eval_opts.progress_path)
        if checkpoint:
            infer_results = checkpoint.get("infer_results", {})
            logger.info(
                f"Resuming from checkpoint. Already processed datasets: {list(infer_results.keys())}"
            )
        else:
            logger.info("No checkpoint found. Starting from scratch.")

    for dn, da in datasets.items():
        ttype = da["type"]
        data_paths = da["data_paths"]

        # Skip if already processed in checkpoint
        if eval_opts.resume and dn in infer_results:
            logger.info(f"Skipping dataset '{dn}' - already processed in checkpoint")
            continue

        dataset = [item for path in data_paths for item in read_jsonl(path)]
        match ttype.lower():
            case "asr":
                logger.info(f"Inference ASR: {dn}")
                batch_results = []
                for idx in range(0, len(dataset), batch_size):
                    curr_batch = dataset[idx : idx + batch_size]
                    curr_data, references = prepare_asr_inputs(
                        curr_batch, feature_extractor
                    )
                    results = run_asr(model, curr_data, tokenizer)
                    for item in curr_data:
                        item["input_ids"] = item["input_ids"].to("cpu")
                        item["speech_features"] = item["speech_features"].to("cpu")
                        item["speech_spans"] = item["speech_spans"].to("cpu")

                    batch_results.extend(
                        [
                            {"run_asr": r, "golden": g}
                            for r, g in zip(results, references)
                        ]
                    )
                infer_results[dn] = {"results": batch_results, "type": ttype}

                # Save checkpoint after processing this dataset
                if eval_opts.resume:
                    save_progress(
                        eval_opts.progress_path,
                        {
                            "infer_results": infer_results,
                            "completed_datasets": list(infer_results.keys()),
                        },
                    )
            case "tqa":
                logger.info(f"Inference TQA: {dn}")
                batch_results = []
                for idx in range(0, len(dataset), batch_size):
                    curr_batch = dataset[idx : idx + batch_size]
                    curr_data, references = prepare_tqa_inputs(curr_batch, tokenizer)
                    results = run_asr(model, curr_data, tokenizer)
                    for item in curr_data:
                        item["input_ids"] = item["input_ids"].to("cpu")

                    batch_results.extend(
                        [
                            {"run_tqa": r, "golden": g}
                            for r, g in zip(results, references)
                        ]
                    )
                infer_results[dn] = {"results": batch_results, "type": ttype}

                # Save checkpoint after processing this dataset
                if eval_opts.resume:
                    save_progress(
                        eval_opts.progress_path,
                        {
                            "infer_results": infer_results,
                            "completed_datasets": list(infer_results.keys()),
                        },
                    )
            case "sqa-batch":
                logger.info(f"Inference SQA Batch")
                dataset = prepare_sqa_inputs(dataset, feature_extractor)
                codec_model = (
                    SNAC.from_pretrained(model.config.codec_path).eval().to("cuda")
                )
                results = run_sqa_paired(
                    model, codec_model, tokenizer, dataset, model_opts.repetition_penalty
                )

                # Remove model_inputs from results before saving to avoid huge checkpoint files
                for item in results:
                    if "model_inputs" in item:
                        del item["model_inputs"]

                infer_results[dn] = {"results": results, "type": ttype}

                # Save checkpoint after processing this dataset
                if eval_opts.resume:
                    save_progress(
                        eval_opts.progress_path,
                        {
                            "infer_results": infer_results,
                            "completed_datasets": list(infer_results.keys()),
                        },
                    )
            case "tts":
                logger.info(f"Inference TTS: {dn}")
                dataset = prepare_tts_inputs(dataset, tokenizer)
                codec_model = (
                    SNAC.from_pretrained(model.config.codec_path).eval().to("cuda")
                )
                results = run_tts(
                    model, codec_model, tokenizer, dataset, model_opts.repetition_penalty
                )

                for item in results:
                    if "model_inputs" in item:
                        del item["model_inputs"]

                infer_results[dn] = {"results": results, "type": ttype}

                # Save checkpoint after processing this dataset
                if eval_opts.resume:
                    save_progress(
                        eval_opts.progress_path,
                        {
                            "infer_results": infer_results,
                            "completed_datasets": list(infer_results.keys()),
                        },
                    )
            case _:
                raise ValueError(
                    f"Unsupported task type '{ttype}' for dataset '{dn}' "
                    "(expected 'asr', 'tqa', 'sqa-batch', or 'tts')"
                )

    if eval_opts.save_predictions:
        for k, value in infer_results.items():
            write_jsonl(value["results"], f"{k}_infer_results.jsonl")

    # Clean up checkpoint file after successful completion
    if eval_opts.resume and os.path.exists(eval_opts.progress_path):
        os.remove(eval_opts.progress_path)
        logger.info(f"Inference completed successfully. Checkpoint file removed.")
