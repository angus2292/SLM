import json
import logging
import os

import torch

logger = logging.getLogger(__name__)


def _to_serializable(value):
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, dict):
        return {k: _to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_serializable(v) for v in value]
    return value


def write_jsonl(rows, path):
    with open(path, "w") as f:
        for line in rows:
            json_line = json.dumps(_to_serializable(line), ensure_ascii=False)
            f.write(json_line + "\n")


def save_progress(progress_path, progress_data):
    """Save checkpoint data to file."""
    serializable_data = _to_serializable(progress_data)
    with open(progress_path, "w") as f:
        json.dump(serializable_data, f, indent=4, ensure_ascii=False)
    logger.info(f"Checkpoint saved to {progress_path}")


def load_progress(progress_path):
    """Load checkpoint data from file."""
    if os.path.exists(progress_path):
        with open(progress_path, "r") as f:
            checkpoint_data = json.load(f)
        logger.info(f"Checkpoint loaded from {progress_path}")
        return checkpoint_data
    return None
