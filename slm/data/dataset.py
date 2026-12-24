import contextlib
import json
import logging
import os
import random

import torch
import yaml

from slm.data.encode import encode_example

random.seed(42)

logger = logging.getLogger(__name__)


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@contextlib.contextmanager
def rank_zero_first(per_node=True, label="work"):
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        if per_node:
            rank = int(os.environ["LOCAL_RANK"])
        else:
            rank = torch.distributed.get_rank()
        is_main_process = rank == 0

        try:
            if not is_main_process:
                torch.distributed.barrier()
            yield
        finally:
            if is_main_process:
                torch.distributed.barrier()
    else:
        yield


class JsonlSpeechDataset(torch.utils.data.Dataset):
    def __init__(self, config_path, tokenizer):
        super(JsonlSpeechDataset, self).__init__()

        with open(config_path, "r", encoding="utf8") as cfg_file:
            cfg_data = cfg_file.read()

        self.cfg = yaml.load(cfg_data, Loader=yaml.CLoader)

        self.tokenizer = tokenizer
        self.device = "cpu"

        with rank_zero_first(per_node=True, label="Loading data"):
            self._collect_records()

    def _collect_records(self):
        records = []
        for data_name, data_info in self.cfg["dataset"].items():
            data_ratio = data_info.get("ratio", 1)
            data_type = data_info.get("type", "TQA")

            for data_idx, data_path in enumerate(data_info["data_paths"]):
                this_data = read_jsonl(data_path)
                if this_data is None:
                    logger.warning(f"Failed to load {data_path}")
                    continue

                for d in this_data:
                    d["type"] = data_type

                this_num = len(this_data)
                if data_ratio != 1.0:
                    used_num = max(1, int(this_num * data_ratio))
                    sampled_indices = random.sample(range(this_num), used_num)
                    this_data = [this_data[i] for i in sampled_indices]
                else:
                    used_num = this_num
                records.extend(this_data)

                logger.info(
                    f"data: {data_path} ratio: {data_ratio} used/total: {used_num}/{this_num}"
                )

        random.shuffle(records)
        self.records = records
        logger.info(f"total: {len(records)} columns")

    def __len__(self):
        return len(self.records)


class SpeechDialogDataset(JsonlSpeechDataset):
    def __init__(self, config_path, tokenizer, train_codec_on_text_tasks=True):
        super().__init__(config_path, tokenizer)
        self.train_codec_on_text_tasks = train_codec_on_text_tasks
        self.usable_indices = []

        data_len = len(self.records)
        skipped_nums = 0
        for idx in range(data_len):
            try:
                sample = self.records[idx]
                ret = encode_example(
                    sample, self.tokenizer, self.device, self.train_codec_on_text_tasks
                )
                if not ret:
                    skipped_nums+=1
                else:
                    self.usable_indices.append(idx)
            except Exception as e:
                skipped_nums+=1
        logger.info(f"Total Number of Skipped Data Points: {skipped_nums}/{data_len} ({round((skipped_nums/data_len)*100, 2)} %)")

    def __len__(self):
        return len(self.usable_indices)

    def __getitem__(self, i):
        real_idx = self.usable_indices[i]
        sample = self.records[real_idx]
        ret = encode_example(sample, self.tokenizer, 'cpu', self.train_codec_on_text_tasks)
        return ret
