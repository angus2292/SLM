import os
import random

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from transformers import Trainer as HFTrainer
from transformers.trainer import safe_globals
from transformers.trainer_pt_utils import set_rng_state_for_device
from transformers.trainer_utils import seed_worker
from transformers.training_args import ParallelMode
from transformers.utils import logging
from torch.utils.data import Dataset, DataLoader
from typing import Optional

logger = logging.get_logger(__name__)


class SLMTrainer(HFTrainer):

    def _load_rng_state(self, checkpoint):
        # Load RNG states from `checkpoint`
        if checkpoint is None:
            return

        if self.args.world_size > 1:
            process_index = self.args.process_index
            rng_file = os.path.join(checkpoint, f"rng_state_{process_index}.pth")
            if not os.path.isfile(rng_file):
                logger.info(
                    f"Didn't find an RNG file for process {process_index}, if you are resuming a training that "
                    "wasn't launched in a distributed fashion, reproducibility is not guaranteed."
                )
                return
        else:
            rng_file = os.path.join(checkpoint, "rng_state.pth")
            if not os.path.isfile(rng_file):
                logger.info(
                    "Didn't find an RNG file, if you are resuming a training that was launched in a distributed "
                    "fashion, reproducibility is not guaranteed."
                )
                return

        with safe_globals():
            checkpoint_rng_state = torch.load(rng_file, weights_only=False)
        random.setstate(checkpoint_rng_state["python"])
        np.random.set_state(checkpoint_rng_state["numpy"])
        torch.random.set_rng_state(checkpoint_rng_state["cpu"])

        is_distributed = self.args.parallel_mode == ParallelMode.DISTRIBUTED
        if torch.cuda.is_available():
            set_rng_state_for_device(
                "CUDA", torch.cuda, checkpoint_rng_state, is_distributed
            )

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
        loss, outputs = super().compute_loss(
            model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch, **kwargs
        )
        if model.training and outputs.text_loss is not None and outputs.codec_loss is not None:
            if not hasattr(self, "_text_loss_sum"):
                self._text_loss_sum = torch.zeros((), device=loss.device)
                self._codec_loss_sum = torch.zeros((), device=loss.device)
                self._loss_log_count = 0
            self._text_loss_sum += outputs.text_loss
            self._codec_loss_sum += outputs.codec_loss
            self._loss_log_count += 1
        return (loss, outputs) if return_outputs else loss

    def log(self, logs, *args, **kwargs):
        if "loss" in logs and getattr(self, "_loss_log_count", 0) > 0:
            text_loss = self._text_loss_sum / self._loss_log_count
            codec_loss = self._codec_loss_sum / self._loss_log_count
            if self.args.world_size > 1 and dist.is_initialized():
                stacked = torch.stack([text_loss, codec_loss])
                dist.all_reduce(stacked, op=dist.ReduceOp.SUM)
                stacked /= self.args.world_size
                text_loss, codec_loss = stacked[0], stacked[1]
            logs["text_loss"] = round(text_loss.item(), 4)
            logs["codec_loss"] = round(codec_loss.item(), 4)
            self._text_loss_sum.zero_()
            self._codec_loss_sum.zero_()
            self._loss_log_count = 0
        super().log(logs, *args, **kwargs)

    def get_train_dataloader(self) -> DataLoader:
        """
        Returns the training [`~torch.utils.data.DataLoader`].

        Will use no sampler if `train_dataset` does not implement `__len__`, a random sampler (adapted to distributed
        training if necessary) otherwise.

        Subclass and override this method if you want to inject some custom behavior.
        """
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        train_dataset = self.train_dataset
        data_collator = self.data_collator
        num_workers = self.args.dataloader_num_workers

        dataloader_params = {
            "batch_size": self._train_batch_size,
            "collate_fn": data_collator,
            "num_workers": num_workers,
            "pin_memory": False,
        }
        if num_workers > 0:
            # persistent_workers/multiprocessing_context/prefetch_factor are only valid
            # with multi-process loading; torch raises if set while num_workers == 0.
            dataloader_params["persistent_workers"] = True
            dataloader_params["multiprocessing_context"] = "spawn"
            dataloader_params["prefetch_factor"] = 1

        if not isinstance(train_dataset, torch.utils.data.IterableDataset):
            dataloader_params["sampler"] = self._get_train_sampler()
            dataloader_params["drop_last"] = self.args.dataloader_drop_last
            dataloader_params["worker_init_fn"] = seed_worker
            if num_workers > 0:
                dataloader_params["prefetch_factor"] = self.args.dataloader_prefetch_factor

        return self.accelerator.prepare(DataLoader(train_dataset, **dataloader_params))
    
    def get_eval_dataloader(self, eval_dataset: Optional[Dataset] = None) -> DataLoader:
        """
        Returns the evaluation [`~torch.utils.data.DataLoader`].

        Will use no sampler if `eval_dataset` does not implement `__len__`, a sequential sampler (adapted to 
        distributed training if necessary) otherwise.

        Subclass and override this method if you want to inject some custom behavior.
        """
        if eval_dataset is None and self.eval_dataset is None:
            raise ValueError("Trainer: evaluation requires an eval_dataset.")

        eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        data_collator = self.data_collator
        num_workers = self.args.dataloader_num_workers

        dataloader_params = {
            "batch_size": self.args.eval_batch_size,
            "collate_fn": data_collator,
            "num_workers": num_workers,
            "pin_memory": False,
        }
        if num_workers > 0:
            dataloader_params["persistent_workers"] = True
            dataloader_params["multiprocessing_context"] = "spawn"
            dataloader_params["prefetch_factor"] = 1

        if not isinstance(eval_dataset, torch.utils.data.IterableDataset):
            # 1. Use a sequential sampler for evaluation
            dataloader_params["sampler"] = self._get_eval_sampler(eval_dataset)
            # 2. Typically False for evaluation to ensure all examples are processed
            dataloader_params["drop_last"] = self.args.dataloader_drop_last
            dataloader_params["worker_init_fn"] = seed_worker
            if num_workers > 0:
                dataloader_params["prefetch_factor"] = self.args.dataloader_prefetch_factor

        return self.accelerator.prepare(DataLoader(eval_dataset, **dataloader_params))

    def create_optimizer(self):
        opt_model = self.model

        if self.optimizer is None:
            decay_parameters = self.get_decay_parameter_names(opt_model)

            speech_param_names = set()
            frozen_row_names = set()
            for n, p in opt_model.named_parameters():
                if (
                    "speech_encoder" in n
                    or "audio_adapter" in n
                    or "speech_head" in n
                    or "speech_lm_head" in n
                ):
                    speech_param_names.add(n)
                if getattr(p, "_slm_frozen_rows", None) is not None:
                    frozen_row_names.add(n)

            optimizer_grouped_parameters = [
                {
                    "params": [
                        p
                        for n, p in opt_model.named_parameters()
                        if (
                            n in decay_parameters
                            and p.requires_grad
                            and n not in speech_param_names
                            and n not in frozen_row_names
                        )
                    ],
                    "weight_decay": self.args.weight_decay,
                },
                {
                    "params": [
                        p
                        for n, p in opt_model.named_parameters()
                        if (
                            p.requires_grad
                            and n not in speech_param_names
                            and (n not in decay_parameters or n in frozen_row_names)
                        )
                    ],
                    "weight_decay": 0.0,
                },
            ]

            for n, p in opt_model.named_parameters():
                if not p.requires_grad or n not in speech_param_names:
                    continue

                if n in decay_parameters and n not in frozen_row_names:
                    weight_decay = self.args.weight_decay
                else:
                    weight_decay = 0.0

                lr = self.args.learning_rate * self.args.speech_lr_scale

                optimizer_grouped_parameters.append(
                    {
                        "params": [p],
                        "weight_decay": weight_decay,
                        "lr": lr,
                    }
                )

            if self.optimizer_cls_and_kwargs is not None:
                optimizer_cls, optimizer_kwargs = self.optimizer_cls_and_kwargs
            else:
                optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(
                    self.args, opt_model
                )

            # Overwrite `params` in case it's created by `get_optimizer_cls_and_kwargs`
            # e.g. for GaLore optimizer.
            if "params" in optimizer_kwargs:
                optimizer_grouped_parameters = optimizer_kwargs.pop("params")

            # Overwrite `model` in case it's created by `get_optimizer_cls_and_kwargs`
            # e.g. for LOMO optimizer.
            if "model" in optimizer_kwargs:
                optimizer_grouped_parameters = optimizer_kwargs.pop("model")

            # For layer-wise dummy optimizers we overwrite optimizer_grouped_parameters with `optimizer_dict`
            # to avoid arguments conflicts.
            if "optimizer_dict" in optimizer_kwargs:
                optimizer_grouped_parameters = optimizer_kwargs.pop("optimizer_dict")

            self.optimizer = optimizer_cls(
                optimizer_grouped_parameters, **optimizer_kwargs
            )

        return self.optimizer
