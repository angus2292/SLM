import time
from dataclasses import dataclass

import torch
import transformers
from liger_kernel.utils import infer_device
from transformers import TrainerControl, TrainerState, TrainingArguments

# https://simple.wikipedia.org/wiki/Byte
# For memory, we use binary system
M_BIN_UNIT = 2**20
# For metrics (tflops), we use decimal system
T_DEC_UNIT = 10**12


def _round_to(x, n):
    return round(x, n)


@dataclass
class DecimalPlaces:
    """
    DecimalPlaces is a dataclass to store the number of decimal points for each metric.
    """

    time_decimals: int
    memory_decimals: int
    tps_decimals: int


@dataclass
class _TrackerState:
    """
    _TrackerState stores the internal state of the throughput callback.
    """

    warmup_steps: int = 0
    total_peak_memory_allocated: float = float("-inf")
    total_peak_memory_reserved: float = float("-inf")

    step_start_time: float = 0.0
    elapsed_time: float = 0.0

    elapsed_step: int = 0

    step_start_tokens_seen: int = 0
    elapsed_tokens_seen: int = 0

    global_start_step: int = 0


@dataclass
class StepTiming:
    """
    StepTiming is a dataclass to store the time-related metrics.
    """

    step: int = 0
    step_time_sec: float = 0.0
    avg_step_time_sec: float = 0.0
    time_to_completion_sec: float = 0.0
    estimated_total_time_sec: float = 0.0


@dataclass
class MemoryStats:
    """
    MemoryStats is a dataclass to store the memory-related metrics.
    """

    step_peak_memory_allocated_MB: float = 0.0
    step_peak_memory_reserved_MB: float = 0.0
    total_peak_memory_allocated_MB: float = 0.0
    total_peak_memory_reserved_MB: float = 0.0


@dataclass
class ThroughputStats:
    """
    ThroughputStats is a dataclass to store the tokens per second metrics.
    """

    step_tokens_per_second: float = 0.0
    avg_tokens_per_second: float = 0.0


class ThroughputCallback(transformers.TrainerCallback):
    """
    ThroughputCallback is a callback to track the efficiency of the training process.
    The tracked stats include: step time, memory, and throughput.

    It requires including `--include_num_input_tokens_seen` and `logging_steps=1` in the training arguments.

    Args:
        warmup_steps: number of warmup steps
            The stats in the first warmup_steps will not be added into the aggregated stats
            This is because the first few steps might take longer due to JIT compilation and other initialization overhead
        time_decimals: number of decimal points for time
        memory_decimals: number of decimal points for memory
        tps_decimals: number of decimal points for TPS
    """

    def __init__(
        self, warmup_steps=2, time_decimals=2, memory_decimals=2, tps_decimals=2
    ):
        self.state = _TrackerState(
            warmup_steps,
        )

        self.precision = DecimalPlaces(time_decimals, memory_decimals, tps_decimals)

        self.time = StepTiming()
        self.memory = MemoryStats()
        self.tps = ThroughputStats()
        self.device = infer_device()

    def on_init_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        """
        Event called at the end of the initialization of the [`Trainer`].
        """
        if not args.include_num_input_tokens_seen:
            raise Exception(
                'Please pass training argument "--include_num_input_tokens_seen" to track tokens per second'
            )
        if args.logging_steps != 1:
            raise Exception(
                "Please set logging_steps=1 to track the efficiency metrics accurately"
            )

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        # if loaded from checkpoints, global_start_step is not 1 but state.global_step
        self.state.global_start_step = state.global_step

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, float],
        **kwargs,
    ):
        if state.global_step < (
            self.state.global_start_step + self.state.warmup_steps
        ):
            return
        else:
            # spread self.time, self.memory, self.tps to logs
            logs.update(self.time.__dict__)
            logs.update(self.memory.__dict__)
            logs.update(self.tps.__dict__)

    def on_step_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        """
        Event called at the beginning of a training step. If using gradient accumulation, one training step might take
        several inputs.
        """
        # memory
        getattr(torch, self.device).reset_peak_memory_stats()

        # time
        self.state.step_start_time = time.perf_counter()

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        if state.global_step < (
            self.state.global_start_step + self.state.warmup_steps
        ):
            # This step's token count becomes the starting point for the next step's delta.
            self.state.step_start_tokens_seen = state.num_input_tokens_seen
            return

        # time
        current_time = time.perf_counter()
        step_time = current_time - self.state.step_start_time
        self.state.elapsed_time += step_time

        # step
        global_step = state.global_step
        self.state.elapsed_step += 1
        avg_step_time = self.state.elapsed_time / self.state.elapsed_step

        self.time.step = global_step
        self.time.step_time_sec = _round_to(
            step_time, self.precision.time_decimals
        )
        self.time.avg_step_time_sec = _round_to(
            avg_step_time, self.precision.time_decimals
        )
        self.time.time_to_completion_sec = _round_to(
            avg_step_time * (state.max_steps - global_step),
            self.precision.time_decimals,
        )
        self.time.estimated_total_time_sec = _round_to(
            avg_step_time * state.max_steps, self.precision.time_decimals
        )

        # memory
        step_peak_memory_allocated = getattr(
            torch, self.device
        ).memory.max_memory_allocated()
        step_peak_memory_reserved = getattr(
            torch, self.device
        ).memory.max_memory_reserved()

        self.memory.step_peak_memory_allocated_MB = _round_to(
            step_peak_memory_allocated / M_BIN_UNIT, self.precision.memory_decimals
        )
        self.state.total_peak_memory_allocated = max(
            self.state.total_peak_memory_allocated, step_peak_memory_allocated
        )
        self.memory.total_peak_memory_allocated_MB = _round_to(
            self.state.total_peak_memory_allocated / M_BIN_UNIT,
            self.precision.memory_decimals,
        )

        self.memory.step_peak_memory_reserved_MB = _round_to(
            step_peak_memory_reserved / M_BIN_UNIT, self.precision.memory_decimals
        )

        self.state.total_peak_memory_reserved = max(
            self.state.total_peak_memory_reserved, step_peak_memory_reserved
        )

        self.memory.total_peak_memory_reserved_MB = _round_to(
            self.state.total_peak_memory_reserved / M_BIN_UNIT,
            self.precision.memory_decimals,
        )

        # tokens
        step_tokens_seen = (
            state.num_input_tokens_seen - self.state.step_start_tokens_seen
        )

        self.state.elapsed_tokens_seen += step_tokens_seen

        self.tps.step_tokens_per_second = _round_to(
            step_tokens_seen / step_time,
            self.precision.tps_decimals,
        )

        self.tps.avg_tokens_per_second = _round_to(
            self.state.elapsed_tokens_seen / self.state.elapsed_time,
            self.precision.tps_decimals,
        )

        # This step's token count becomes the starting point for the next step's delta.
        self.state.step_start_tokens_seen = state.num_input_tokens_seen
