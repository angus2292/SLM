import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.ao.quantization as tq

from transformers import TrainerCallback, Trainer

class PerChannelQATLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__(in_features, out_features, bias)

        # Symmetric range excludes -128 so the zero point can be exactly 0, which keeps GGUF
        # conversion error minimal.
        self.quant_min = -127
        self.quant_max = 127

        self.weight_quantizer = tq.FakeQuantize(
            observer=tq.PerChannelMinMaxObserver,
            quant_min=self.quant_min,
            quant_max=self.quant_max,
            dtype=torch.qint8,
            # One scale per output channel, no zero-point offset.
            qscheme=torch.per_channel_symmetric,
            ch_axis=0,
        )
        self.fake_quant_on = True

    def forward(self, input):
        if self.fake_quant_on:
            # model.to(bf16) or the Trainer can cast these buffers to bf16 too, which the quant
            # kernel can't handle, so pin them back to float32 before use.
            if self.weight_quantizer.scale is not None:
                if self.weight_quantizer.scale.dtype != torch.float32:
                    self.weight_quantizer.scale = self.weight_quantizer.scale.float()

            if self.weight_quantizer.zero_point is not None:
                if self.weight_quantizer.zero_point.dtype != torch.float32:
                    self.weight_quantizer.zero_point = self.weight_quantizer.zero_point.float()

            # The fake-quant kernel only accepts float32 input; round-trip through it and cast
            # back to the weight's own dtype for the matmul that follows.
            quantized_weight = self.weight_quantizer(self.weight.float()).to(self.weight.dtype)

            return F.linear(input, quantized_weight, self.bias)

        return F.linear(input, self.weight, self.bias)

    @classmethod
    def from_float(cls, mod):
        assert isinstance(mod, nn.Linear)
        q_mod = cls(mod.in_features, mod.out_features, bias=(mod.bias is not None))
        q_mod.weight = nn.Parameter(mod.weight.detach().clone())
        if mod.bias is not None:
            q_mod.bias = nn.Parameter(mod.bias.detach().clone())
        q_mod.to(mod.weight.device, dtype=mod.weight.dtype)
        return q_mod

def convert_linears_to_qat(model):
    """Swaps eligible `nn.Linear` layers for `Q8BlockQATLinear` in place, leaving protected
    submodules untouched."""
    # Layer names containing any of these are skipped. speech_encoder (Whisper is numerically
    # sensitive, and GGUF conversion typically skips it anyway) and audio_adapter are always
    # protected. lm_head/embed_tokens are deliberately *not* in the active list below, unlike
    # the commented-out alternative — this build lets QAT touch them too.
    # skip_keywords = ['lm_head', 'embed_tokens', 'speech_encoder', 'audio_adapter']
    skip_keywords = ['speech_encoder', 'audio_adapter']

    # Walk the module tree and swap in Q8BlockQATLinear wherever it's safe to.
    def _swap_linears(module, prefix=""):
        for name, child in module.named_children():
            full_name = f"{prefix}.{name}" if prefix else name

            # Skip anything under a protected name.
            if any(k in full_name for k in skip_keywords):
                continue

            if isinstance(child, nn.Linear):
                print(f"Converting: {full_name}")
                new_layer = Q8BlockQATLinear.from_float(child)
                setattr(module, name, new_layer)

            else:
                _swap_linears(child, full_name)

    _swap_linears(model)
    return model

class ObserverFreezeCallback(TrainerCallback):
    """Freezes the quantization observers for the last `frozen_tail_ratio` of training, so the
    final steps fine-tune weights against fixed scales instead of letting the scales keep
    drifting."""
    def __init__(self, planned_steps, frozen_tail_ratio=0.2):
        self.total_steps = planned_steps
        self.freeze_step = int(planned_steps * (1 - frozen_tail_ratio))
        self.frozen = False

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        if state.global_step >= self.freeze_step and not self.frozen:
            print(f"\n[QAT] Step {state.global_step}: Freezing Observers for Step tuning...")
            model.apply(torch.ao.quantization.disable_observer)
            self.frozen = True

# Plain AdamW over whatever `requires_grad` leaves trainable — bypasses SLMTrainer's
# speech-param grouping, since QAT-only runs don't need it.
class QATOnlyTrainer(Trainer):
    def create_optimizer(self):
        """Builds a standard two-group (decay / no-decay) AdamW optimizer over the trainable
        parameters."""
        if self.optimizer is None:
            decay_parameters = []
            no_decay_parameters = []

            for n, p in self.model.named_parameters():
                if not p.requires_grad:
                    continue

                # No weight decay for biases/LayerNorm, same split HF's own default uses.
                if "bias" in n or "LayerNorm" in n:
                    no_decay_parameters.append(p)
                else:
                    decay_parameters.append(p)

            optimizer_grouped_parameters = [
                {"params": decay_parameters, "weight_decay": self.args.weight_decay},
                {"params": no_decay_parameters, "weight_decay": 0.0},
            ]

            self.optimizer = torch.optim.AdamW(
                optimizer_grouped_parameters,
                lr=self.args.learning_rate,
                betas=(0.9, 0.999),
                eps=1e-8,
            )
        return self.optimizer

class Q8BlockFakeQuant(nn.Module):
    """Fake-quantizes weights the way llama.cpp's Q8_0 format does: an independent int8 scale
    per contiguous block of `group_size` elements (32 by default)."""
    def __init__(self, group_size=32):
        super().__init__()
        self.block_size = group_size
        self.quant_max = 127.0

        # Scales are recomputed on every forward pass, not persisted as a buffer — this module
        # only exists to let gradients adapt the weights to the quantization noise they'll see
        # at export time.

    def forward(self, x):
        # x: the weight matrix, shape (out_features, in_features).
        original_shape = x.shape
        total_elements = x.numel()

        # Pad up to a multiple of block_size first; llama.cpp's block format needs full blocks.
        remainder = total_elements % self.block_size
        if remainder != 0:
            pad_size = self.block_size - remainder
            x_flat = x.view(-1)
            # Zero-pad, matching llama.cpp's convention.
            x_flat = torch.cat([x_flat, torch.zeros(pad_size, device=x.device, dtype=x.dtype)])

        else:
            x_flat = x.view(-1)
            pad_size = 0

        # Group into rows of block_size so each row gets its own scale, mirroring how
        # llama.cpp walks contiguous memory.
        x_blocked = x_flat.view(-1, self.block_size)

        # Per-block scale (Q8_0: max(abs(w)) / 127), floored away from zero so an all-zero
        # block doesn't divide by zero below.
        abs_max = x_blocked.abs().max(dim=1, keepdim=True)[0]
        scale = abs_max / self.quant_max
        scale = torch.max(scale, torch.tensor(1e-6, device=x.device))

        # GGUF stores scales as float16; round-trip through half precision here so training sees
        # the same precision loss the exported model will have, instead of overfitting to the
        # extra precision float32 scales would give it.
        scale = scale.half().float()

        # Fake-quantize: round each weight to its nearest representable int8 level, then clamp.
        x_int = (x_blocked / scale).round()
        x_int = x_int.clamp(-self.quant_max, self.quant_max)

        # Dequantize back to a real-valued approximation.
        x_recon = x_int * scale

        # Drop the padding and restore the original shape.
        x_recon_flat = x_recon.view(-1)
        if pad_size > 0:
            x_recon_flat = x_recon_flat[:-pad_size]
        x_recon = x_recon_flat.view(original_shape)
        # Straight-through estimator: round() has no usable gradient, so forward the quantized
        # value but let gradients flow as if this were the identity:
        # y = x + (x_recon - x).detach()

        # # [Debug Check]
        # # Quantization error: original weights vs. dequantized weights
        # diff = (x_recon - x).abs().mean().item()
        # # Print randomly (e.g. 1% of the time) to avoid flooding the logs
        # if torch.rand(1).item() < 0.01:
        #     print(f"[QAT Debug] Mean Quant Error: {diff:.6f} | Scale Avg: {scale.mean().item():.4f}")

        return x + (x_recon - x).detach()

class Q8BlockQATLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=True, group_size=32):
        super().__init__(in_features, out_features, bias)

        self.weight_quantizer = Q8BlockFakeQuant(group_size=group_size)

        self.fake_quant_on = True

    def forward(self, input):
        if self.fake_quant_on:
            # Scale is recomputed fresh each call, so there's no dtype bookkeeping needed here
            # (unlike PerChannelQATLinear, which caches scale/zero_point as persistent buffers).
            original_dtype = self.weight.dtype
            quantized_weight = self.weight_quantizer(self.weight).to(original_dtype)
            return torch.nn.functional.linear(input, quantized_weight, self.bias)

        return torch.nn.functional.linear(input, self.weight, self.bias)

    @classmethod
    def from_float(cls, mod):
        assert isinstance(mod, nn.Linear)
        q_mod = cls(mod.in_features, mod.out_features, bias=(mod.bias is not None))
        q_mod.weight = nn.Parameter(mod.weight.detach().clone())
        if mod.bias is not None:
            q_mod.bias = nn.Parameter(mod.bias.detach().clone())
        q_mod.to(mod.weight.device, dtype=mod.weight.dtype)
        return q_mod
