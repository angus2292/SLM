import torch
import torch.nn as nn


def _init_linear(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if m.bias is not None:
            torch.nn.init.zeros_(m.bias)

    if isinstance(m, nn.LayerNorm):
        torch.nn.init.ones_(m.weight)
        torch.nn.init.zeros_(m.bias)


class AudioAdapter(nn.Module):
    """SwiGLU MLP that maps speech-encoder features into the LLM hidden space."""

    def __init__(self, encoder_dim, hidden_size, intermediate_size):
        super().__init__()
        self.gate_proj = nn.Linear(encoder_dim, intermediate_size, bias=False)
        self.up_proj = nn.Linear(encoder_dim, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

        self.apply(_init_linear)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(features)
        up = self.up_proj(features)
        return self.down_proj(torch.nn.functional.silu(gate) * up)


if __name__ == "__main__":
    # Quick smoke test: run a fake batch through the adapter and report the shapes.
    adapter = AudioAdapter(encoder_dim=512, hidden_size=768, intermediate_size=1024)

    num_sequences, frames_per_sequence = 2, 100
    fake_features = torch.randn(num_sequences, frames_per_sequence, 512)
    projected = adapter(fake_features)

    param_count = sum(p.numel() for p in adapter.parameters())
    print(f"features in:  {fake_features.shape}")
    print(f"features out: {projected.shape}")
    print(f"total params: {param_count}")
