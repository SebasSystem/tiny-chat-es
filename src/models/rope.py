import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    """Rotary position embeddings (RoPE), half-split ("rotate_half") convention.

    Rotates pairs of channels ``(i, i + head_dim/2)`` of a query/key tensor by a
    position-dependent angle, so the dot product of a rotated query and key depends only
    on their relative offset. The cos/sin tables are non-persistent buffers: they never
    appear in the ``state_dict``.

    Args:
        head_dim (int): Per-head channel count; must be even.
        max_len (int): Maximum sequence length to precompute.
        base (float): Frequency base (10000 in the original paper).
    """

    def __init__(self, head_dim: int, max_len: int, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE needs an even head_dim, got {head_dim}")
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        angles = torch.outer(torch.arange(max_len).float(), inv_freq)  # (max_len, head_dim/2)
        angles = torch.cat((angles, angles), dim=-1)                   # (max_len, head_dim)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Rotate ``x`` of shape (B, n_head, T, head_dim) using positions ``0..T-1``."""
        T = x.size(-2)
        xf = x.float()  # rotate in fp32, cast back (keeps bf16 autocast accurate)
        x1, x2 = xf.chunk(2, dim=-1)
        rotated = torch.cat((-x2, x1), dim=-1)
        return (xf * self.cos[:T] + rotated * self.sin[:T]).type_as(x)
