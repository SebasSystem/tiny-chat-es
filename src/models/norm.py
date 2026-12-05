import torch.nn as nn

NORM_KINDS = ("layernorm", "rmsnorm")


def make_norm(kind: str, n_embed: int) -> nn.Module:
    """Build the normalization layer selected by the ``norm`` config flag.

    ``layernorm`` is the legacy ``nn.LayerNorm`` (weight + bias); ``rmsnorm`` is
    ``nn.RMSNorm`` (weight only, no mean subtraction, no bias).
    """
    if kind == "layernorm":
        return nn.LayerNorm(n_embed)
    if kind == "rmsnorm":
        return nn.RMSNorm(n_embed, eps=1e-6)
    raise ValueError(f"unknown norm {kind!r}; expected one of {NORM_KINDS}")
