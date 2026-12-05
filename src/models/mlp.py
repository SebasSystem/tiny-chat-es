import torch
import torch.nn as nn
from torch import Tensor

class MLP(nn.Module):
    """
    A simple Multi-Layer Perceptron with one hidden layer.

    This module is used within the Transformer block for feed-forward processing.
    It expands the input embedding size, applies a ReLU activation, and then projects it back
    to the original embedding size.

    Args:
        n_embed (int): The dimensionality of the input embedding.
    """
    def __init__(self, n_embed: int) -> None:
        """
        Initializes the MLP module.

        Args:
            n_embed (int): The dimensionality of the input embedding.
        """
        super().__init__()
        self.hidden = nn.Linear(n_embed, 4 * n_embed)  # Linear layer to expand embedding size
        self.relu = nn.ReLU()                        # ReLU activation function
        self.proj = nn.Linear(4 * n_embed, n_embed)  # Linear layer to project back to original size

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass through the MLP.

        Args:
            x (torch.Tensor): Input tensor of shape (B, T, C), where B is batch size,
                              T is sequence length, and C is embedding size.

        Returns:
            torch.Tensor: Output tensor of the same shape as the input.
        """
        x = self.forward_embedding(x)
        x = self.project_embedding(x)
        return x

    def forward_embedding(self, x: Tensor) -> Tensor:
        """
        Applies the hidden linear layer followed by ReLU activation.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output after the hidden layer and ReLU.
        """
        x = self.relu(self.hidden(x))
        return x

    def project_embedding(self, x: Tensor) -> Tensor:
        """
        Applies the projection linear layer.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output after the projection layer.
        """
        x = self.proj(x)
        return x

MLP_KINDS = ("relu", "swiglu")


def swiglu_hidden_dim(n_embed: int, multiple: int = 64) -> int:
    """Hidden width of the SwiGLU MLP: ``8/3 * n_embed`` rounded UP to a multiple of
    ``multiple``. 8/3 keeps the 3-matrix SwiGLU at roughly the parameter count of a
    2-matrix MLP with a 4x hidden layer."""
    hidden = -(-8 * n_embed // 3)  # ceil(8*d/3) in integer arithmetic
    return -(-hidden // multiple) * multiple


class SwiGLUMLP(nn.Module):
    """SwiGLU feed-forward: ``down(silu(gate(x)) * up(x))``, no biases.

    Exposes ``forward_embedding`` / ``project_embedding`` like :class:`MLP` so callers
    that split the MLP into its two halves keep working.
    """

    def __init__(self, n_embed: int) -> None:
        super().__init__()
        hidden = swiglu_hidden_dim(n_embed)
        self.gate = nn.Linear(n_embed, hidden, bias=False)
        self.up = nn.Linear(n_embed, hidden, bias=False)
        self.down = nn.Linear(hidden, n_embed, bias=False)

    def forward_embedding(self, x: Tensor) -> Tensor:
        return nn.functional.silu(self.gate(x)) * self.up(x)

    def project_embedding(self, x: Tensor) -> Tensor:
        return self.down(x)

    def forward(self, x: Tensor) -> Tensor:
        return self.project_embedding(self.forward_embedding(x))


def make_mlp(kind: str, n_embed: int) -> nn.Module:
    """Build the feed-forward layer selected by the ``mlp`` config flag."""
    if kind == "relu":
        return MLP(n_embed)
    if kind == "swiglu":
        return SwiGLUMLP(n_embed)
    raise ValueError(f"unknown mlp {kind!r}; expected one of {MLP_KINDS}")


if __name__ == '__main__':
    # Example Usage (optional, for testing the module independently)
    batch_size = 2
    sequence_length = 3
    embedding_dim = 16
    input_tensor = torch.randn(batch_size, sequence_length, embedding_dim)

    mlp_module = MLP(n_embed=embedding_dim)
    output_tensor = mlp_module(input_tensor)

    print("MLP Input Shape:", input_tensor.shape)
    print("MLP Output Shape:", output_tensor.shape)