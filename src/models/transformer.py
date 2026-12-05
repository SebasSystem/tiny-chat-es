from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from src.models.transformer_block import Block
from src.models.norm import make_norm

# Opt-in architecture flags and their LEGACY defaults. Configs/checkpoints that lack a key
# fall back to the legacy value, so old checkpoints keep loading unchanged.
ARCH_DEFAULTS = dict(norm="layernorm", mlp="relu", pos="learned", attn="heads", tie_embeddings=False)


def arch_kwargs(cfg) -> dict:
    """Extract the architecture flags from a dict or attribute-style config, defaulting
    every missing key to the legacy value."""
    if isinstance(cfg, dict):
        return {k: cfg.get(k, d) for k, d in ARCH_DEFAULTS.items()}
    return {k: getattr(cfg, k, d) for k, d in ARCH_DEFAULTS.items()}

class Transformer(nn.Module):
    """
    The main Transformer model.

    This class combines token and position embeddings with a sequence of Transformer blocks
    and a final linear layer for language modeling.

    Args:
        n_head (int): The number of attention heads in each transformer block.
        n_embed (int): The dimensionality of the embedding space.
        context_length (int): The maximum length of the input sequence.
        vocab_size (int): The size of the vocabulary.
        N_BLOCKS (int): The number of transformer blocks in the model.
    """
    def __init__(self, n_head: int, n_embed: int, context_length: int, vocab_size: int, N_BLOCKS: int,
                 norm: str = "layernorm", mlp: str = "relu", pos: str = "learned", attn: str = "heads",
                 tie_embeddings: bool = False) -> None:
        """
        Initializes the Transformer model.

        Args:
            n_head (int): Number of attention heads.
            n_embed (int): Embedding dimension.
            context_length (int): Maximum sequence length.
            vocab_size (int): Size of the vocabulary.
            N_BLOCKS (int): Number of transformer blocks.
            norm (str): "layernorm" (legacy) or "rmsnorm".
            mlp (str): "relu" (legacy) or "swiglu".
            pos (str): "learned" (legacy absolute embeddings) or "rope" (requires attn="sdpa").
            attn (str): "heads" (legacy per-head attention) or "sdpa" (fused qkv + SDPA).
            tie_embeddings (bool): Share ``token_embed.weight`` with ``lm_head.weight``. With
                ``pos="rope"`` the tied head also drops its bias and the embedding is
                initialised N(0, 0.02) so initial logits stay small.

        The defaults reproduce the legacy architecture exactly (same state_dict layout).
        """
        super().__init__()
        if pos not in ("learned", "rope"):
            raise ValueError(f"unknown pos {pos!r}; expected 'learned' or 'rope'")
        self.context_length = context_length
        self.N_BLOCKS = N_BLOCKS
        self.pos = pos
        # Opt-in activation (gradient) checkpointing; off by default so behaviour and
        # numerics are unchanged unless a caller explicitly turns it on (e.g. the
        # pretraining script's --grad-checkpointing flag to save VRAM). See issue #5.
        self.gradient_checkpointing = False
        self.token_embed = nn.Embedding(vocab_size, n_embed)
        if pos == "learned":
            self.position_embed = nn.Embedding(context_length, n_embed)
            self.register_buffer('pos_idxs', torch.arange(context_length))
        self.attn_blocks = nn.ModuleList(
            [Block(n_head, n_embed, context_length, norm=norm, mlp=mlp, pos=pos, attn=attn) for _ in range(N_BLOCKS)])
        self.layer_norm = make_norm(norm, n_embed)
        # The modern recipe (RoPE) uses a bias-free head; the legacy layout keeps the bias.
        self.lm_head = nn.Linear(n_embed, vocab_size, bias=(pos == "learned"))
        if tie_embeddings:
            if pos == "rope":
                nn.init.normal_(self.token_embed.weight, mean=0.0, std=0.02)
            self.lm_head.weight = self.token_embed.weight

    def _pre_attn_pass(self, idx: torch.Tensor) -> torch.Tensor:
        """
        Combines token and position embeddings.

        Args:
            idx (torch.Tensor): Input token indices.

        Returns:
            torch.Tensor: Sum of token and position embeddings.
        """
        B, T = idx.shape
        tok_embedding = self.token_embed(idx)
        if self.pos == "rope":
            return tok_embedding  # positions are injected inside attention
        pos_embedding = self.position_embed(self.pos_idxs[:T])
        return tok_embedding + pos_embedding

    def forward_hidden(self, idx: torch.Tensor) -> torch.Tensor:
        """
        Run the backbone and return the final hidden states AFTER the final layer norm.

        This is exactly the tensor that ``lm_head`` consumes, so it is the right
        representation for auxiliary heads added during post-training (a scalar value
        head for PPO, a scalar reward head for the reward model). Keeping it as a
        separate method lets those heads reuse the backbone without duplicating the
        forward logic or rewriting ``forward``.

        Args:
            idx (torch.Tensor): Input token indices, shape (B, T).

        Returns:
            torch.Tensor: Final hidden states, shape (B, T, n_embed).
        """
        x = self._pre_attn_pass(idx)
        for block in self.attn_blocks:
            if self.gradient_checkpointing and self.training:
                # Recompute block activations in backward instead of storing them,
                # trading compute for a large activation-memory saving. use_reentrant=False
                # is the modern, correct variant.
                x = checkpoint.checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return self.layer_norm(x)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Forward pass through the Transformer.

        Args:
            idx (torch.Tensor): Input token indices.
            targets (torch.Tensor, optional): Target token indices for loss calculation. Defaults to None.

        Returns:
            tuple: Logits and loss (if targets are provided).
        """
        x = self.forward_hidden(idx)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            # reshape (not view): targets come from a non-contiguous slice of the
            # batch tensor, which makes .view() raise on CPU (the cross-device .to('cuda')
            # copy happens to make it contiguous, which is why this only bit CPU runs).
            flat_logits = logits.reshape(B * T, C)
            targets = targets.reshape(B * T).long()
            loss = F.cross_entropy(flat_logits, targets)
        return logits, loss

    def forward_embedding(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass focusing on the embedding and attention blocks.

        Args:
            idx (torch.Tensor): Input token indices.

        Returns:
            tuple: Output after attention blocks and the residual.
        """
        x = self._pre_attn_pass(idx)
        residual = x
        for block in self.attn_blocks:
            x, residual = block.forward_embedding(x)
        return x, residual

    def generate(self, idx: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        """
        Generates new tokens given a starting sequence.

        Args:
            idx (torch.Tensor): Initial sequence of token indices.
            max_new_tokens (int): Number of tokens to generate.

        Returns:
            torch.Tensor: The extended sequence of tokens.
        """
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.context_length:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

if __name__ == '__main__':
    # Example Usage (optional, for testing the module independently)
    batch_size = 2
    sequence_length = 5
    vocab_size = 100
    embedding_dim = 32
    num_heads = 4
    num_blocks = 2
    context_len = 5
    input_indices = torch.randint(0, vocab_size, (batch_size, sequence_length))

    transformer_model = Transformer(n_head=num_heads, n_embed=embedding_dim, context_length=context_len, vocab_size=vocab_size, N_BLOCKS=num_blocks)
    logits, loss = transformer_model(input_indices, targets=input_indices) # Using input as target for simplicity

    print("Transformer Logits Shape:", logits.shape)
    print("Transformer Loss:", loss)

    # Example of generating tokens
    start_indices = input_indices[:, :1]  # Take the first token of each sequence as start
    generated_tokens = transformer_model.generate(start_indices, max_new_tokens=5)
    print("Generated Tokens Shape:", generated_tokens.shape)
