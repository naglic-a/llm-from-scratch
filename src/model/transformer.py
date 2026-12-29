import torch
from torch import nn

from model.attention import MultiHeadAttention


class LayerNorm(nn.Module):
    def __init__(self, d_model: int, epsilon: float = 1e-5) -> None:
        super().__init__()

        if d_model <= 0:
            raise ValueError("d_model must be positive")
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")

        self.d_model = d_model
        self.epsilon = epsilon
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("x must have shape (batch_size, sequence_length, d_model)")
        if x.size(-1) != self.d_model:
            raise ValueError(
                "the final dimension of x must match d_model "
                f"({x.size(-1)} != {self.d_model})"
            )

        mean = x.mean(dim=-1, keepdim=True)
        variance = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
        normalized = (x - mean) / torch.sqrt(variance + self.epsilon)

        return self.gamma * normalized + self.beta


class FeedForward(nn.Module):
    def __init__(
        self,
        d_model: int,
        expansion_factor: int = 4,
    ) -> None:
        super().__init__()

        if d_model <= 0:
            raise ValueError("d_model must be positive")
        if expansion_factor <= 0:
            raise ValueError("expansion_factor must be positive")

        self.d_model = d_model
        hidden_dimension = expansion_factor * d_model
        self.layers = nn.Sequential(
            nn.Linear(d_model, hidden_dimension),
            nn.GELU(),
            nn.Linear(hidden_dimension, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("x must have shape (batch_size, sequence_length, d_model)")
        if x.size(-1) != self.d_model:
            raise ValueError(
                "the final dimension of x must match d_model "
                f"({x.size(-1)} != {self.d_model})"
            )

        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        n_heads: int,
        d_model: int,
        dropout: float = 0.0,
        ff_expansion_factor: int = 4,
    ) -> None:
        super().__init__()

        if not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout must be between 0 and 1")

        self.norm_before_attention = LayerNorm(d_model)
        self.attention = MultiHeadAttention(
            n_heads=n_heads,
            d_model=d_model,
            dropout=dropout,
            causal=True,
        )
        self.norm_before_feed_forward = LayerNorm(d_model)
        self.feed_forward = FeedForward(
            d_model=d_model,
            expansion_factor=ff_expansion_factor,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attention_output = self.attention(
            self.norm_before_attention(x),
            attention_mask=attention_mask,
        )
        x = x + self.dropout(attention_output)

        feed_forward_output = self.feed_forward(self.norm_before_feed_forward(x))
        return x + self.dropout(feed_forward_output)
