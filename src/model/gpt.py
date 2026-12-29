import torch
from torch import nn

from model.embeddings import TokenAndPositionEmbedding
from model.transformer import LayerNorm, TransformerBlock


class GPTModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        context_length: int,
        n_heads: int,
        n_layers: int,
        dropout: float = 0.0,
        ff_expansion_factor: int = 4,
    ) -> None:
        super().__init__()

        if n_layers <= 0:
            raise ValueError("n_layers must be positive")

        self.embedding = TokenAndPositionEmbedding(
            vocab_size=vocab_size,
            d_model=d_model,
            context_length=context_length,
            dropout=dropout,
        )
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    n_heads=n_heads,
                    d_model=d_model,
                    dropout=dropout,
                    ff_expansion_factor=ff_expansion_factor,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = LayerNorm(d_model)
        self.output_projection = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.embedding(token_ids)

        for block in self.blocks:
            x = block(x, attention_mask=attention_mask)

        x = self.final_norm(x)
        return self.output_projection(x)
