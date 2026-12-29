import torch
from torch import nn


class TokenAndPositionEmbedding(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        context_length: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if d_model <= 0:
            raise ValueError("d_model must be positive")
        if context_length <= 0:
            raise ValueError("context_length must be positive")

        self.d_model = d_model
        self.context_length = context_length

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(
            context_length,
            d_model,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape (batch_size, sequence_length)")
        if token_ids.dtype != torch.long:
            raise TypeError("token_ids must have torch.long dtype")

        sequence_length = token_ids.size(1)
        if sequence_length > self.context_length:
            raise ValueError(
                "sequence_length cannot exceed context_length "
                f"({sequence_length} > {self.context_length})"
            )

        positions = torch.arange(
            sequence_length,
            device=token_ids.device,
            dtype=torch.long,
        )

        tokens = self.token_embedding(token_ids)
        positions = self.position_embedding(positions)

        return self.dropout(tokens + positions)
