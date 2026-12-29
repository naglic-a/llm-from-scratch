"""Reusable PyTorch layers and the model used by the scripts."""

from model.attention import MultiHeadAttention
from model.embeddings import TokenAndPositionEmbedding
from model.gpt import GPTModel
from model.transformer import FeedForward, LayerNorm, TransformerBlock

__all__ = [
    "FeedForward",
    "GPTModel",
    "LayerNorm",
    "MultiHeadAttention",
    "TokenAndPositionEmbedding",
    "TransformerBlock",
    "build_model",
]


def build_model(model_config):
    return GPTModel(**model_config)
