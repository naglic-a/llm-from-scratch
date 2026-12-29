import torch
from torch.utils.data import DataLoader, Dataset


class TokenWindows(Dataset):
    """Non-overlapping inputs and their next-token targets."""

    def __init__(self, ids: list[int], context_length: int):
        if context_length < 1 or len(ids) <= context_length:
            raise ValueError("Each split needs more tokens than the context length")
        self.tokens = torch.tensor(ids, dtype=torch.long)
        self.length = context_length

    def __len__(self):
        return (len(self.tokens) - 1) // self.length

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = index * self.length
        window = self.tokens[start : start + self.length + 1]
        return window[:-1], window[1:]


def make_loaders(train_text, validation_text, tokenizer, context_length, batch_size):
    train = TokenWindows(tokenizer.encode(train_text), context_length)
    validation = TokenWindows(tokenizer.encode(validation_text), context_length)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True),
        DataLoader(validation, batch_size=batch_size),
    )
