import re
from pathlib import Path

from bpe_tokenizer import Tokenizer as RustTokenizer


def train_tokenizer(
    text: str,
    target_vocab_size: int,
) -> RustTokenizer:
    if target_vocab_size < 256:
        raise ValueError("vocab_size must allow 256 bytes plus the special tokens")
    return RustTokenizer.train(text, target_vocab_size)


def save_tokenizer(
    tokenizer: RustTokenizer,
    path: str | Path,
) -> None:
    destination = Path(path)

    if destination.exists() and destination.is_dir():
        raise IsADirectoryError(f"Tokenizer path is a directory: {destination}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(destination))


def load_tokenizer(path: str | Path) -> RustTokenizer:
    source = Path(path)

    if not source.exists():
        raise FileNotFoundError(f"Tokenizer file does not exist: {source}")
    if not source.is_file():
        raise IsADirectoryError(f"Tokenizer path is not a file: {source}")

    return RustTokenizer.load(str(source))


class LLMTokenizer:
    SPECIAL = ("<|endoftext|>", "<|user|>", "<|bot|>")

    def __init__(self, base_tokenizer: RustTokenizer):
        self.base = base_tokenizer
        self.base_vocab_size = base_tokenizer.vocab_size()
        self.special_tokens = {
            token: self.base_vocab_size + i for i, token in enumerate(self.SPECIAL)
        }
        self.inv_special_tokens = {v: k for k, v in self.special_tokens.items()}
        self.special_token_pattern = re.compile(
            "(" + "|".join(re.escape(token) for token in self.special_tokens) + ")"
        )

    def vocab_size(self):
        return self.base_vocab_size + len(self.special_tokens)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []

        for part in self.special_token_pattern.split(text):
            if not part:
                continue

            special_token_id = self.special_tokens.get(part)
            if special_token_id is not None:
                ids.append(special_token_id)
            else:
                ids.extend(self.base.encode(part))

        return ids

    def decode(self, ids: list[int]) -> str:
        result = []
        current_chunk = []

        for idx in ids:
            if idx in self.inv_special_tokens:
                if current_chunk:
                    result.append(self.base.decode(current_chunk))
                    current_chunk = []
                result.append(self.inv_special_tokens[idx])
            else:
                current_chunk.append(idx)

        if current_chunk:
            result.append(self.base.decode(current_chunk))

        return "".join(result)
