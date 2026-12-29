import torch

from checkpoint import load_run
from config import Config
from generation import generate_tokens
from training import resolve_device


class Generator:
    def __init__(self, config: Config):
        self.device = resolve_device(config.device)
        self.model, self.tokenizer, state = load_run(config, self.device)
        self.context_length = state["model_config"]["context_length"]
        self.options = config.generation
        # A single byte token may be an incomplete UTF-8 character.
        valid = []
        for token_id in range(self.tokenizer.vocab_size()):
            try:
                self.tokenizer.decode([token_id])
            except UnicodeError:
                continue
            valid.append(token_id)
        self.allowed = torch.tensor(valid, device=self.device)

    def complete(self, prompt: str) -> str:
        ids = self.tokenizer.encode(prompt)[-self.context_length :]
        if not ids:
            raise ValueError("Prompt cannot be empty")
        special = self.tokenizer.special_tokens
        output = generate_tokens(
            self.model,
            torch.tensor([ids], device=self.device),
            context_length=self.context_length,
            allowed_token_ids=self.allowed,
            stop_ids=(special["<|endoftext|>"], special["<|user|>"]),
            max_new_tokens=self.options.max_new_tokens,
            temperature=self.options.temperature,
            top_k=self.options.top_k,
        )
        return self.tokenizer.decode(output[0, len(ids) :].tolist())
