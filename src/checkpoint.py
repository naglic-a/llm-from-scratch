from dataclasses import asdict
from pathlib import Path

import torch

from config import Config
from data.tokenizer import LLMTokenizer, load_tokenizer, save_tokenizer
from model import build_model


def load_run(config: Config, device):
    checkpoint = torch.load(config.checkpoint, map_location="cpu", weights_only=True)
    # Older checkpoints point to a separate tokenizer in artifacts/.
    path = config.tokenizer
    if not path.exists():
        path = Path(checkpoint["tokenizer_path"])
    tokenizer = LLMTokenizer(load_tokenizer(path))
    model_config = checkpoint["model_config"]
    # Translate the original GPT constructor names in older checkpoints.
    for old, new in {
        "model_dimension": "d_model",
        "max_context_length": "context_length",
        "num_of_heads": "n_heads",
        "num_of_layers": "n_layers",
    }.items():
        if old in model_config:
            model_config[new] = model_config.pop(old)
    if tokenizer.vocab_size() != model_config["vocab_size"]:
        raise ValueError("Tokenizer vocabulary does not match the checkpoint")
    model = build_model(model_config)
    model.load_state_dict(checkpoint.pop("model_state_dict"))
    return model.to(device), tokenizer, checkpoint


def save_run(config: Config, model_config, model, optimizer, tokenizer, history):
    if not config.tokenizer.exists():
        save_tokenizer(tokenizer.base, config.tokenizer)
    state = {
        **asdict(history),
        "model_config": model_config,
        "training_config": asdict(config.training),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "tokenizer_path": str(config.tokenizer),
    }
    temporary = config.checkpoint.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(config.checkpoint)
    print(f"Saved {config.checkpoint}")
