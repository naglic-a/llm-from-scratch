import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ModelConfig:
    d_model: int = 128
    context_length: int = 64
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.1
    ff_expansion_factor: int = 4


@dataclass
class TrainingConfig:
    batch_size: int = 8
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    num_epochs: int = 1
    evaluation_interval: int = 100
    evaluation_batches: int = 10
    max_gradient_norm: float = 1.0


@dataclass
class GenerationConfig:
    prompt: str = "The meaning of life is"
    max_new_tokens: int = 100
    temperature: float = 0.8
    top_k: int = 20


@dataclass
class Config:
    text: str = "philosophy.txt"
    run_dir: str = "runs/first"
    resume: bool = False
    device: str = "auto"
    seed: int = 42
    vocab_size: int = 2000
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)

    @property
    def checkpoint(self) -> Path:
        return Path(self.run_dir) / "checkpoint.pt"

    @property
    def tokenizer(self) -> Path:
        return Path(self.run_dir) / "tokenizer.json"


def load_config(path: str | Path = "config.toml") -> Config:
    with open(path, "rb") as file:
        settings = tomllib.load(file)
    return Config(
        model=ModelConfig(**settings.pop("model", {})),
        training=TrainingConfig(**settings.pop("training", {})),
        generation=GenerationConfig(**settings.pop("generation", {})),
        **settings,
    )
