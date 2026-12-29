import runpy
from pathlib import Path

import pytest
import torch

from config import Config, load_config
from data.dataset import TokenWindows
from inference import Generator

ROOT = Path(__file__).resolve().parents[1]


def test_empty_config_uses_defaults(tmp_path):
    path = tmp_path / "config.toml"
    path.touch()
    assert load_config(path) == Config()


def test_partial_config_keeps_other_defaults(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('text = "sample.txt"\n[model]\nn_layers = 6\n')
    config = load_config(path)
    assert config.text == "sample.txt"
    assert config.model.n_layers == 6
    assert config.model.n_heads == 4
    assert config.training.batch_size == 8
    assert config.generation.top_k == 20


def test_windows_shift_targets_by_one():
    data = TokenWindows(list(range(9)), 4)
    assert len(data) == 2
    inputs, targets = data[1]
    assert inputs.tolist() == [4, 5, 6, 7]
    assert targets.tolist() == [5, 6, 7, 8]


def test_train_generate_chat_and_resume(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("sample.txt").write_text("Plato asks a question. " * 40, encoding="utf-8")
    settings = """
text = "sample.txt"
run_dir = "runs/test"
resume = false
device = "cpu"
vocab_size = 270

[model]
d_model = 8
context_length = 8
n_heads = 2
n_layers = 1

[training]
learning_rate = 0.0003

[generation]
prompt = "Plato"
max_new_tokens = 10
"""
    Path("config.toml").write_text(settings)
    config = load_config()

    def run(name):
        runpy.run_path(str(ROOT / "scripts" / f"{name}.py"), run_name="__main__")

    run("train")
    first = torch.load(config.checkpoint, weights_only=True)
    assert first["epoch"] == 1
    assert first["model_config"]["vocab_size"] == 270
    assert Generator(config).tokenizer.encode("<|user|>") == [268]
    with pytest.raises(FileExistsError):
        run("train")
    run("generate")
    messages = iter(["Hello", "clear", "quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(messages))
    run("chat")

    # Emulate a checkpoint saved before the model parameters were renamed.
    first["model_config"] = {
        "vocab_size": 270,
        "model_dimension": 8,
        "max_context_length": 8,
        "num_of_heads": 2,
        "num_of_layers": 1,
        "dropout": 0.1,
    }
    torch.save(first, config.checkpoint)
    settings = settings.replace("resume = false", "resume = true")
    Path("config.toml").write_text(settings.replace("0.0003", "0.00003"))
    run("train")
    second = torch.load(config.checkpoint, weights_only=True)
    assert second["model_config"]["d_model"] == 8
    assert second["optimizer_state_dict"]["param_groups"][0]["lr"] == 3e-5
    assert second["epoch"] == 2
    assert second["step"] == 2 * first["step"]
    assert second["evaluations"][-1]["step"] == second["step"]
