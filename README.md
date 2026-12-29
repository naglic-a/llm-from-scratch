# LLM from Scratch

A small GPT implementation built from scratch with PyTorch and a Rust BPE
tokenizer for learning how language models work.

## Layout

- `src/model/` contains the embeddings, attention, Transformer blocks and GPT.
- `src/data/` handles tokenization and the dataset.
- `src/training/` contains the training loop and evaluation.
- `scripts/` contains the scripts for training, text generation and chat.

## Usage

Install [uv](https://docs.astral.sh/uv/) and [Rust](https://rustup.rs/), then
install the project dependencies.

```bash
uv sync
```

**1. Train**

Set `text` in [config.toml](config.toml) to the path of your own UTF-8 text file.
Only include settings you want to change. See [src/config.py](src/config.py)
for all defaults.

```toml
text = "corpus.txt"

[model]
n_layers = 4

[training]
num_epochs = 3
```

```bash
uv run scripts/train.py
```

The script uses 90% of the text for training and 10% for validation.
It saves the tokenizer and checkpoint in `run_dir`.

**2. Resume training**

Set `resume = true` in the same config and run the training command again.
For a new model, choose a new `run_dir` and set `resume = false`.

**3. Generate text**

Set `prompt` under `[generation]` in `config.toml` and run the following command.

```bash
uv run scripts/generate.py
```

For a model trained on dialogue, start an interactive chat with
`uv run scripts/chat.py`.
