from dataclasses import asdict
from pathlib import Path

import torch

from checkpoint import load_run, save_run
from config import Config, load_config
from data.dataset import make_loaders
from data.tokenizer import LLMTokenizer, train_tokenizer
from model import build_model
from training import EvaluationMetrics, TrainingHistory, resolve_device, train_model


def train(config: Config):
    torch.manual_seed(config.seed)
    device = resolve_device(config.device)
    if not config.resume and (config.checkpoint.exists() or config.tokenizer.exists()):
        raise FileExistsError("Set resume = true or choose a new run_dir")

    text = Path(config.text).read_text(encoding="utf-8")
    split = int(len(text) * 0.9)
    train_text, validation_text = text[:split], text[split:]

    if config.resume:
        model, tokenizer, state = load_run(config, device)
        model_config = state["model_config"]
    else:
        print("Training tokenizer...")
        base = train_tokenizer(
            train_text, config.vocab_size - len(LLMTokenizer.SPECIAL)
        )
        tokenizer = LLMTokenizer(base)
        model_config = {**asdict(config.model), "vocab_size": tokenizer.vocab_size()}
        model = build_model(model_config).to(device)
        state = {}

    training = config.training
    train_loader, validation_loader = make_loaders(
        train_text,
        validation_text,
        tokenizer,
        model_config["context_length"],
        training.batch_size,
    )
    lr = training.learning_rate
    decay = training.weight_decay
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
    if config.resume:
        optimizer.load_state_dict(state.pop("optimizer_state_dict"))
        for group in optimizer.param_groups:
            group.update(lr=lr, weight_decay=decay)

    evaluations = state.get("evaluations", [])
    last = evaluations[-1] if evaluations else {}

    history = TrainingHistory(
        epoch=state.get("epoch", last.get("epoch", 0)),
        step=state.get("step", last.get("step", 0)),
        evaluations=[EvaluationMetrics(**item) for item in evaluations],
    )

    def record(metrics):
        print(
            f"epoch={metrics.epoch} step={metrics.step} "
            f"train={metrics.train_loss:.4f} val={metrics.validation_loss:.4f}"
        )

    print(f"Training on {device}, vocab={tokenizer.vocab_size()}, lr={lr}")
    try:
        train_model(
            model,
            train_loader,
            validation_loader,
            optimizer,
            device,
            history=history,
            on_evaluation=record,
            num_epochs=training.num_epochs,
            evaluation_interval=training.evaluation_interval,
            evaluation_batches=training.evaluation_batches,
            max_gradient_norm=training.max_gradient_norm,
        )
    except KeyboardInterrupt:
        print("Interrupted. Saving current weights.")

    save_run(config, model_config, model, optimizer, tokenizer, history)


if __name__ == "__main__":
    train(load_config())
