import matplotlib.pyplot as plt
import torch

from config import load_config


def main():
    path = load_config().checkpoint
    if not path.exists():
        print(f"Error: Checkpoint {path} not found.")
        return

    print(f"Loading {path}...")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    if "evaluations" not in checkpoint or not checkpoint["evaluations"]:
        print("No evaluation history found in this checkpoint.")
        return

    evaluations = checkpoint["evaluations"]

    steps = [e["step"] for e in evaluations]
    train_loss = [e["train_loss"] for e in evaluations]
    val_loss = [e["validation_loss"] for e in evaluations]

    plt.figure(figsize=(10, 6))
    plt.plot(steps, train_loss, label="Training Loss", color="blue", linewidth=2)
    plt.plot(
        steps,
        val_loss,
        label="Validation Loss",
        color="orange",
        linewidth=2,
        linestyle="--",
    )

    plt.title("Model Training Loss Over Time")
    plt.xlabel("Training Steps")
    plt.ylabel("Cross Entropy Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    output_path = path.parent / "loss_plot.png"
    plt.savefig(output_path)
    print(f"Plot saved successfully to {output_path}")

    # Try to show it interactively if the user's environment supports it
    try:
        plt.show()
    except Exception:
        pass


if __name__ == "__main__":
    main()
