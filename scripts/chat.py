from config import load_config
from inference import Generator


def main():
    generator = Generator(load_config())
    history = ""
    print("Type 'clear' to reset or 'quit' to exit.")
    while True:
        message = input("You: ").strip()
        if message.lower() in {"exit", "quit"}:
            break
        if message.lower() == "clear":
            history = ""
            continue

        prompt = f"{history}<|user|>{message}<|bot|>"
        reply = generator.complete(prompt).strip()
        print(f"AI: {reply}")
        history = f"{prompt}{reply}<|endoftext|>"


if __name__ == "__main__":
    main()
