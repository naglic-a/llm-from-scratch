from config import load_config
from inference import Generator

if __name__ == "__main__":
    config = load_config()
    prompt = config.generation.prompt
    print(prompt + Generator(config).complete(prompt))
