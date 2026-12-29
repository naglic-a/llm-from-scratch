import sys
from pathlib import Path

# Add the src folder to Python's path so it can find the data module
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data.tokenizer import train_tokenizer, save_tokenizer

def main():
    print("Loading raw text...")
    with open("wikitext.txt", "r", encoding="utf-8") as f:
        text = f.read()
    
    print("Training tokenizer (this will take a while, using all CPU cores)...")
    tokenizer = train_tokenizer(text, 8192)
    
    print("Saving tokenizer to artifacts/tokenizer.json...")
    save_tokenizer(tokenizer, "artifacts/tokenizer.json")
    print("Done! Tokenizer successfully built.")

if __name__ == "__main__":
    main()
