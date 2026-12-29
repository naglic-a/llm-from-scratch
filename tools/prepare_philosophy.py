import urllib.request
import re
import os

TEXTS = {
    "Plato - The Republic": "https://www.gutenberg.org/cache/epub/1497/pg1497.txt",
    "Marcus Aurelius - Meditations": "https://www.gutenberg.org/cache/epub/2680/pg2680.txt",
    "Rene Descartes - Meditations": "https://www.gutenberg.org/cache/epub/59/pg59.txt",
    "Friedrich Nietzsche - Thus Spake Zarathustra": "https://www.gutenberg.org/cache/epub/1998/pg1998.txt",
    "Nicolo Machiavelli - The Prince": "https://www.gutenberg.org/cache/epub/1232/pg1232.txt",
}

def clean_gutenberg_text(text: str) -> str:
    # Find start
    start_match = re.search(r'\*\*\* START OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*', text)
    if start_match:
        text = text[start_match.end():]
        
    # Find end
    end_match = re.search(r'\*\*\* END OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*', text)
    if end_match:
        text = text[:end_match.start()]
        
    # Remove large chunks of extra newlines
    text = re.sub(r'\r\n', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    return text.strip()

def main():
    print("Downloading Philosophy Texts...")
    combined_text = ""
    
    for title, url in TEXTS.items():
        print(f"  -> Downloading {title}...")
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req) as response:
                content = response.read().decode('utf-8')
                cleaned = clean_gutenberg_text(content)
                combined_text += f"\n\n\n=== {title} ===\n\n\n"
                combined_text += cleaned
        except Exception as e:
            print(f"Failed to download {title}: {e}")

    output_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "philosophy.txt")
    print(f"Writing dataset to {output_path}...")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(combined_text)
        
    print(f"Done! Dataset size: {len(combined_text)} characters.")

if __name__ == "__main__":
    main()
