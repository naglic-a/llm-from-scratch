import urllib.request
import json
import re
import os
import time

AUTHORS = [
    "Aristotle",
    "Plato",
    "Kant, Immanuel",
    "Nietzsche, Friedrich Wilhelm",
    "Hume, David",
    "Locke, John",
    "Spinoza, Benedictus de",
    "Hobbes, Thomas",
    "Rousseau, Jean-Jacques",
    "Schopenhauer, Arthur",
    "Hegel, Georg Wilhelm Friedrich",
    "Descartes, René",
    "Marcus Aurelius",
    "Machiavelli, Niccolò",
    "Mill, John Stuart",
    "Aquinas, Thomas"
]

def clean_gutenberg_text(text: str) -> str:
    start_match = re.search(r'\*\*\* START OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*', text)
    if start_match:
        text = text[start_match.end():]
        
    end_match = re.search(r'\*\*\* END OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*', text)
    if end_match:
        text = text[:end_match.start()]
        
    text = re.sub(r'\r\n', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

def main():
    print("Expanding the Philosophy Dataset using Gutendex API...")
    combined_text = ""
    
    # We will limit to max 5 books per author to avoid massive downloads
    books_downloaded = 0
    max_books = 30
    
    for author in AUTHORS:
        if books_downloaded >= max_books:
            break
            
        print(f"\nSearching for works by {author}...")
        url = f"https://gutendex.com/books/?search={urllib.parse.quote(author)}"
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req) as response:
                data = json.loads(response.read().decode('utf-8'))
                
            count = 0
            for book in data.get('results', []):
                if count >= 3: # Max 3 books per author
                    break
                    
                # Look for english text format
                text_url = book['formats'].get('text/plain; charset=utf-8')
                if not text_url:
                    text_url = book['formats'].get('text/plain; charset=us-ascii')
                if not text_url:
                    text_url = book['formats'].get('text/plain')
                    
                if text_url and book['languages'] == ['en']:
                    title = book['title']
                    print(f"  -> Downloading: {title}")
                    try:
                        req_text = urllib.request.Request(text_url, headers={'User-Agent': 'Mozilla/5.0'})
                        with urllib.request.urlopen(req_text) as response_text:
                            content = response_text.read().decode('utf-8', errors='ignore')
                            cleaned = clean_gutenberg_text(content)
                            if len(cleaned) > 10000: # Ensure it's a decent size book
                                combined_text += f"\n\n\n=== {title} ===\n\n\n"
                                combined_text += cleaned
                                count += 1
                                books_downloaded += 1
                                print(f"     Success! Added {len(cleaned)} characters.")
                    except Exception as e:
                        print(f"     Failed to download text: {e}")
                    
                    time.sleep(1) # Be nice to the server
                    
        except Exception as e:
            print(f"Failed to search for {author}: {e}")

    output_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "philosophy_large.txt")
    print(f"\nWriting massive dataset to {output_path}...")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(combined_text)
        
    print(f"Done! Dataset size: {len(combined_text)} characters.")

if __name__ == "__main__":
    main()
