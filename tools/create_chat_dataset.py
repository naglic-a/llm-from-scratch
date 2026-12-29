import random
import re

PROMPTS = [
    "Share some wisdom with me.",
    "What are your philosophical thoughts?",
    "Tell me a passage from {book}.",
    "Speak to me, philosopher.",
    "I need some guidance. What does {book} say?",
    "Please share an excerpt from your writings.",
    "What is your perspective on life?",
    "Give me a quote from {book}.",
    "Enlighten me.",
]

def main():
    print("Reading philosophy_combined.txt...")
    with open('philosophy_combined.txt', 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    chat_dataset = []
    current_book = "Unknown"
    current_chunk = []
    chunk_length = 0
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        # Detect book headers
        match = re.match(r'^===\s*(.*?)\s*===$', line)
        if match:
            current_book = match.group(1).strip()
            continue
            
        current_chunk.append(line)
        chunk_length += len(line)
        
        # When we have a decent sized paragraph (e.g., 500+ chars), make it a bot response
        if chunk_length > 600:
            bot_text = " ".join(current_chunk)
            # Pick a random prompt
            prompt = random.choice(PROMPTS).format(book=current_book)
            
            # Format exactly for our tokenizer wrapper!
            chat_turn = f"<|user|>{prompt}<|bot|>{bot_text}<|endoftext|>"
            chat_dataset.append(chat_turn)
            
            # Reset chunk
            current_chunk = []
            chunk_length = 0
            
    print(f"Generated {len(chat_dataset)} chat examples!")
    
    with open('philosophy_chat_dataset.txt', 'w', encoding='utf-8') as f:
        for turn in chat_dataset:
            f.write(turn + "\n")
            
    print("Saved to philosophy_chat_dataset.txt!")

if __name__ == '__main__':
    main()
