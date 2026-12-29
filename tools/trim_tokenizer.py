import json

def main():
    path = "artifacts/tokenizer.json"
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    print(f"Original vocab size: {len(data['vocab'])}")
    print(f"Original merges size: {len(data['merges'])}")
    
    # Remove last 3 elements
    data['vocab'] = data['vocab'][:-3]
    data['merges'] = data['merges'][:-3]
    
    print(f"New vocab size: {len(data['vocab'])}")
    print(f"New merges size: {len(data['merges'])}")
    
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
        
if __name__ == "__main__":
    main()
