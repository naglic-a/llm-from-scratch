import urllib.request
import zipfile
import os
import io

WIKITEXT_URL = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1.zip"

def main():
    project_root = os.path.dirname(os.path.dirname(__file__))
    output_path = os.path.join(project_root, "wikitext.txt")
    
    print(f"Downloading WikiText-103 (This is a 190MB zip file, it might take a minute)...")
    
    try:
        # Download the zip file into memory
        req = urllib.request.Request(WIKITEXT_URL, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response:
            zip_content = response.read()
            
        print("Download complete. Extracting the training data...")
        
        # Read the zip file from memory
        with zipfile.ZipFile(io.BytesIO(zip_content)) as z:
            # Extract only the training file
            with z.open("wikitext-103-raw/wiki.train.raw") as f_in:
                # Decode and read the text
                text_data = f_in.read().decode('utf-8')
                
        print(f"Extracted {len(text_data)} characters of Wikipedia text!")
        
        print(f"Saving to {output_path}...")
        with open(output_path, "w", encoding="utf-8") as f_out:
            f_out.write(text_data)
            
        print("Done! You are ready to Pre-Train your model.")
        
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
