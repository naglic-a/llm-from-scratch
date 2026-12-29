import pandas as pd
import glob
import os

def main():
    project_root = os.path.dirname(os.path.dirname(__file__))
    
    # Look for parquet files in the project root
    files = glob.glob(os.path.join(project_root, "*.parquet"))
    
    if not files:
        print(f"No .parquet files found in {project_root}")
        print("Please move the downloaded .parquet files into the main 'llm-from-scratch' folder!")
        return
        
    output_path = os.path.join(project_root, "wikitext.txt")
    print(f"Found {len(files)} parquet files. Converting to {output_path}...")
    
    total_lines = 0
    with open(output_path, "w", encoding="utf-8") as f_out:
        for file in files:
            print(f"Processing {os.path.basename(file)}...")
            try:
                df = pd.read_parquet(file)
                # HuggingFace datasets usually put the text in a 'text' column
                if 'text' in df.columns:
                    import re
                    for text in df['text']:
                        if isinstance(text, str) and text.strip():
                            # If this is a main article title (like " = Robert Boulter = ")
                            if re.match(r"^=[^=]+=$", text.strip().replace(" ", "")):
                                # Inject endoftext BEFORE the new article starts
                                f_out.write("\n<|endoftext|>\n" + text + "\n")
                            else:
                                # Normal paragraph or subtitle, don't break the context!
                                f_out.write(text + "\n")
                            total_lines += 1
                else:
                    print(f"  -> Warning: No 'text' column found in {file}")
            except Exception as e:
                print(f"  -> Failed to read {file}: {e}")
                
    print(f"Done! Wrote {total_lines} blocks of text to wikitext.txt.")

if __name__ == "__main__":
    main()
