# 🛡️ LLM Defense Cheatsheet

If your professors or peers grill you on this project, here are the absolute best technical answers to the hardest questions they can throw at you.

---

### 1. "Why did you build the Tokenizer in Rust?"
**Answer:** "Python's Global Interpreter Lock (GIL) makes multi-threading CPU-bound tasks very slow. Tokenizing 500MB of text requires counting millions of byte pairs. By writing the BPE engine in Rust using `PyO3`, and optimizing it with the `Rayon` library, I was able to safely split the dataset across all 12 CPU cores simultaneously. It reduced a task that would take Python hours down to a few minutes."

### 2. "Why is your Vocabulary Size exactly 8192?"
**Answer:** "Hardware optimization. NVIDIA Tensor Cores operate most efficiently when matrix dimensions are multiples of 64 or 128 (ideally a power of 2). If I had used a random vocab size like 8195, PyTorch would have to pad the memory or fall back to slower CUDA kernels. I mathematically trimmed my base vocabulary to 8189 so that when I injected my 3 special tokens, the final matrix landed exactly on 8192 ($2^{13}$), ensuring 100% GPU efficiency."

### 3. "How do your Special Tokens work?"
**Answer:** "If you feed a string like `<|user|>` directly into a raw BPE algorithm, it blindly chops it up into individual characters. I wrote a Python Wrapper that acts as a Pre-Tokenizer. It intercepts the text, uses `.split()` to extract the special tags, hands the raw text to the fast Rust engine, and then manually stitches the special IDs (8189, 8190, 8191) back into the sequence."

### 4. "What is the difference between your Pre-Training and Fine-Tuning?"
**Answer:** 
* **Pre-Training (Wikipedia):** The model learns the statistical structure of the English language. It uses raw text and learns to predict the next word. I used `<|endoftext|>` at article boundaries to prevent it from learning fake transitions between unrelated Wikipedia pages.
* **Instruction Fine-Tuning (Philosophy):** The model learns *how* to interact with a human. I reformatted Project Gutenberg books into a strict Q&A dataset using `<|user|>` and `<|bot|>` tags, and trained it with a much lower learning rate (10x smaller) so it wouldn't forget English, but would adapt to the Chatbot structure.

### 5. "Why does the model sometimes repeat itself or get stuck in loops?"
**Answer:** "This is a 25-Million parameter model trained for a few hours. For context, GPT-3 is 175-Billion parameters. Small models have very small hidden states, so when they encounter a probability distribution they are unsure about, they easily fall into 'attention traps' where they attend heavily to their own recent output and repeat themselves. Increasing the generation `temperature` helps knock it out of these loops."

### 6. "What would you improve if you had more time?"
**Answer:** 
1. **KV Caching:** Currently, during generation, the model recalculates the attention matrix for the entire context every time it generates a single new word ($O(N^2)$). KV Caching would save the Key and Value states, dropping generation time to $O(N)$.
2. **Mixed Precision (AMP):** Switching the PyTorch loop to `bfloat16` would halve VRAM usage and allow much larger batch sizes on the RTX 4070.
3. **RoPE:** Swapping absolute positional embeddings for Rotary Positional Embeddings to allow the model to generalize to infinite context windows.

### 7. "Explain your Code Architecture. Why is it structured this way?"
**Answer:** "The project follows a strict 'Separation of Concerns' design pattern to keep the mathematical core pure and highly maintainable:
* `src/model/`: Contains ONLY the PyTorch neural network definitions. It is decoupled into modular components (`embeddings.py`, `attention.py`, `transformer.py`, `gpt.py`). Because of this modularity, I could swap out the standard attention for FlashAttention without touching any other part of the codebase.
* `src/training/`: The training loop (`trainer.py`) is generic. It doesn't know what kind of model it's training or where the data came from—it just accepts PyTorch DataLoaders, calculates Cross-Entropy loss, handles gradient clipping, and automatically maps tensors to the GPU.
* `src/data/`: Isolates the dataset packing logic and the Tokenizer wrapper.
* `scripts/`: The messy 'glue' code. All the heavy data-engineering (parsing Parquet files, regexing Gutenberg books, and launching the chat interface) lives here, keeping the core `src` library perfectly clean and unpolluted."

### 8. "Explain your Causal Multi-Head Attention implementation."
**Answer:** "The attention mechanism is the heart of the Transformer. In my `attention.py`, I project the input into Query, Key, and Value matrices, and then split them into `n_heads` (e.g., 8 heads) using `.view()` and `.transpose()`. This allows the model to pay attention to 8 different grammatical and semantic contexts simultaneously.
* **The Math:** I compute `(Q @ K.T) / sqrt(d_head)`. The dot product calculates how 'related' every token is to every other token. I divide by the square root of the head dimension to stabilize the gradients so the Softmax doesn't push the probabilities to 1 and 0 too aggressively.
* **The Causal Mask:** Since this is an auto-regressive model predicting the future, I cannot let a word look ahead at the next word. I use `torch.triu` to apply a triangular mask to the upper right of the attention matrix, replacing those values with negative infinity. When Softmax is applied, those probabilities become 0, mathematically ensuring tokens can only attend to the past."

### 9. "How does your Dataset actually feed into the model?"
**Answer:** "In `dataset.py`, I wrote a `SimpleDataset` class that encodes the entire text corpus into one giant continuous array of integer token IDs. 
Instead of feeding individual lines (which would waste memory padding short sentences), it uses a **sliding window approach**. If my `max_length` is 512, it slices out 512 tokens as `input_ids`. For the `target_ids`, it slices the exact same 512 tokens, but shifted 1 index to the right. The PyTorch DataLoader then automatically groups these sliding windows into parallel batches. This means the model is learning to predict the next word across 16 completely different locations in the dataset simultaneously, maximizing GPU utilization."

### 10. "Why do you use Positional Embeddings in `embeddings.py`?"
**Answer:** "The Multi-Head Attention mechanism is inherently *permutation invariant*—it treats the sentence as a 'bag of words' and has no mathematical concept of word order. To fix this, I create a second embedding matrix that learns vectors for absolute positions (0 to 512). I add the token embedding vector and the position embedding vector together. This physically embeds the concept of 'where' the word is directly into the word's mathematical meaning."

### 11. "Explain the Transformer Block in `transformer.py`."
**Answer:** "Each block consists of two main parts: Attention and a Feed-Forward network.
* **Pre-Layer Normalization:** I apply `LayerNorm` *before* the Attention and Feed-Forward layers. This is the modern standard (used in GPT-3/Llama) because it vastly improves gradient flow compared to Post-LN.
* **Skip Connections:** I use `x = x + attention(norm(x))`. These residual pathways allow gradients to flow directly from the end of the network back to the beginning without vanishing, which is critical for stacking deep layers.
* **Feed-Forward MLP:** While Attention moves information *between* words, the Feed-Forward network acts as a local memory bank that processes the information *within* each individual word. I use a GELU activation function here because its smooth curve prevents 'dead neurons' better than standard ReLU."

### 12. "How does Text Generation actually work in your chat script?"
**Answer:** "Text generation is an autoregressive loop. I feed the context into the model, and it outputs a probability distribution (logits) for what the very next word should be. 
* **Temperature:** Before applying Softmax, I divide the logits by the `temperature`. A temperature < 1 makes the peaks sharper (more confident, deterministic), while > 1 flattens the distribution (more random, creative).
* **Top-K Sampling:** To prevent the model from accidentally generating complete garbage, I sort the probabilities and truncate the list to only the top `k` most likely words (e.g. top 40). Finally, I sample from that restricted distribution, append the chosen word to the context, and run the whole loop again."
