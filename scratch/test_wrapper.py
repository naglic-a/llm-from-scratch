from data.tokenizer import train_or_load_tokenizer

def test():
    tokenizer = train_or_load_tokenizer('dummy text', 'artifacts/tokenizer.json', 8192)
    print(f'Vocab size: {tokenizer.vocab_size()}')
    
    text = 'Hello world<|endoftext|>How are you?'
    encoded = tokenizer.encode(text)
    print(f'Encoded IDs: {encoded}')
    
    assert 8189 in encoded, 'Special token not found!'
    
    decoded = tokenizer.decode(encoded)
    print(f'Decoded text: {decoded}')
    assert decoded == text, 'Decoded text does not match original!'
    print('ALL TESTS PASSED PERFECTLY!')

if __name__ == '__main__':
    test()
