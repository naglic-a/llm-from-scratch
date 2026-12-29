import unittest

from data.tokenizer import LLMTokenizer


class FakeBaseTokenizer:
    def vocab_size(self) -> int:
        return 256

    def encode(self, text: str) -> list[int]:
        return [ord(character) for character in text]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(chr(token_id) for token_id in token_ids)


class LLMTokenizerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tokenizer = LLMTokenizer(FakeBaseTokenizer())

    def test_encode_maps_every_special_token_to_its_reserved_id(self):
        text = "<|user|>Hi<|bot|>Hello<|endoftext|>"

        token_ids = self.tokenizer.encode(text)

        self.assertEqual(
            token_ids,
            [257, ord("H"), ord("i"), 258]
            + [ord(character) for character in "Hello"]
            + [256],
        )

    def test_adjacent_and_repeated_special_tokens_remain_intact(self):
        text = "<|user|><|bot|><|user|>"

        token_ids = self.tokenizer.encode(text)

        self.assertEqual(token_ids, [257, 258, 257])

    def test_special_tokens_round_trip_through_encode_and_decode(self):
        text = "Question<|user|>Answer<|bot|><|endoftext|>"

        decoded = self.tokenizer.decode(self.tokenizer.encode(text))

        self.assertEqual(decoded, text)


if __name__ == "__main__":
    unittest.main()
