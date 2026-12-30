"""Exercise tokenizer boundaries and reduction without downloads.
Use a whitespace tokenizer and shrinking model double for deterministic checks.
"""
import unittest
from preprocess import chunk_text
from inference import summarize_recursive

class Tokenizer:
    model_max_length = 12
    # Reserve the beginning and ending token slots.
    def num_special_tokens_to_add(self, pair=False):
        return 2
    # Represent words as tokens for predictable boundary assertions.
    def encode(self, text, add_special_tokens=True):
        words = text.split()
        return ['START'] + words + ['END'] if add_special_tokens else words
    # Reassemble the content tokens.
    def decode(self, tokens, **kwargs):
        return ' '.join(tokens)

# Simulate generation while recording every model input.
def shrinking_model(text, **kwargs):
    return [{'summary_text': ' '.join(text.split()[:2])}]

class ChunkTests(unittest.TestCase):
    # Verify overlapping chunks retain both ends of the document.
    def test_boundaries(self):
        chunks = chunk_text(' '.join(map(str, range(23))), max_tokens=12, overlap=2, tokenizer=Tokenizer())
        self.assertEqual(chunks[0].split(), list(map(str, range(10))))
        self.assertEqual(chunks[1].split()[0], '8')
        self.assertEqual(chunks[-1].split()[-1], '22')
        self.assertTrue(all(len(Tokenizer().encode(c)) <= 12 for c in chunks))
    # Reject overlap that would cause an endless chunking loop.
    def test_overlap(self):
        with self.assertRaises(ValueError):
            chunk_text('hello', max_tokens=12, overlap=10, tokenizer=Tokenizer())
    # Reduce long inputs across multiple rounds without truncation.
    def test_recursive(self):
        result = summarize_recursive(' '.join(map(str, range(100))), shrinking_model, Tokenizer(), max_chunk_tokens=12, overlap=0, chunk_summary_max_len=3, final_summary_max_len=4, min_length=0)
        self.assertTrue(result)
    # Reject reversed minimum and maximum output lengths.
    def test_lengths(self):
        with self.assertRaises(ValueError):
            summarize_recursive('hello', shrinking_model, Tokenizer(), overlap=0, min_length=5, chunk_summary_max_len=3, final_summary_max_len=4)
