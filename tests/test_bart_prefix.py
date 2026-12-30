"""Regress BART pipeline prefix overflow without downloading weights.
Use the locally cached real tokenizer and pipeline preprocessing.
"""
import unittest
from transformers import AutoTokenizer
from transformers.pipelines.text2text_generation import SummarizationPipeline
from preprocess import chunk_text

class BartPrefixTests(unittest.TestCase):
    # Reproduce the extra space token and verify every prepared chunk fits.
    def test_pipeline_prefix_at_position_limit(self):
        try:
            tokenizer = AutoTokenizer.from_pretrained('facebook/bart-large-cnn', local_files_only=True)
        except OSError:
            self.skipTest('BART tokenizer is not cached locally')
        pipeline = object.__new__(SummarizationPipeline)
        pipeline.tokenizer = tokenizer
        pipeline.prefix = ' '
        pipeline.framework = 'pt'
        text = 'Hello world. ' * 1000
        unsafe = chunk_text(text, tokenizer=tokenizer, overlap=128)
        self.assertTrue(any(len(pipeline.preprocess(c)['input_ids'][0]) > 1024 for c in unsafe))
        chunks = chunk_text(text, tokenizer=tokenizer, overlap=128, prefix=pipeline.prefix)
        self.assertTrue(all(len(pipeline.preprocess(c)['input_ids'][0]) <= 1024 for c in chunks))
