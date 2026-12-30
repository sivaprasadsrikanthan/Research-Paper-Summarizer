"""Exercise preprocessing without model downloads.
Use standard-library tests for input validation and text cleanup.
"""
import unittest
from io import BytesIO
from preprocess import clean_text, extract_text_from_pdf, PDFError

class PreprocessingTests(unittest.TestCase):
    # Verify whitespace normalization preserves citation text.
    def test_clean(self):
        self.assertEqual(clean_text('  A  [1]\r\n\nB '), 'A [1]\nB')

    # Verify empty uploads produce an actionable error.
    def test_empty(self):
        with self.assertRaisesRegex(PDFError, 'empty'):
            extract_text_from_pdf(BytesIO(b''))

    # Verify malformed PDF bytes produce a safe error.
    def test_invalid(self):
        with self.assertRaisesRegex(PDFError, 'invalid|damaged'):
            extract_text_from_pdf(BytesIO(b'not a pdf'))

if __name__ == '__main__':
    unittest.main()
