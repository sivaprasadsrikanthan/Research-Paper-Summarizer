"""Exercise real PDF parser error cases using generated in-memory files.
No paper fixtures, credentials or model downloads are needed.
"""
import unittest
from io import BytesIO
from PyPDF2 import PdfWriter
from preprocess import extract_text_from_pdf, PDFError

# Generate a blank PDF, optionally protected with a password.
def make_pdf(encrypted=False):
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    if encrypted:
        writer.encrypt('test-only')
    output = BytesIO()
    writer.write(output)
    output.seek(0)
    return output

class PDFTests(unittest.TestCase):
    # Explain the need for OCR when no text layer exists.
    def test_blank(self):
        with self.assertRaisesRegex(PDFError, 'OCR'):
            extract_text_from_pdf(make_pdf())
    # Reject encrypted documents explicitly.
    def test_encrypted(self):
        with self.assertRaisesRegex(PDFError, 'Encrypted'):
            extract_text_from_pdf(make_pdf(True))
    # Reject inputs exceeding the parser byte limit.
    def test_size(self):
        with self.assertRaisesRegex(PDFError, 'limit'):
            extract_text_from_pdf(BytesIO(b'12345'), max_bytes=4)
    # Reject documents exceeding the parser page limit.
    def test_pages(self):
        with self.assertRaisesRegex(PDFError, 'page'):
            extract_text_from_pdf(make_pdf(), max_pages=0)
