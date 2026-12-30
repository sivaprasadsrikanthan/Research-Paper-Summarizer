"""Prepare PDF text and tokenizer-safe chunks.
Reject unreadable inputs before model inference.
"""
import re
from io import BytesIO
from pathlib import Path

class PDFError(ValueError):
    """A PDF cannot safely supply text for summarization."""

# Read bounded PDF bytes without creating a temporary upload file.
def extract_text_from_pdf(source, max_bytes=10 * 1024 * 1024, max_pages=100):
    from PyPDF2 import PdfReader
    try:
        data = Path(source).read_bytes() if isinstance(source, (str, Path)) else source.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise PDFError('PDF exceeds the 10 MB upload limit.')
        if not data:
            raise PDFError('The uploaded file is empty.')
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise PDFError('Encrypted PDFs are unsupported. Upload an unencrypted copy.')
        if len(reader.pages) > max_pages:
            raise PDFError('PDF exceeds the 100-page limit.')
        text = '\n'.join(page.extract_text() or '' for page in reader.pages)
        if not text.strip():
            raise PDFError('No readable text found. Scanned PDFs require OCR before upload.')
        return text
    except PDFError:
        raise
    except Exception as exc:
        raise PDFError('Cannot read this PDF. It may be invalid or damaged.') from exc

# Normalize whitespace while preserving paragraph text.
def clean_text(text):
    return re.sub(r'[ \t]+', ' ', re.sub(r'\n{2,}', '\n', text.replace('\r\n', '\n'))).strip()

# Reserve special-token space and reject overlap that prevents progress.
def chunk_text(text, tokenizer_name='facebook/bart-large-cnn', max_tokens=1024, overlap=128, tokenizer=None, prefix=""):
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    limit = min(max_tokens, tokenizer.model_max_length, 1024)
    budget = limit - tokenizer.num_special_tokens_to_add(pair=False)
    if budget < 1 or not 0 <= overlap < budget:
        raise ValueError('Overlap must be nonnegative and smaller than the content token budget.')
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        raise ValueError('Text is empty.')
    chunks = []
    start = 0
    while start < len(ids):
        end = min(start + budget, len(ids))
        # Check the exact prefixed text that the pipeline will tokenize.
        while end > start:
            chunk = tokenizer.decode(ids[start:end], skip_special_tokens=True)
            if len(tokenizer.encode(prefix + chunk)) <= limit:
                break
            end -= 1
        if end <= start or (end < len(ids) and end - start <= overlap):
            raise ValueError('Prefix and overlap leave no room for chunk progress.')
        chunks.append(chunk)
        if end == len(ids):
            break
        start = end - overlap
    return chunks
