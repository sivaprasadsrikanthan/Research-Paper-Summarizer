"""preprocess.py handles all the steps needed to turn a messy PDF into clean, model-ready text.
It extracts raw text from the PDF, removes noise like headers, footers, line breaks, and formatting issues, and then breaks the cleaned text into smaller token-based chunks that BART can actually process.
Without preprocessing, the model would exceed its token limits and produce low-quality summaries or crash."""

import re
from typing import List
import PyPDF2
from transformers import AutoTokenizer

def extract_text_from_pdf(path: str) -> str:
    """Extract raw text from a PDF file using PyPDF2."""
    text_pages = []
    with open(path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            page_text = page.extract_text() or ""
            text_pages.append(page_text)
    return "\n".join(text_pages)

def clean_text(text: str) -> str:
    """Basic cleanup for scientific papers."""
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"\n{2,}", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\[[0-9]+\]", "", text)
    return text.strip()

def chunk_text(
    text: str,
    tokenizer_name: str = "facebook/bart-large-cnn",
    max_tokens: int = 1024,
    overlap: int = 128
) -> List[str]:
    """Chunk long text into overlapping segments based on tokenizer tokens."""
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    encoding = tokenizer(
        text,
        return_tensors="pt",
        truncation=False,
        padding=False
    )
    input_ids = encoding["input_ids"][0].tolist()

    if len(input_ids) <= max_tokens:
        return [text]

    chunks = []
    start = 0
    total = len(input_ids)

    while start < total:
        end = min(start + max_tokens, total)
        chunk_ids = input_ids[start:end]
        chunk_txt = tokenizer.decode(
            chunk_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )
        chunks.append(chunk_txt)
        if end == total:
            break
        start = max(end - overlap, 0)

    return chunks

if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Preprocess a PDF into cleaned text.")
    parser.add_argument("--pdf", required=True, help="Path to input PDF file.")
    parser.add_argument("--out", required=True, help="Path to output cleaned text file.")

    args = parser.parse_args()
    raw = extract_text_from_pdf(args.pdf)
    cleaned = clean_text(raw)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(cleaned, encoding="utf-8")

    print(f"Saved cleaned text to {out_path}")
