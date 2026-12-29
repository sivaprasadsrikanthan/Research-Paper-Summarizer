
import argparse
from pathlib import Path
from typing import List

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

from preprocess import clean_text, chunk_text

def summarize_long_text(
    text: str,
    model_name_or_path: str,
    max_chunk_tokens: int = 1024,
    overlap: int = 128,
    chunk_summary_max_len: int = 200,
    final_summary_max_len: int = 256,
    device: int = -1,
) -> str:
    """Hierarchical summarization: chunks -> chunk summaries -> final summary."""
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name_or_path)

    summarizer = pipeline(
        "summarization",
        model=model,
        tokenizer=tokenizer,
        device=device,
    )

    cleaned = clean_text(text)
    chunks: List[str] = chunk_text(
        cleaned,
        tokenizer_name=model_name_or_path,
        max_tokens=max_chunk_tokens,
        overlap=overlap,
    )

    if len(chunks) == 1:
        out = summarizer(
            chunks[0],
            max_length=final_summary_max_len,
            min_length=30,
            do_sample=False,
        )[0]["summary_text"]
        return out

    part_summaries = []
    for idx, chunk in enumerate(chunks):
        partial = summarizer(
            chunk,
            max_length=chunk_summary_max_len,
            min_length=30,
            do_sample=False,
        )[0]["summary_text"]
        part_summaries.append(partial)

    concatenated = " ".join(part_summaries)

    final = summarizer(
        concatenated,
        max_length=final_summary_max_len,
        min_length=50,
        do_sample=False,
    )[0]["summary_text"]

    return final

def main():
    parser = argparse.ArgumentParser(description="Summarize a long text file with BART.")
    parser.add_argument("--input_text", required=True, help="Path to .txt file containing cleaned text")
    parser.add_argument("--output_text", required=True, help="Path to save the generated summary")
    parser.add_argument("--model_path", default="facebook/bart-large-cnn", help="Fine-tuned model path or name")
    parser.add_argument("--device", type=int, default=-1, help="Device id (-1 for CPU, 0 for GPU)")
    args = parser.parse_args()

    raw = Path(args.input_text).read_text(encoding="utf-8")
    summary = summarize_long_text(
        text=raw,
        model_name_or_path=args.model_path,
        device=args.device,
    )

    out_path = Path(args.output_text)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(summary, encoding="utf-8")
    print(f"Saved summary to {out_path}")

if __name__ == "__main__":
    main()
