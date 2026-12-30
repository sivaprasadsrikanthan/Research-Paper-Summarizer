"""Summarize papers without truncating intermediate summaries.
Share bounded recursive reduction between the UI and command line.
"""
from preprocess import clean_text, chunk_text

# Reduce all chunks until their combined summaries fit the model.
def summarize_recursive(text, summarizer, tokenizer, max_chunk_tokens=1024, overlap=128, chunk_summary_max_len=200, final_summary_max_len=256, min_length=30):
    limit = min(max_chunk_tokens, tokenizer.model_max_length, 1024)
    prefix = getattr(summarizer, 'prefix', None) or ''
    model = getattr(summarizer, 'model', None)
    config = getattr(model, 'config', None)
    limit = min(limit, getattr(config, 'max_position_embeddings', limit))
    budget = limit - tokenizer.num_special_tokens_to_add(pair=False)
    if not 0 <= min_length < min(chunk_summary_max_len, final_summary_max_len) or max(chunk_summary_max_len, final_summary_max_len) >= budget:
        raise ValueError('Summary lengths must satisfy 0 <= minimum < maximum < content budget.')
    text = clean_text(text)
    for _ in range(20):
        chunks = chunk_text(text, max_tokens=limit, overlap=overlap, tokenizer=tokenizer, prefix=prefix)
        if len(chunks) == 1:
            return summarizer(chunks[0], min_length=min_length, max_length=final_summary_max_len, do_sample=False)[0]['summary_text']
        reduced = ' '.join(summarizer(c, min_length=min_length, max_length=chunk_summary_max_len, do_sample=False)[0]['summary_text'] for c in chunks)
        if len(tokenizer.encode(reduced)) >= len(tokenizer.encode(text)):
            raise ValueError('Summaries did not shrink. Reduce chunk summary length or overlap.')
        text = reduced
    raise ValueError('Paper requires too many reduction rounds.')

# Load the requested model and summarize a local text document.
def summarize_long_text(text, model_name_or_path='facebook/bart-large-cnn', device=-1, **settings):
    from transformers import AutoTokenizer, pipeline
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    summarizer = pipeline('summarization', model=model_name_or_path, tokenizer=tokenizer, device=device)
    return summarize_recursive(text, summarizer, tokenizer, **settings)

# Parse paths and write the generated summary.
def main():
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_text', required=True)
    parser.add_argument('--output_text', required=True)
    parser.add_argument('--model_path', default='facebook/bart-large-cnn')
    parser.add_argument('--device', type=int, default=-1)
    args = parser.parse_args()
    result = summarize_long_text(Path(args.input_text).read_text(encoding='utf-8'), args.model_path, args.device)
    Path(args.output_text).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_text).write_text(result, encoding='utf-8')
    print(f'Saved summary to {args.output_text}')

if __name__ == '__main__':
    main()
