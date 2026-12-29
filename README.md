
# AI Research Paper Summarizer (BART)

This project implements an AI-powered research paper summarizer using
**facebook/bart-large-cnn** with a hierarchical chunking pipeline.

## Features

- Upload PDF research papers.
- Extract and clean text with `PyPDF2`.
- Chunk long documents to fit BART's input size.
- Summarize each chunk, then summarize the concatenated chunk summaries.
- Streamlit web app for interactive use.
- Training script to fine-tune BART on custom scientific summarization data.

## Project Structure

```text
AI_Research_Paper_Summarizer_BART/
├── preprocess.py        # PDF extraction, cleaning, chunking
├── train.py             # Fine-tuning script for BART
├── inference.py         # CLI summarization for text files
├── app.py               # Streamlit web app
├── requirements.txt
├── README.md
├── samples/             # Put sample PDFs here
└── data/                # Cleaned text / datasets / summaries
```

## Installation

```bash
pip install -r requirements.txt
```

## Preprocess a PDF

```bash
python preprocess.py --pdf samples/paper1.pdf --out data/paper1.txt
```

## Train BART (optional fine-tuning)

Prepare a JSONL file `data/train.jsonl` where each line is:

```json
{"text": "full paper text ...", "summary": "gold summary ..."}
```

Then run:

```bash
python train.py \
    --train_file data/train.jsonl \
    --validation_file data/val.jsonl \
    --model_name facebook/bart-large-cnn \
    --output_dir outputs_bart \
    --max_input_length 1024 \
    --max_target_length 256 \
    --per_device_train_batch_size 2 \
    --num_train_epochs 3
```

This will save the fine-tuned model into `outputs_bart/`.

## CLI Summarization from Text

```bash
python inference.py \
    --input_text data/paper1.txt \
    --output_text data/paper1_summary.txt \
    --model_path facebook/bart-large-cnn
```

or point `--model_path` to your fine-tuned directory, e.g. `outputs_bart/`.

## Run the Streamlit App

```bash
streamlit run app.py
```

Then open the URL shown in the terminal (usually http://localhost:8501).

## Notes for the Report

- Explain hierarchical summarization (chunk → chunk summaries → final summary).
- Report ROUGE metrics using `train.py`'s validation and an additional evaluation script.
- Perform a small human evaluation on a held-out set and discuss faithfulness and coverage.
- Mention limitations: hallucinations, truncation, PDF parsing noise, etc.
