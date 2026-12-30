<!-- Explain setup, validation and hosting for the summarizer.
Commands below use a Python 3.11 environment and the pinned candidate dependencies. -->
# Research Paper Summarizer

The Streamlit app extracts text from PDFs in memory and recursively summarizes token-bounded chunks with facebook/bart-large-cnn. Scanned PDFs need external OCR. Encrypted, empty, oversized and malformed inputs are rejected. No temporary upload files are created.

## Windows setup

Install Python 3.11 first. From this project directory run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Successful tests end with `OK`; pip check should report no broken requirements. The project-local environment passed 11 unit tests. The complete runtime dependency installation and pip check have not been verified.

The first summary downloads the model/tokenizer from Hugging Face, requiring internet, disk space and time. Subsequent runs use the local Hugging Face cache. For command-line inference:

```powershell
.\.venv\Scripts\python.exe inference.py --input_text data/paper1.txt --output_text data/paper1_summary.txt
```

A successful run prints `Saved summary to data/paper1_summary.txt`. Local paper data is ignored by Git; supply your own file if it is absent.

## Training

Supply JSONL training data with `text` and `summary` strings per line. Run:

```powershell
.\.venv\Scripts\python.exe train.py --train_file data/train.jsonl --validation_file data/val.jsonl --output_dir outputs_bart
```

These datasets are user supplied, not included. Training saves model files under outputs_bart. Training and model inference have not been executed here. Dependencies are exact direct pins, not a fully locked or tested dependency graph.

## Manual end-to-end acceptance

Open the local URL printed by Streamlit. Upload a small text-based PDF and generate a summary; verify displayed text and the downloaded summary. Repeat with an empty file, a renamed non-PDF, an encrypted PDF and a scanned PDF; expect useful rejection messages. Test long multi-page papers for completion and summary quality. Verify the 10 MB and 100-page limits. No real-model end-to-end run has been completed here.

## Deployment plan and privacy

Use a dedicated Linux VM/container host with a starting allocation of 16 GB RAM, 4 CPU cores and 10 GB free disk. This is a capacity estimate, not a measured requirement; benchmark representative papers and concurrent sessions before selecting a final size. CPU inference can be slow. Fine-tuning needs substantially more resources and should run separately on a suitably sized GPU host.

Launch with `python -m streamlit run app.py --server.address=0.0.0.0` behind an authenticated HTTPS reverse proxy. Keep one worker/concurrent inference request initially; concurrency control and the reverse proxy are operational setup still to implement before public deployment. Configuration caps uploads at 10 MB and extraction caps pages at 100. PDF parsing is not sandboxed; use trusted users or process isolation for hostile uploads.

The app does not persist uploaded papers or send their text to a remote inference API. Processing occurs in server memory; uploads remain subject to Streamlit session lifetime and infrastructure logging. Model downloads contact Hugging Face. Do not upload confidential documents without reviewing the host's privacy and retention policies. No hosting account has been provisioned or deployment performed.
