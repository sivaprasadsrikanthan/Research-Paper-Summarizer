"""app.py is the Streamlit interface that the user interacts with.
It loads the BART model, receives the cleaned text from preprocessing, summarizes each chunk, 
and finally combines those summaries into a final hierarchical summary that is displayed in the web app."""

import tempfile

import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

from preprocess import extract_text_from_pdf, clean_text, chunk_text


st.set_page_config(page_title="AI Research Paper Summarizer (BART)", layout="wide")

st.title("AI Research Paper Summarizer")
st.markdown(
    "Upload a research paper PDF and get a concise summary.\n\n"
    "Model: **facebook/bart-large-cnn** with hierarchical chunking."
)


@st.cache_resource
def load_summarizer(model_path: str = "facebook/bart-large-cnn", device: int = -1):
    """
    Load BART model and tokenizer once and reuse across requests.
    Set device=0 if you have a GPU; keep -1 for CPU.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
    summarizer = pipeline(
        "summarization",
        model=model,
        tokenizer=tokenizer,
        device=device,
    )
    return summarizer, tokenizer


def safe_summarize(
    summarizer,
    tokenizer,
    text: str,
    max_length: int,
    min_length: int,
) -> str:
    """
    Hard-truncate the *input* to BART's max positional length (1024 tokens),
    then run the summarization pipeline. This prevents IndexError when the
    text is too long.
    """
    hard_limit = getattr(tokenizer, "model_max_length", 1024)
    hard_limit = min(hard_limit, 1024)

    enc = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=hard_limit,
    )
    safe_text = tokenizer.decode(
        enc["input_ids"][0],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )

    out = summarizer(
        safe_text,
        max_length=max_length,
        min_length=min_length,
        do_sample=False,
    )[0]["summary_text"]

    return out


def summarize_long_text_streamlit(
    text: str,
    summarizer,
    tokenizer,
    max_chunk_tokens: int = 1024,
    overlap: int = 128,
    chunk_summary_max_len: int = 200,
    final_summary_max_len: int = 256,
) -> str:
    # Hard clamp chunk size for BART
    hard_limit = getattr(tokenizer, "model_max_length", 1024)
    max_chunk_tokens = min(max_chunk_tokens, hard_limit, 1024)

    cleaned = clean_text(text)
    chunks = chunk_text(
        cleaned,
        tokenizer_name=tokenizer.name_or_path,
        max_tokens=max_chunk_tokens,
        overlap=overlap,
    )

    # Single-chunk path
    if len(chunks) == 1:
        summary = safe_summarize(
            summarizer,
            tokenizer,
            chunks[0],
            max_length=final_summary_max_len,
            min_length=50,
        )
        return summary

    # Multi-chunk: summarize each chunk first
    chunk_summaries = []
    for idx, chunk in enumerate(chunks):
        with st.spinner(f"Summarizing chunk {idx + 1} / {len(chunks)}..."):
            s = safe_summarize(
                summarizer,
                tokenizer,
                chunk,
                max_length=chunk_summary_max_len,
                min_length=50,
            )
            chunk_summaries.append(s)

    concatenated = " ".join(chunk_summaries)

    # Second-stage summarization over concatenated chunk summaries
    final_summary = safe_summarize(
        summarizer,
        tokenizer,
        concatenated,
        max_length=final_summary_max_len,
        min_length=80,
    )

    return final_summary


# ---------- Streamlit UI ----------

uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

col1, col2 = st.columns(2)

with col1:
    # Keep upper bound at 1024 for BART
    max_chunk_tokens = st.slider(
        "Max tokens per chunk",
        min_value=256,
        max_value=1024,
        value=1024,
        step=64,
        help="BART cannot handle more than 1024 tokens; values are clamped internally.",
    )
    overlap = st.slider(
        "Token overlap between chunks",
        min_value=0,
        max_value=512,
        value=128,
        step=32,
        help="Overlap helps preserve context around chunk boundaries.",
    )

with col2:
    chunk_summary_max_len = st.slider(
        "Max length of chunk summaries",
        min_value=64,
        max_value=512,
        value=220,
        step=10,
    )
    final_summary_max_len = st.slider(
        "Max length of final summary",
        min_value=64,
        max_value=768,
        value=260,
        step=10,
    )

if uploaded_file is not None:
    st.subheader("Step 1: Extracting text from PDF")

    # Save uploaded PDF to a temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = tmp.name

    raw_text = extract_text_from_pdf(tmp_path)
    cleaned_text = clean_text(raw_text)

    st.write("Preview of extracted & cleaned text (first 2000 characters):")
    st.code(cleaned_text[:2000])

    if st.button("Generate Summary"):
        summarizer, tokenizer = load_summarizer()

        with st.spinner("Summarizing the paper..."):
            summary = summarize_long_text_streamlit(
                cleaned_text,
                summarizer,
                tokenizer,
                max_chunk_tokens=max_chunk_tokens,
                overlap=overlap,
                chunk_summary_max_len=chunk_summary_max_len,
                final_summary_max_len=final_summary_max_len,
            )

        st.subheader("Generated Summary")
        st.write(summary)

        st.download_button(
            "Download Summary as .txt",
            data=summary,
            file_name="paper_summary.txt",
            mime="text/plain",
        )
