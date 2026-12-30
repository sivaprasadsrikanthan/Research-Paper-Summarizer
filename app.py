"""Provide a bounded, in-memory PDF summarization interface.
Reuse one model and display actionable processing errors.
"""
import streamlit as st
from preprocess import extract_text_from_pdf, PDFError
from inference import summarize_recursive

# Cache model weights across requests without caching uploaded documents.
@st.cache_resource
def load_summarizer():
    from transformers import AutoTokenizer, pipeline
    tokenizer = AutoTokenizer.from_pretrained('facebook/bart-large-cnn')
    return pipeline('summarization', model='facebook/bart-large-cnn', tokenizer=tokenizer, device=-1), tokenizer

st.title('Research Paper Summarizer')
st.caption('Limit: 10 MB and 100 pages. Text PDFs only; OCR is not included.')
st.info('PDFs are processed in server memory and are not saved by this app. Do not upload confidential material to an untrusted host. The model is downloaded from Hugging Face on first use; uploaded text is processed locally on the server. Hosting infrastructure may maintain its own logs.')
file = st.file_uploader('Upload PDF', type=['pdf'])
chunk_limit = st.slider('Input token limit', 256, 1024, 1024, 64)
overlap = st.slider('Overlap tokens', 0, chunk_limit - 3, min(128, chunk_limit - 3))
maximum = st.slider('Summary maximum tokens', 32, min(512, chunk_limit - 3), min(200, chunk_limit - 3))
minimum = st.slider('Summary minimum tokens', 0, maximum - 1, min(30, maximum - 1))
if file is not None and st.button('Generate Summary'):
    try:
        text = extract_text_from_pdf(file)
        with st.spinner('Loading model and summarizing...'):
            model, tokenizer = load_summarizer()
            summary = summarize_recursive(text, model, tokenizer, max_chunk_tokens=chunk_limit, overlap=overlap, chunk_summary_max_len=maximum, final_summary_max_len=maximum, min_length=minimum)
        st.write(summary)
        st.download_button('Download summary', summary, 'paper_summary.txt')
    except (PDFError, ValueError) as exc:
        st.error(str(exc))
    except Exception:
        st.error('Model processing failed. Check server resources, model availability and server diagnostics.')
