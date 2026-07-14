"""
Earnings call transcript summarization.

Extracts text from a PDF transcript, cleans boilerplate, splits it into
chunks, summarizes each chunk with a Hugging Face summarization pipeline,
then produces one final combined summary.
"""

import logging
import re

import fitz  # PyMuPDF
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from config import CHUNK_SIZE, SUMMARIZATION_MODEL

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

_UNWANTED_PHRASES = [
    "Ladies and gentlemen",
    "Operator",
    "Conference Call",
    "Safe Harbor Statement",
    "Thank you",
    "Over to the management",
]

_tokenizer = None
_model = None


def get_summarizer():
    """Lazily load the tokenizer + model (slow, do it once)."""
    global _tokenizer, _model
    if _model is None:
        logger.info("Loading summarization model: %s", SUMMARIZATION_MODEL)
        _tokenizer = AutoTokenizer.from_pretrained(SUMMARIZATION_MODEL)
        _model = AutoModelForSeq2SeqLM.from_pretrained(SUMMARIZATION_MODEL)
    return _tokenizer, _model


def _summarize_text(text: str, max_length: int = 120, min_length: int = 40) -> str:
    """Run one piece of text through the model directly (bypasses pipeline() task registry)."""
    tokenizer, model = get_summarizer()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
    summary_ids = model.generate(
        inputs["input_ids"],
        max_length=max_length,
        min_length=min_length,
        do_sample=False,
    )
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)


def extract_text_from_pdf(pdf_path: str) -> str:
    doc = fitz.open(pdf_path)
    text = "".join(page.get_text() for page in doc)
    doc.close()
    return text


def clean_text(text: str) -> str:
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"Page\s+\d+", "", text)
    for phrase in _UNWANTED_PHRASES:
        text = text.replace(phrase, "")
    return text.strip()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE) -> list[str]:
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def summarize_long_text(text: str) -> str:
    """Summarize a long transcript via chunk-then-combine summarization."""
    chunks = chunk_text(text)

    chunk_summaries = []
    for chunk in chunks:
        try:
            chunk_summaries.append(_summarize_text(chunk, max_length=120, min_length=40))
        except Exception:
            logger.exception("Failed to summarize a chunk")

    if not chunk_summaries:
        return "Summarization failed for all chunks."

    combined = " ".join(chunk_summaries)

    # Second pass: summarize the combined chunk-summaries for a tighter final result
    try:
        return _summarize_text(combined, max_length=150, min_length=60)
    except Exception:
        logger.exception("Final summarization pass failed, returning combined summary")
        return combined


def generate_earnings_summary(pdf_path: str) -> str:
    text = extract_text_from_pdf(pdf_path)
    cleaned = clean_text(text)
    return summarize_long_text(cleaned)
