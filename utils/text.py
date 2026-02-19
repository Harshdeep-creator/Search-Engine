import re
from typing import List

import nltk
from nltk.tokenize import sent_tokenize

# Ensure tokenizer resources are available
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")


# Default chunking config
DEFAULT_CHUNK_SIZE = 300    # words
DEFAULT_CHUNK_OVERLAP = 50  # words


def clean_text(text: str) -> str:
    """
    Cleans raw text for downstream NLP tasks.

    Steps:
    - Lowercase
    - Remove non-textual junk
    - Normalize whitespace
    """
    if not text:
        return ""

    text = text.lower()

    # Remove non-printable characters
    text = re.sub(r"[^\x09\x0a\x0d\x20-\x7e]", " ", text)

    # Collapse multiple spaces/newlines
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def tokenize_sentences(text: str) -> List[str]:
    """
    Splits text into sentences using NLTK.
    """
    if not text:
        return []

    return sent_tokenize(text)


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP
) -> List[str]:
    """
    Splits text into overlapping chunks by word count.

    Returns:
        List[str]: clean text chunks ready for embedding
    """
    if not text:
        return []

    words = text.split()
    chunks = []

    start = 0
    total_words = len(words)

    while start < total_words:
        end = start + chunk_size
        chunk_words = words[start:end]

        if chunk_words:
            chunks.append(" ".join(chunk_words))

        start = end - overlap
        if start < 0:
            start = 0

    return chunks


def preprocess_text(
    raw_text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP
) -> List[str]:
    """
    Full preprocessing pipeline:
    raw text → clean → chunk

    This is the main function other modules should call.
    """
    cleaned = clean_text(raw_text)
    return chunk_text(cleaned, chunk_size, overlap)
