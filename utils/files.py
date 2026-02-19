from pathlib import Path
from typing import List, Dict
import logging

from pypdf import PdfReader

logger = logging.getLogger(__name__)


SUPPORTED_EXTENSIONS = {".txt", ".pdf"}
MIN_TEXT_LENGTH = 50  # avoid indexing empty or junk files


def load_documents(docs_path: str) -> List[Dict]:
    """
    Reads documents from a directory and returns raw text with metadata.

    Args:
        docs_path (str): Path to data/docs directory

    Returns:
        List[Dict]: List of documents with raw text and metadata
    """
    documents = []
    docs_dir = Path(docs_path)

    if not docs_dir.exists() or not docs_dir.is_dir():
        logger.error(f"Invalid documents directory: {docs_path}")
        return documents

    files = [
        f for f in docs_dir.rglob("*")
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    logger.info(f"Discovered {len(files)} candidate files")

    for file_path in files:
        try:
            text = _extract_text(file_path)

            if not text or len(text.strip()) < MIN_TEXT_LENGTH:
                logger.warning(f"Skipped (empty/short): {file_path.name}")
                continue

            documents.append({
                "filename": file_path.name,
                "filepath": str(file_path),
                "filetype": file_path.suffix.lower().lstrip("."),
                "raw_text": text
            })

        except Exception as e:
            logger.exception(f"Failed to process {file_path.name}: {e}")

    logger.info(f"Successfully loaded {len(documents)} documents")
    return documents


def _extract_text(file_path: Path) -> str:
    """
    Routes file to correct reader based on extension.
    """
    suffix = file_path.suffix.lower()

    if suffix == ".txt":
        return _read_txt(file_path)
    elif suffix == ".pdf":
        return _read_pdf(file_path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")


def _read_txt(file_path: Path) -> str:
    """
    Reads plain text files safely.
    """
    try:
        return file_path.read_text(encoding="utf-8", errors="ignore")
    except Exception as e:
        logger.exception(f"TXT read failed: {file_path.name}")
        raise e


def _read_pdf(file_path: Path) -> str:
    """
    Extracts text from PDF page by page.
    """
    reader = PdfReader(file_path)
    pages_text = []

    for page_num, page in enumerate(reader.pages):
        try:
            page_text = page.extract_text()
            if page_text:
                pages_text.append(page_text)
        except Exception:
            logger.warning(
                f"Failed extracting page {page_num} in {file_path.name}"
            )

    return "\n".join(pages_text)
