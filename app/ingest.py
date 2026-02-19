from pathlib import Path
from typing import List, Dict
import logging
import json

from utils.files import load_documents
from utils.text import preprocess_text

logger = logging.getLogger(__name__)


INDEX_DIR = Path("data/index")
CHUNKS_FILE = INDEX_DIR / "chunks.json"


def ingest_documents(docs_path: str = "data/docs") -> List[Dict]:
    """
    End-to-end ingestion pipeline:
    - Load raw documents
    - Clean and chunk text
    - Assign document and chunk IDs
    - Persist processed chunks to disk
    """
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    raw_documents = load_documents(docs_path)
    logger.info(f"Starting ingestion for {len(raw_documents)} documents")

    all_chunks = []
    doc_id_counter = 0
    chunk_id_counter = 0

    for doc in raw_documents:
        doc_id = doc_id_counter
        doc_id_counter += 1

        chunks = preprocess_text(doc["raw_text"])

        for chunk_text in chunks:
            all_chunks.append({
                "chunk_id": chunk_id_counter,
                "doc_id": doc_id,
                "filename": doc["filename"],
                "filepath": doc["filepath"],
                "text": chunk_text
            })
            chunk_id_counter += 1

        logger.info(
            f"Document '{doc['filename']}' → {len(chunks)} chunks"
        )

    _save_chunks(all_chunks)

    logger.info(
        f"Ingestion complete: {len(all_chunks)} total chunks saved"
    )
    return all_chunks


def _save_chunks(chunks: List[Dict]) -> None:
    """
    Persist processed chunks to disk.
    """
    with CHUNKS_FILE.open("w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    logger.info(f"Chunks written to {CHUNKS_FILE}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )
    ingest_documents()
