import json
import os
from typing import Dict, List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from loguru import logger


# -------------------------------------------------
# Paths
# -------------------------------------------------
INDEX_DIR = "data/index"
CHUNKS_PATH = os.path.join(INDEX_DIR, "chunks.json")
META_PATH = os.path.join(INDEX_DIR, "metadata.json")
FAISS_PATH = os.path.join(INDEX_DIR, "faiss.index")


# -------------------------------------------------
# Load processed chunks
# -------------------------------------------------
with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
    chunks: List[Dict] = json.load(f)

logger.info(f"Loaded {len(chunks)} total chunks")


# -------------------------------------------------
# Load or initialize metadata
# -------------------------------------------------
if os.path.exists(META_PATH):
    with open(META_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
else:
    metadata = {}

indexed_ids = set(int(k) for k in metadata.keys())
logger.info(f"{len(indexed_ids)} chunks already indexed")


# -------------------------------------------------
# Identify NEW chunks
# -------------------------------------------------
new_chunks = []
new_ids = []

for idx, chunk in enumerate(chunks):
    if idx not in indexed_ids:
        new_chunks.append(chunk)
        new_ids.append(idx)

if not new_chunks:
    logger.warning("No new chunks detected. Index is up to date.")
    exit(0)

logger.info(f"Detected {len(new_chunks)} new chunks to index")


# -------------------------------------------------
# Load embedding model
# -------------------------------------------------
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


# -------------------------------------------------
# Generate embeddings for NEW chunks only
# -------------------------------------------------
texts = [c["text"] for c in new_chunks]

embeddings = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True,
)

embeddings = np.array(embeddings).astype("float32")


# -------------------------------------------------
# Load or create FAISS index
# -------------------------------------------------
dim = embeddings.shape[1]

if os.path.exists(FAISS_PATH):
    index = faiss.read_index(FAISS_PATH)
    logger.info("Loaded existing FAISS index")
else:
    index = faiss.IndexFlatIP(dim)
    logger.info("Created new FAISS index")


# -------------------------------------------------
# Append vectors
# -------------------------------------------------
index.add(embeddings)
logger.info(f"FAISS index now contains {index.ntotal} vectors")


# -------------------------------------------------
# Update metadata
# -------------------------------------------------
for idx, chunk in zip(new_ids, new_chunks):
    metadata[str(idx)] = {
        "source": chunk.get("filename", "unknown"),
        "doc_id": chunk.get("doc_id"),
    }


# -------------------------------------------------
# Persist everything
# -------------------------------------------------
faiss.write_index(index, FAISS_PATH)

with open(META_PATH, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

logger.info("Index and metadata successfully updated")
logger.info("Incremental indexing complete")
