from typing import List, Dict, Optional
from datetime import datetime
import numpy as np
from collections import defaultdict
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from transformers import pipeline
from loguru import logger


# -------------------------------------------------
# Load summarizer lazily
# -------------------------------------------------
_embedder = None


def get_embedder():
    global _embedder

    if _embedder is None:
        logger.info("Loading embedding model")
        _embedder = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

    return _embedder

_summarizer = None


def get_summarizer():
    global _summarizer
    if _summarizer is None:
        logger.info("Loading summarization model")
        _summarizer = pipeline(
            "summarization",
            model="sshleifer/distilbart-cnn-12-6",
        )
    return _summarizer


# -------------------------------------------------
# Result filtering
# -------------------------------------------------
def apply_filters(
    results: List[Dict],
    source: Optional[str] = None,
    doc_type: Optional[str] = None,
    min_score: float = 0.0,
) -> List[Dict]:
    filtered = []

    for r in results:
        if r["score"] < min_score:
            continue

        if source and r.get("source") != source:
            continue

        if doc_type and not r.get("source", "").endswith(doc_type):
            continue

        filtered.append(r)

    return filtered


# -------------------------------------------------
# Summarization
# -------------------------------------------------
def summarize_results(
    results: List[Dict],
    max_results: int = 3,
    max_length: int = 60,
) -> List[Dict]:
    if not results:
        return results

    summarizer = get_summarizer()

    for r in results[:max_results]:
        try:
            summary = summarizer(
                r["text"],
                max_length=max_length,
                min_length=25,
                do_sample=False,
            )[0]["summary_text"]

            r["summary"] = summary
        except Exception as e:
            logger.warning(f"Summarization failed: {e}")
            r["summary"] = r["text"]

    return results


# -------------------------------------------------
# Personalization
# -------------------------------------------------

def personalize_results(
    results: List[Dict],
    user_history: List[str],
) -> List[Dict]:

    if not results or not user_history:
        return results

    embedder = get_embedder()

    hist_emb = embedder.encode(user_history).mean(axis=0)

    for r in results:
        emb = embedder.encode(r["text"])
        sim = np.dot(hist_emb, emb)

        # small boost
        r["score"] += float(sim) * 0.05

    return sorted(results, key=lambda x: x["score"], reverse=True)

# -------------------------------------------------
# Semantic Clustering
# -------------------------------------------------

def cluster_results(
    results: List[Dict],
    k: int = 3,
) -> Dict[str, List[Dict]]:

    if len(results) < k:
        return {"All Results": results}

    embedder = get_embedder()

    texts = [r["text"] for r in results]
    emb = embedder.encode(texts)

    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42,
    )

    labels = kmeans.fit_predict(emb)

    clusters = defaultdict(list)

    for r, l in zip(results, labels):
        clusters[f"Cluster {l+1}"].append(r)

    return dict(clusters)

# -------------------------------------------------
# Formatting
# -------------------------------------------------
def format_results(results: List[Dict]) -> List[Dict]:
    formatted = []

    for i, r in enumerate(results, 1):
        formatted.append({
            "rank": i,
            "score": round(r["score"], 4),
            "source": r.get("source", "unknown"),
            "summary": r.get("summary", r["text"]),
            "timestamp": datetime.utcnow().isoformat(),
        })

    return formatted


# -------------------------------------------------
# Full postprocessing pipeline
# -------------------------------------------------
def postprocess(
    results: List[Dict],
    *,
    source: Optional[str] = None,
    doc_type: Optional[str] = None,
    min_score: float = 0.0,
    summarize: bool = True,
    personalize: bool = True,
    cluster: bool = True,
    user_history: Optional[List[str]] = None,
) -> Dict:

    logger.info("Postprocessing search results")

    # 1. Filters
    results = apply_filters(
        results,
        source=source,
        doc_type=doc_type,
        min_score=min_score,
    )

    # 2. Summarization
    if summarize:
        results = summarize_results(results)

    # 3. Personalization
    if personalize and user_history:
        results = personalize_results(
            results,
            user_history
        )

    # 4. Formatting
    results = format_results(results)

    # 5. Clustering
    clusters = None

    if cluster:
        clusters = cluster_results(results)

    return {
        "results": results,
        "clusters": clusters,
    }
