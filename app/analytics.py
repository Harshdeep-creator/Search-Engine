import os
import json
from collections import Counter
from datetime import datetime
from loguru import logger

# -------------------------------------------------
# Paths
# -------------------------------------------------
ANALYTICS_DIR = "data/analytics"
os.makedirs(ANALYTICS_DIR, exist_ok=True)

QUERIES_PATH = os.path.join(ANALYTICS_DIR, "queries.json")
CLICKS_PATH = os.path.join(ANALYTICS_DIR, "clicks.json")


# -------------------------------------------------
# Load existing analytics
# -------------------------------------------------
def _load_json(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


queries_log = _load_json(QUERIES_PATH)  # {query: count}
clicks_log = _load_json(CLICKS_PATH)    # {query: {result_idx: count}}


# -------------------------------------------------
# Save functions
# -------------------------------------------------
def _save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# -------------------------------------------------
# Analytics API
# -------------------------------------------------
def log_query(query: str):
    """
    Increment count for a query
    """
    queries_log[query] = queries_log.get(query, 0) + 1
    _save_json(QUERIES_PATH, queries_log)
    logger.info(f"Logged query: '{query}'")


def log_click(query: str, result_idx: int):
    """
    Record when a user clicks or selects a result for a query
    """
    if query not in clicks_log:
        clicks_log[query] = {}

    clicks_log[query][str(result_idx)] = clicks_log[query].get(str(result_idx), 0) + 1
    _save_json(CLICKS_PATH, clicks_log)
    logger.info(f"Logged click: query='{query}', result_idx={result_idx}")


def get_top_queries(n: int = 10):
    """
    Return the n most popular queries
    """
    counter = Counter(queries_log)
    return counter.most_common(n)


def get_top_results(query: str, n: int = 5):
    """
    Return the n most clicked results for a query
    """
    if query not in clicks_log:
        return []
    counter = Counter(clicks_log[query])
    return counter.most_common(n)


# -------------------------------------------------
# CLI tester
# -------------------------------------------------
if __name__ == "__main__":
    log_query("artificial intelligence")
    log_query("deep learning")
    log_click("artificial intelligence", 0)
    log_click("artificial intelligence", 1)
    log_click("deep learning", 0)

    print("Top queries:", get_top_queries())
    print("Top results for 'artificial intelligence':", get_top_results("artificial intelligence"))
