import streamlit as st
from loguru import logger
from app.search import search
from app.postprocess import postprocess
from app.analytics import log_query, log_click, get_top_queries
import sys
import os
sys.path.append(os.path.dirname(__file__))


# -------------------------------
# Streamlit page setup
# -------------------------------
st.set_page_config(page_title="Semantic Search Engine", layout="wide")
st.title("Semantic Search Engine")

# Session state for history and query selection
if "user_history" not in st.session_state:
    st.session_state.user_history = []
if "query" not in st.session_state:
    st.session_state.query = ""

# -------------------------------
# Sidebar: filters & analytics
# -------------------------------
st.sidebar.header("Filters")
source_filter = st.sidebar.text_input("Source (optional)")
type_filter = st.sidebar.text_input("Doc Type (optional)")

st.sidebar.header("Top Queries")
top_queries = get_top_queries(5)
if top_queries:
    for q, c in top_queries:
        st.sidebar.write(f"{q} ({c})")

# -------------------------------
# Main search input
# -------------------------------
query_input = st.text_input("Enter search query:", value=st.session_state.query)
search_triggered = st.button("Search")

# -------------------------------
# Handle autocomplete / suggestions
# -------------------------------
def search_with_suggestions(query: str):
    if not query.strip():
        return

    st.session_state.query = query
    st.session_state.user_history.append(query)

    # Log query
    log_query(query)

    # Run search
    output = search(query, filters={"source": source_filter, "type": type_filter})
    results = output["results"]
    suggestions = output["suggestions"]

    # Postprocess results (summarization)
    processed_results = postprocess(results, summarize=True, min_score=0.05)

    # -------------------------------
    # Display suggestions
    # -------------------------------
    if suggestions.get("corrected_query"):
        st.info(f"Corrected query → {suggestions['corrected_query']}")

    if suggestions.get("did_you_mean"):
        st.info("Did you mean:")
        for q in suggestions["did_you_mean"]:
            if st.button(f"🔹 {q}", key=f"didyou_{q}"):
                search_with_suggestions(q)
                return

    if suggestions.get("related_searches"):
        st.info("Related searches:")
        for q in suggestions["related_searches"]:
            if st.button(f"🔹 {q}", key=f"related_{q}"):
                search_with_suggestions(q)
                return

    # -------------------------------
    # Display results
    # -------------------------------
    st.subheader("Top Results")
    for r in processed_results:
        st.markdown(f"**[{r['score']}] {r['source']}**")
        st.write(r.get("summary", r["text"]))

        if st.button(f"Select result {r['rank']}", key=f"click_{r['rank']}"):
            log_click(query, r['rank'] - 1)
            st.success("Click recorded")

# -------------------------------
# Trigger search
# -------------------------------
if search_triggered or query_input:
    search_with_suggestions(query_input)
