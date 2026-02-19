import streamlit as st
from loguru import logger
from app.search import search
from app.postprocess import postprocess
from app.analytics import log_query, log_click, get_top_queries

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
        st.warning("Please enter a valid query.")
        return

    st.session_state.query = query
    st.session_state.user_history.append(query)

    # Log query
    log_query(query)

    # Run search
    output = search(query, filters={"source": source_filter, "type": type_filter})
    results = output.get("results", [])
    suggestions = output.get("suggestions", {})

    # Postprocess results (summarization)
    processed_results = postprocess(results, summarize=True, min_score=0.05)


    st.write("Raw search output:", output)
    st.write("Processed results:", processed_results)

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
    if not processed_results:
        st.info("No results found for this query.")
        return

    for r in processed_results:
        if isinstance(r, dict):
            with st.expander(f"Score: {r.get('score', 'N/A')} | Source: {r.get('source', 'Unknown')}"):
                st.markdown(f"**Source:** {r.get('source', 'Unknown')}")
                st.markdown(f"**Score:** {r.get('score', 'N/A')}")
                st.write(r.get("summary", r.get("text", "No content available")))

                # Copy button
                st.code(r.get("summary", r.get("text", "")), language="text")

                # Log click
                if st.button(f"Select result {r.get('rank', '?')}", key=f"click_{r.get('rank', '?')}"):
                    log_click(query, r.get('rank', 0))
                    st.success("Click recorded")
        else:
            st.write(r)

# -------------------------------
# Trigger search
# -------------------------------
if search_triggered or query_input:
    search_with_suggestions(query_input)
