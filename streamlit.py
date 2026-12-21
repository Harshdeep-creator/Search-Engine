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

# -------------------------------
# Session state for history
# -------------------------------
if "user_history" not in st.session_state:
    st.session_state.user_history = []
if "query" not in st.session_state:
    st.session_state.query = ""

# -------------------------------
# Sidebar: Filters & Analytics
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
# Search function wrapper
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

    # Option 2: Postprocess results
    processed_results = postprocess(output["results"], summarize=True, min_score=0.05)

    # -------------------------------
    # Display suggestions
    # -------------------------------
    suggestions = output.get("suggestions", {})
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
    # Display results (Option 1)
    # -------------------------------
    st.subheader("Top Results")
    if processed_results:
        # Ensure it's a list of dicts
        if isinstance(processed_results, list):
            for r in processed_results:
                # Some entries may not have score/source keys
                score = r.get("score", 0)
                source = r.get("source", "unknown")
                text = r.get("summary", r.get("text", ""))

                st.markdown(f"**[{score:.2f}] {source}**")
                st.write(text)

                if st.button(f"Select result", key=f"click_{score}"):
                    log_click(query, r)
                    st.success("Click recorded")
        else:
            # Fallback: processed_results is a string or single object
            st.write(processed_results)
    else:
        st.write("No results found.")


        # -------------------------------
        # Optional: Display clusters if postprocess returns them
        # -------------------------------
        if hasattr(processed_results, "clusters") and processed_results.clusters:
            st.subheader("Clusters")
            for cluster_name, docs in processed_results.clusters.items():
                st.markdown(f"**{cluster_name}**")
                for doc in docs:
                    st.write(doc.get("summary", doc["text"]))

# -------------------------------
# Trigger search
# -------------------------------
if search_triggered or query_input:
    search_with_suggestions(query_input)
