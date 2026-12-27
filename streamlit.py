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
if "active_query" not in st.session_state:
    st.session_state.active_query = ""
if "pending_query" not in st.session_state:
    st.session_state.pending_query = None
if "search_output" not in st.session_state:
    st.session_state.search_output = None
if "processed_results" not in st.session_state:
    st.session_state.processed_results = None

# -------------------------------
# Sidebar: Filters & Analytics
# -------------------------------
st.sidebar.header("Filters")
source_filter = st.sidebar.text_input("Source (optional)")
type_filter = st.sidebar.text_input("Doc Type (optional)")

st.sidebar.header("Top Queries")
top_queries_container = st.sidebar.container()

# -------------------------------
# Main search input
# -------------------------------
with st.form("search_form"):
    query_input = st.text_input(
        "Enter search query:",
        key="query"
    )
    search_triggered = st.form_submit_button("Search")

# -------------------------------
# Search callbacks & helpers
# -------------------------------
def select_suggestion(query: str):
    st.session_state.query = query
    st.session_state.pending_query = query


def run_search(query: str):
    if not query.strip():
        return

    st.session_state.active_query = query
    st.session_state.user_history.append(query)

    # Log query
    log_query(query)

    # Run search
    output = search(query, filters={"source": source_filter, "type": type_filter})

    # Option 2: Postprocess results
    processed_results = postprocess(output["results"], summarize=True, min_score=0.05)

    st.session_state.search_output = output
    st.session_state.processed_results = processed_results


def render_results(query: str, output: dict, processed_results):
    # -------------------------------
    # Display suggestions
    # -------------------------------
    suggestions = output.get("suggestions", {})
    if suggestions.get("corrected_query"):
        st.info(f"Corrected query → {suggestions['corrected_query']}")
    if suggestions.get("did_you_mean"):
        st.info("Did you mean:")
        for q in suggestions["did_you_mean"]:
            st.button(
                f"🔹 {q}",
                key=f"didyou_{q}",
                on_click=select_suggestion,
                args=(q,),
            )
    if suggestions.get("related_searches"):
        st.info("Related searches:")
        for q in suggestions["related_searches"]:
            st.button(
                f"🔹 {q}",
                key=f"related_{q}",
                on_click=select_suggestion,
                args=(q,),
            )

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
if search_triggered:
    run_search(query_input)
elif st.session_state.pending_query is not None:
    pending_query = st.session_state.pending_query
    st.session_state.pending_query = None
    run_search(pending_query)

with top_queries_container:
    top_queries = get_top_queries(5)
    if top_queries:
        for q, c in top_queries:
            st.write(f"{q} ({c})")

if st.session_state.search_output is not None:
    render_results(
        st.session_state.active_query,
        st.session_state.search_output,
        st.session_state.processed_results,
    )
