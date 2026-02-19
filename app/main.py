import sys
from loguru import logger

from app.search import search, setup_autocomplete
from app.analytics import (
    log_query,
    log_click,
    get_top_queries,
)
from app.postprocess import postprocess


# -------------------------------------------------
# Session memory (for future personalization)
# -------------------------------------------------

USER_HISTORY = []


# -------------------------------------------------
# Main CLI
# -------------------------------------------------

def main():

    logger.info("Starting Search Engine CLI")

    print("\nSemantic Search Engine")
    print("Type 'exit' to quit.\n")

    # Enable autocomplete (best effort)
    setup_autocomplete()

    while True:

        try:
            query = input("Query> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if not query or query.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        # ---------------------------------------------
        # Log + history
        # ---------------------------------------------

        log_query(query)
        USER_HISTORY.append(query)

        # ---------------------------------------------
        # Search
        # ---------------------------------------------

        output = search(query)

        results = output["results"]
        suggestions = output["suggestions"]

        # ---------------------------------------------
        # Postprocess
        # ---------------------------------------------

        processed = postprocess(
            results,
            summarize=True,
            min_score=0.05,
        )

        # ---------------------------------------------
        # Suggestions
        # ---------------------------------------------

        if suggestions.get("corrected_query"):
            print(
                f"\nCorrected → {suggestions['corrected_query']}"
            )

        if suggestions.get("did_you_mean"):
            print("\nDid you mean:")
            for q in suggestions["did_you_mean"]:
                print(" •", q)

        if suggestions.get("related_searches"):
            print("\nRelated searches:")
            for q in suggestions["related_searches"]:
                print(" •", q)

        # Results
        print("\nTop results:\n")

        for r in processed:

            print(
                f"{r['rank']}. "
                f"[{r['score']}] "
                f"{r['source']}"
            )

            print(r["summary"])
            print()

        # ---------------------------------------------
        # Click tracking
        # ---------------------------------------------

        choice = input(
            "Select result number "
            "(Enter to skip): "
        ).strip()

        if choice.isdigit():

            idx = int(choice) - 1

            if 0 <= idx < len(processed):
                log_click(query, idx)
                print("Click recorded.")

        # ---------------------------------------------
        # Analytics summary
        # ---------------------------------------------

        top = get_top_queries(5)

        if top:

            print("\nPopular searches:")

            for q, c in top:
                print(f" • {q} ({c})")

        print("-" * 50)


# -------------------------------------------------
# Entry
# -------------------------------------------------

if __name__ == "__main__":
    main()
