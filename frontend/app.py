"""
Streamlit frontend for the RAG Web Agent.
Run with: streamlit run frontend/app.py
"""

import time
import requests
import streamlit as st

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MCP RAG Web Agent",
    layout="wide",
    initial_sidebar_state="expanded",
)


BACKEND_URL = "http://localhost:8000/api"


# ── Session state ────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []

if "last_answer" not in st.session_state:
    st.session_state.last_answer = None


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("RAG Web Agent")
    st.caption("v1.0")

    st.subheader("🛠 Tools")
    st.write("**rag_search** — Local ML FAQ (Chroma)")
    st.write("**web_search** — Live web (Firecrawl)")

    st.divider()

    st.subheader("📂 History")

    if not st.session_state.history:
        st.info("No queries yet.")
    else:
        for entry in reversed(st.session_state.history[-10:]):
            short_q = entry["query"][:55] + (
                "…" if len(entry["query"]) > 55 else ""
            )

            with st.container(border=True):
                st.write(short_q)
                st.caption(f"{entry['elapsed']:.1f}s")

    if st.session_state.history:
        if st.button("Clear history", use_container_width=True):
            st.session_state.history = []
            st.session_state.last_answer = None
            st.rerun()


# ── Main panel ───────────────────────────────────────────────────────────────
col_main, _ = st.columns([3, 1])

with col_main:
    st.title("RAG Web Agent")
    st.caption("LangGraph · Chroma · Firecrawl · FastAPI")

    # Suggested questions
    suggestions = [
        "How do I avoid overfitting?",
        "What is data leakage?",
        "Latest trends in LLM fine-tuning?",
        "When should I use deep learning?",
    ]

    st.subheader("Suggested Queries")

    cols = st.columns(len(suggestions))
    chosen_suggestion = None

    for col, sug in zip(cols, suggestions):
        with col:
            if st.button(sug, key=f"sug_{sug}", use_container_width=True):
                chosen_suggestion = sug

    st.divider()

    # Query input
    default_val = chosen_suggestion or ""

    query = st.text_area(
        "Your question",
        value=default_val,
        placeholder="Ask anything — ML concepts, latest research, general topics...",
        height=110,
        key="query_input",
    )

    run_col, _ = st.columns([1, 4])

    with run_col:
        run = st.button("Ask Agent", use_container_width=True)

    # ── Execute ─────────────────────────────────────────────────────────────
    if run and query.strip():
        with st.spinner("Agent thinking..."):
            t0 = time.time()

            try:
                resp = requests.post(
                    f"{BACKEND_URL}/query",
                    json={"query": query.strip()},
                    timeout=120,
                )

                resp.raise_for_status()

                data = resp.json()
                answer = data["answer"]
                elapsed = time.time() - t0

                #entry = {
                    #"query": query.strip(),
                    #"answer": answer,
                    #"elapsed": elapsed,
                #}
                entry = {
                 "query": query.strip(),
                 "answer": data["answer"],
                 "elapsed": elapsed,
                 "tools_used": data.get("tools_used", []),
                     }

                st.session_state.history.append(entry)
                st.session_state.last_answer = entry

            except requests.exceptions.ConnectionError:
                st.error(
                    "Cannot connect to backend. "
                    "Make sure FastAPI is running on port 8000."
                )

            except requests.exceptions.HTTPError as e:
                st.error(f"Backend error: {e.response.text}")

            except Exception as e:
                st.error(f"Unexpected error: {e}")

    # ── Display last answer ─────────────────────────────────────────────────
    if st.session_state.last_answer:
        entry = st.session_state.last_answer

        st.success(f"Completed in {entry['elapsed']:.1f}s")

        st.subheader("Answer")
        st.write(entry["answer"])

    elif not run:
        st.info(
            """
            Ask a question above.

            The agent will automatically choose between:
            - Local ML knowledge
            - Live web search
            """
        )