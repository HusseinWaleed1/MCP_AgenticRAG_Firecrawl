# RAG Web Agent

Agentic RAG system powered by **LangGraph**, **Chroma**, **Firecrawl**, and **FastAPI** with a **Streamlit** UI.

## Architecture

```
User Query
    │
    ▼
Streamlit UI  ──POST /api/query──▶  FastAPI Backend
                                          │
                                    LangGraph Agent
                                    ┌─────┴──────┐
                                    ▼            ▼
                              rag_search    web_search
                              (Chroma)     (Firecrawl)
                                    └─────┬──────┘
                                          ▼
                                     Final Answer
```

## Tech Stack

| Layer       | Technology                      |
|-------------|----------------------------------|
| Agent       | LangGraph + OpenAI GPT-4o-mini  |
| Vector DB   | Chroma (local, no Docker needed)|
| Web Search  | Firecrawl API (cached 6h)       |
| Embeddings  | nomic-ai/nomic-embed-text-v1.5  |
| Backend     | FastAPI + Uvicorn               |
| Frontend    | Streamlit                       |

## Setup

```bash
# 1. Clone & enter
git clone <repo-url>
cd rag-web-agent

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Edit .env with your API keys

# 4. Start backend (auto-seeds Chroma on first run)
uvicorn backend.main:app --reload

# 5. Start frontend (new terminal)
streamlit run frontend/app.py
```

## Project Structure

```
rag-web-agent/
├── backend/
│   ├── main.py                  # FastAPI app entry point
│   └── src/
│       ├── agent/
│       │   └── graph.py         # LangGraph agent + tool definitions
│       ├── rag/
│       │   ├── embeddings.py    # HuggingFace embedding wrapper
│       │   ├── vector_store.py  # Chroma VDB wrapper
│       │   └── faq_data.py      # ML FAQ data + collection seeder
│       ├── api/
│       │   └── routes.py        # FastAPI routes
│       └── utils/
│           └── firecrawl_search.py  # Firecrawl wrapper + disk cache
├── frontend/
│   └── app.py                   # Streamlit UI
├── .env.example
├── .gitignore
└── requirements.txt
```

## Caching

Firecrawl results are cached in `.cache/firecrawl/` for **6 hours** to reduce API calls.

## Notes

- Chroma DB is stored in `chroma_db/` (auto-created, git-ignored).
- The ML FAQ collection is seeded automatically on first backend start.
- To use a different LLM, set `OPENAI_MODEL` in `.env`.
