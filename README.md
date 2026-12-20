# RAG Agent

A Retrieval-Augmented Generation (RAG) agent built with LangChain, LangGraph, Qdrant, and Streamlit.

The agent generates multiple query variants, retrieves documents using hybrid search (dense + sparse) with reciprocal rank fusion, generates an answer, grades it for hallucinations, and retries with a rewritten question if the answer is not grounded.

## Tech Stack

- **LangGraph** — stateful agent with grading and retry logic
- **LangChain** — RAG pipeline orchestration
- **Qdrant** — persistent vector store with hybrid search (dense + sparse)
- **FastEmbed** — local sparse (BM25) embeddings for keyword matching
- **OpenAI** — configurable embeddings and chat models (default provider)
- **Ollama** — optional local provider for chat + embeddings (set `USE_OLLAMA=true`)
- **Streamlit** — chat UI
- **LangSmith** — tracing and observability
- **Docker** — containerization

## Project Structure

```
adaptive_rag/
├── app/
│   ├── __init__.py         # makes app a Python package
│   ├── agent.py            # LangGraph agent — retrieve, generate, grade, retry
│   ├── chat_history.py     # PostgreSQL-backed persistent chat history
│   ├── config.py           # env-based configuration
│   ├── check.py            # verify Qdrant collection vector config
│   ├── ingest.py           # build Qdrant index (run once)
│   ├── llm.py              # provider factories — OpenAI or Ollama chat/embeddings
│   ├── logging_config.py   # structured logging (dev/json)
│   ├── rag.py              # multi-query + hybrid search + reciprocal rank fusion
│   └── streamlit_app.py    # Streamlit chat UI
├── eval/
│   ├── testset.json        # small evaluation dataset
│   └── evaluate.py         # RAGAS evaluation script
├── .env                    # API keys (never commit)
├── .env.example            # template
├── pyproject.toml          # dependencies and package metadata
├── langgraph.json          # LangGraph Studio config
├── Dockerfile
├── docker-compose.yml
├── docker-compose.debug.yml # optional override: run the app under debugpy
└── README.md
```

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         INGESTION (run once)                        │
│                                                                     │
│  Source URLs                                                        │
│      │                                                              │
│      ▼                                                              │
│  WebBaseLoader + BeautifulSoup  (fetch & parse HTML)                │
│      │                                                              │
│      ▼                                                              │
│  RecursiveCharacterTextSplitter (400 tokens, 50 overlap)            │
│      │                                                              │
│      ├──► Embedding model (OpenAI or Ollama) → dense vectors        │
│      └──► FastEmbed BM25                      → sparse vectors      │
│                          │                                          │
│                          ▼                                          │
│                   Qdrant Collection                                 │
│              (hybrid index: dense + sparse)                         │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                      RETRIEVAL  (per query)                         │
│                                                                     │
│  User Question                                                      │
│      │                                                              │
│      ▼                                                              │
│  Multi-Query Generation  (LLM generates 5 query variants)           │
│      │                                                              │
│      ▼  (for each variant)                                          │
│  Hybrid Search in Qdrant  (dense cosine + BM25 sparse)              │
│      │                                                              │
│      ▼                                                              │
│  Reciprocal Rank Fusion   (merge ranked lists → top 5 docs)         │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                    AGENT GRAPH  (LangGraph)                         │
│                                                                     │
│                       ┌──────────┐                                  │
│                       │ retrieve │◄─────────────────┐               │
│                       └────┬─────┘                  │               │
│                            │                        │               │
│                            ▼                        │               │
│                       ┌──────────┐           ┌──────┴───────┐       │
│                       │ generate │           │   rewrite_   │       │
│                       └────┬─────┘           │   question   │       │
│                            │                 └──────────────┘       │
│                            ▼                        ▲               │
│                     ┌────────────┐                  │               │
│                     │   grade_   │  not grounded,   │               │
│                     │   answer   │  retries left ───┘               │
│                     └─────┬──────┘                                  │
│                           │                                         │
│              ┌────────────┼─────────────┐                           │
│              │            │             │                           │
│           grounded   not grounded    max retries                    │
│              │        retries left    exceeded                      │
│              ▼                           ▼                          │
│             END                      ┌──────────┐                   │
│                                      │ fallback │──► END            │
│                                      └──────────┘                   │
└─────────────────────────────────────────────────────────────────────┘
```

**Why each component exists:**

| Component | Why |
|-----------|-----|
| Multi-query generation | A single query may miss relevant docs due to vocabulary mismatch — 5 variants improve recall |
| Hybrid search (dense + sparse) | Dense embeddings excel at semantic similarity; BM25 catches exact keywords, names, acronyms |
| Reciprocal Rank Fusion | Merges ranked results from multiple query variants without requiring score normalization |
| LangGraph agent | Enables stateful retry loop — grade → rewrite → retrieve again if answer is not grounded |
| Answer grading | Guards against hallucinations before returning a response to the user |

## Prerequisites

- Python 3.12
- Docker Desktop
- OpenAI API key — or a running [Ollama](https://ollama.com) server if you set `USE_OLLAMA=true`
- LangSmith API key (optional, for tracing)

## Getting Started

### 1. Clone and configure

```bash
git clone <your-repo-url>
cd adaptive_rag
cp .env.example .env
# Edit .env and fill in your API keys
```

### 2. Install dependencies

```bash
uv sync
```

### 3. Start Qdrant and ingest documents

```bash
# Start Qdrant
docker compose up qdrant -d

# Build the vector index (run once, or after changing sources/models)
python -m app.ingest https://lilianweng.github.io/posts/2023-06-23-agent/
```

### 4. Run locally

```bash
streamlit run app/streamlit_app.py
```

Open `http://localhost:8501`.

## Run with Docker Compose

```bash
# First run — build and start
docker compose up --build -d

# Ingest documents into the running container
docker compose exec app python -m app.ingest https://lilianweng.github.io/posts/2023-06-23-agent/

# View logs
docker compose logs -f app
```

Open `http://localhost:8501`.

### Debugging in the container (optional)

`docker-compose.debug.yml` builds the image with the `debug` extra (`debugpy`, not installed otherwise) and starts Streamlit under debugpy on port `5678`:

```bash
docker compose -f docker-compose.yml -f docker-compose.debug.yml up --build -d
```

The app **blocks at startup until a debugger attaches** (`--wait-for-client`), so attach from VS Code (Python: Remote Attach, host `localhost`, port `5678`) before opening the UI.

## LangGraph Studio (browser)

```bash
uv add langgraph-cli
langgraph dev
```

Open: `https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024`

## Environment Variables

| Variable                     | Required | Default                  | Description                                          |
|------------------------------|----------|--------------------------|------------------------------------------------------|
| `OPENAI_API_KEY`             | Yes¹     | —                        | OpenAI API key (not needed when `USE_OLLAMA=true`)   |
| `OPENAI_CHAT_MODEL`          | No       | `gpt-4o-mini`            | Model for generation, grading, and rewriting         |
| `OPENAI_QUERY_MODEL`         | No       | same as chat model       | Model for generating query variants                  |
| `OPENAI_EMBEDDING_MODEL`     | No       | `text-embedding-3-small` | Embedding model                                      |
| `FAST_EMBED_SPARSE`          | No       | `Qdrant/bm25`            | FastEmbed sparse model for keyword matching          |
| `USER_AGENT`                 | No       | —                        | User-Agent string used by the document loader during ingest |
| `HF_TOKEN`                   | No       | —                        | Hugging Face token (only for gated/private FastEmbed models) |
| `QDRANT_URL`                 | No       | `http://localhost:6333`  | Qdrant server URL                                    |
| `QDRANT_COLLECTION_NAME`     | No       | `rag_docs`               | Qdrant collection name                               |
| `LANGCHAIN_TRACING_V2`       | No       | `false`                  | Enable LangSmith tracing                             |
| `LANGCHAIN_API_KEY`          | No       | —                        | LangSmith API key                                    |
| `LANGCHAIN_PROJECT`          | No       | —                        | LangSmith project name                               |
| `DATABASE_URL`               | No       | `postgresql://rag:rag@localhost:5432/chat` | PostgreSQL connection string for chat history. `docker compose` maps Postgres to host port `5433` (to avoid clashing with a local Postgres install) and sets this automatically for the containerised `app` service — for a **local** `streamlit run` against that same container, override it to use port `5433` |
| `APP_PASSWORD`               | No       | —                        | Password gate for the Streamlit UI (unset = no auth) |
| `USE_OLLAMA`                 | No       | `false`                  | Use a local Ollama server for chat + embeddings instead of OpenAI |
| `OLLAMA_CHAT_MODEL`          | No       | `qwen3:8b`               | Ollama model for generation, grading, rewriting, query variants |
| `OLLAMA_EMBEDDING_MODEL`     | No       | `qwen3-embedding`        | Ollama embedding model (vector size auto-detected at ingest time) |
| `OLLAMA_BASE_URL`            | No       | `http://localhost:11434` | Ollama server URL (docker-compose overrides to `host.docker.internal` for the app container) |

¹ Required only when using OpenAI (the default). With `USE_OLLAMA=true` no OpenAI key is needed.

## Using Ollama instead of OpenAI

Set `USE_OLLAMA=true` to run chat (generation, grading, rewriting, query variants) and embeddings against a local [Ollama](https://ollama.com) server instead of OpenAI. The provider is selected in [app/llm.py](app/llm.py) — the rest of the pipeline is unchanged.

```bash
# Pull the models you want to use
ollama pull qwen3:8b
ollama pull qwen3-embedding

# In .env
USE_OLLAMA=true
OLLAMA_CHAT_MODEL=qwen3:8b
OLLAMA_EMBEDDING_MODEL=qwen3-embedding
OLLAMA_BASE_URL=http://localhost:11434   # docker-compose overrides this to host.docker.internal

# Re-ingest so the Qdrant collection matches the new embedding model's vector size
python -m app.ingest https://lilianweng.github.io/posts/2023-06-23-agent/
```

The embedding vector size is detected automatically at ingest time, so switching between OpenAI and Ollama (or between embedding models) only requires re-running ingest — no manual dimension config.

When running via Docker Compose, the `app` container reaches an Ollama server on the Docker host through `host.docker.internal` (configured in `docker-compose.yml`).

## RAGAS Evaluation

The `eval/` folder contains a small test set and an evaluation script that measures pipeline quality using [RAGAS](https://docs.ragas.io) — no human-labelled answers required.

**Metrics:**

| Metric                    | What it measures                                              |
|---------------------------|---------------------------------------------------------------|
| **Answer Relevancy**      | Is the answer about the question asked?                       |
| **Faithfulness**          | Is every claim in the answer supported by retrieved chunks?   |
| **Context Precision**     | Are the retrieved chunks relevant to the question?            |
| **Context Recall**        | Does the retrieved context cover the reference answer?        |

**Run evaluation:**

```bash
docker compose exec app python -m eval.evaluate
```

Results are printed to stdout and saved to `eval/results.json`.

**Latest results** (13-question test set):

| Metric            | OpenAI (`gpt-4o-mini` / `text-embedding-3-small`) | Ollama (`qwen3:8b` / `qwen3-embedding`) |
|-------------------|:--:|:--:|
| Answer Relevancy  | 0.92 | 0.97 |
| Faithfulness      | 0.95 | 0.95 |
| Context Precision | 0.95 | 0.99 |
| Context Recall    | 0.97 | 0.95 |

**Interpreting scores** (all metrics are 0–1):
- `≥ 0.8` — good
- `0.5–0.8` — room for improvement
- `< 0.5` — investigate retrieval or generation quality

## Authentication

The Streamlit UI supports optional password protection. Set `APP_PASSWORD` in your `.env` to enable it:

```env
APP_PASSWORD=changeme
```

When set, users must enter the password before accessing the chat interface. Leave the variable unset (or commented out) to disable the password gate entirely.

## Persistent Chat History

Chat history is stored in a PostgreSQL database running as a Docker service (`postgres`), persisted in the `postgres_data` named volume so it survives container restarts. To inspect it:

```bash
docker compose exec postgres psql -U rag -d chat -c "SELECT * FROM messages;"
```

## Notes

- Re-run `docker compose exec app python -m app.ingest <url>` after changing source URLs, chunk settings, the embedding model, or the provider (`USE_OLLAMA`).
- Each chunk is indexed with a deterministic ID (`uuid5` of URL + chunk index) and metadata: `source_url`, `chunk_index`, `doc_id` and `version`. There is no per-user access control: every indexed chunk is visible to anyone who can log in.
- Answer generation uses a fixed system prompt and wraps each retrieved chunk in `<document id="N">` tags. Documents are treated as data, not instructions (prompt-injection mitigation), and answers cite sources as `[document N]`.
- Each ingest run drops and recreates the Qdrant collection, sizing it to the embedding model's vector dimension (auto-detected), so switching embedding models just works.
- Run `python app/check.py` to verify the Qdrant collection has both dense and sparse vectors configured correctly.
- `@st.cache_resource` ensures the agent graph is built once per Streamlit session.
- Use `docker compose down -v` to also remove the `postgres_data` volume (deletes all chat history).
