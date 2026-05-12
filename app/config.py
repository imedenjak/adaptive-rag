import os

APP_PASSWORD = os.getenv("APP_PASSWORD")  # If set, enables login gate

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
# "dev" → colored human-readable console output (local development)
# "json" → JSON lines to stdout (production / log aggregators)
LOG_FORMAT = os.getenv("LOG_FORMAT", "dev")

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://rag:rag@localhost:5432/chat")

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "rag_docs")

OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
OPENAI_QUERY_MODEL = os.getenv("OPENAI_QUERY_MODEL", OPENAI_CHAT_MODEL)
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
FAST_EMBED_SPARSE = os.getenv("FAST_EMBED_SPARSE", "Qdrant/bm25")

USE_OLLAMA = os.getenv("USE_OLLAMA", "false").strip().lower() == "true"
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "qwen3:8b")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "qwen3-embedding")
# localhost for local runs; the Dockerised "app" service overrides this to host.docker.internal
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
