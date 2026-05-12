"""Provider-agnostic factories for chat and embedding models.

Returns Ollama-backed models when USE_OLLAMA is set, otherwise OpenAI.
Provider SDKs are imported lazily so the unused one never needs to be installed.
"""

import structlog

from .config import (
    OLLAMA_BASE_URL,
    OLLAMA_CHAT_MODEL,
    OLLAMA_EMBEDDING_MODEL,
    OPENAI_CHAT_MODEL,
    OPENAI_EMBEDDING_MODEL,
    USE_OLLAMA,
)

logger = structlog.get_logger(__name__)


def make_chat_llm(openai_model: str | None = None, temperature: float = 0):
    """Chat model. `openai_model` overrides the OpenAI model only;
    Ollama always uses OLLAMA_CHAT_MODEL."""
    if USE_OLLAMA:
        from langchain_ollama import ChatOllama

        logger.info("llm.chat", provider="ollama", model=OLLAMA_CHAT_MODEL)
        return ChatOllama(
            model=OLLAMA_CHAT_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=temperature,
        )

    from langchain_openai import ChatOpenAI

    model = openai_model or OPENAI_CHAT_MODEL
    logger.info("llm.chat", provider="openai", model=model)
    return ChatOpenAI(model=model, temperature=temperature)


def make_embeddings():
    """Embedding model — Ollama if USE_OLLAMA else OpenAI."""
    if USE_OLLAMA:
        from langchain_ollama import OllamaEmbeddings

        logger.info("llm.embeddings", provider="ollama", model=OLLAMA_EMBEDDING_MODEL)
        return OllamaEmbeddings(model=OLLAMA_EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)

    from langchain_openai import OpenAIEmbeddings

    logger.info("llm.embeddings", provider="openai", model=OPENAI_EMBEDDING_MODEL)
    return OpenAIEmbeddings(model=OPENAI_EMBEDDING_MODEL)
