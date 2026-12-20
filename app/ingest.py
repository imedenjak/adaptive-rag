"""
Document ingestion pipeline.

Drops and recreates the collection on every run.

Usage:
    python -m app.ingest https://example.com/page1 https://example.com/page2 https://lilianweng.github.io/posts/2023-06-23-agent/
"""

# load_dotenv() must run before importing langchain_community (it reads USER_AGENT at
# import time), so the imports below intentionally follow it — silence E402 file-wide.
# ruff: noqa: E402

import argparse
import uuid

from dotenv import load_dotenv

load_dotenv()

import bs4
import structlog
from langchain_community.document_loaders import WebBaseLoader
from langchain_qdrant import (
    FastEmbedSparse,
    QdrantVectorStore,
    RetrievalMode,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    SparseIndexParams,
    SparseVectorParams,
    VectorParams,
)

try:
    from .config import (
        COLLECTION_NAME,
        FAST_EMBED_SPARSE,
        QDRANT_URL,
    )
    from .llm import make_embeddings
    from .logging_config import configure_logging
except ImportError:
    from config import (
        COLLECTION_NAME,
        FAST_EMBED_SPARSE,
        QDRANT_URL,
    )
    from llm import make_embeddings
    from logging_config import configure_logging

logger = structlog.get_logger(__name__)

# BeautifulSoup strainer used only for known blog-style pages.
# None means load all visible text (safe default for arbitrary URLs).
_BLOG_STRAINER = bs4.SoupStrainer(class_=("post-content", "post-title", "post-header"))


def _load_url(url: str) -> list:
    """Load a single URL. Uses a blog-specific strainer for known domains, plain text otherwise."""
    is_blog = "lilianweng.github.io" in url
    loader = WebBaseLoader(
        web_paths=(url,),
        bs_kwargs=dict(parse_only=_BLOG_STRAINER) if is_blog else {},
    )
    return loader.load()


def ingest(urls: list[str]) -> None:
    client = QdrantClient(url=QDRANT_URL)

    embeddings = make_embeddings()
    sparse_embeddings = FastEmbedSparse(model_name=FAST_EMBED_SPARSE)
    dims = len(embeddings.embed_query("dimension probe"))

    if client.collection_exists(COLLECTION_NAME):
        logger.info("ingest.collection_drop", collection=COLLECTION_NAME)
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            "dense": VectorParams(size=dims, distance=Distance.COSINE),
        },
        sparse_vectors_config={
            "sparse": SparseVectorParams(index=SparseIndexParams(on_disk=False))
        },
    )
    logger.info(
        "ingest.collection_created", collection=COLLECTION_NAME, dimensions=dims
    )

    vectorstore = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
        sparse_embedding=sparse_embeddings,
        retrieval_mode=RetrievalMode.HYBRID,
        vector_name="dense",
        sparse_vector_name="sparse",
    )
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=400,  # 400 tokens, not characters
        chunk_overlap=50,
    )

    total_chunks = 0
    for url in urls:
        logger.info("ingest.start", url=url)
        docs = _load_url(url)
        logger.info("ingest.loaded", url=url, doc_count=len(docs))

        chunks = splitter.split_documents(docs)
        logger.info("ingest.split", url=url, chunk_count=len(chunks))

        for i, chunk in enumerate(chunks):
            stable_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{url}_v1_{i}"))
            chunk.metadata.update(
                {
                    "version": "v1",
                    "source_url": url,
                    "chunk_index": i,
                    "doc_id": stable_id,
                }
            )

        vectorstore.add_documents(chunks, ids=[c.metadata["doc_id"] for c in chunks])
        logger.info("ingest.indexed", url=url, chunk_count=len(chunks))
        total_chunks += len(chunks)

    logger.info("ingest.done", urls_processed=len(urls), total_chunks=total_chunks)


if __name__ == "__main__":
    configure_logging()

    parser = argparse.ArgumentParser(
        description="Ingest web pages into the RAG vector store."
    )
    parser.add_argument("urls", nargs="+", help="One or more URLs to ingest")
    args = parser.parse_args()

    ingest(urls=args.urls)
