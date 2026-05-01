"""ChromaDB vector store — build, persist, and query."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))


def get_embeddings() -> Embeddings:
    """Return embedding model based on EMBEDDING_BACKEND env var."""
    backend = os.getenv("EMBEDDING_BACKEND", "huggingface").lower()

    if backend == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        return GoogleGenerativeAIEmbeddings(model="models/embedding-001")

    # Default: local HuggingFace (CPU, free)
    from langchain_huggingface import HuggingFaceEmbeddings
    model_name = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def split_documents(docs: list[Document]) -> list[Document]:
    """Split docs into chunks, preserving all metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def get_or_create_store(
    collection_name: str,
    embeddings: Embeddings | None = None,
) -> Chroma:
    """Load existing ChromaDB collection or create new one."""
    if embeddings is None:
        embeddings = get_embeddings()
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )


def ingest_documents(
    docs: list[Document],
    collection_name: str,
    embeddings: Embeddings | None = None,
) -> Chroma:
    """Chunk docs, embed, and persist to ChromaDB. Returns vectorstore."""
    if embeddings is None:
        embeddings = get_embeddings()

    chunks = split_documents(docs)
    store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=CHROMA_DIR,
    )
    return store


def list_collections() -> list[str]:
    """List all collection names in the ChromaDB persist directory."""
    import chromadb
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return [col.name for col in client.list_collections()]


def delete_collection(collection_name: str) -> None:
    """Delete a collection from ChromaDB."""
    import chromadb
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    client.delete_collection(collection_name)
