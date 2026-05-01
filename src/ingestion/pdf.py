"""PDF ingestion — load one file or a directory of PDFs."""

from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_core.documents import Document


def load_pdf(path: str | Path) -> list[Document]:
    """Load single PDF. Each page becomes a Document with page metadata."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    loader = PyPDFLoader(str(path))
    docs = loader.load()

    for doc in docs:
        doc.metadata["source_type"] = "pdf"
        doc.metadata["filename"] = path.name

    return docs


def load_pdf_directory(directory: str | Path) -> list[Document]:
    """Load all PDFs in a directory recursively."""
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    pdf_files = list(directory.rglob("*.pdf"))
    if not pdf_files:
        raise ValueError(f"No PDFs found in {directory}")

    docs: list[Document] = []
    for pdf_path in pdf_files:
        docs.extend(load_pdf(pdf_path))

    return docs
