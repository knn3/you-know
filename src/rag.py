"""RAG chain — question answering with source citations and timestamps."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

LLM_MODEL = os.getenv("LLM_MODEL", "gemini-1.5-flash")

SYSTEM_PROMPT = """You are a helpful research assistant. Answer the user's question \
using ONLY the provided context. If the context does not contain enough information, \
say so clearly — do not hallucinate.

When citing a YouTube source, always include the timestamp in [MM:SS] format. \
When citing a PDF, include the filename and page number.

Context:
{context}"""


@dataclass
class Answer:
    text: str
    sources: list[Document] = field(default_factory=list)

    def format_sources(self) -> str:
        seen: set[str] = set()
        lines: list[str] = []
        for doc in self.sources:
            m = doc.metadata
            src_type = m.get("source_type", "unknown")
            if src_type == "youtube":
                key = f"{m.get('video_id')}@{m.get('timestamp')}"
                if key not in seen:
                    seen.add(key)
                    ts = m.get("timestamp", "?")
                    url = m.get("source", "")
                    lines.append(f"  [YouTube] {url} @ {ts}")
            else:
                key = f"{m.get('filename')}:p{m.get('page', '?')}"
                if key not in seen:
                    seen.add(key)
                    lines.append(f"  [PDF] {m.get('filename', 'unknown')} — page {m.get('page', '?')}")
        return "\n".join(lines) if lines else "  (no sources)"


def _get_llm():
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        temperature=0.2,
    )


def _format_docs(docs: list[Document]) -> str:
    parts: list[str] = []
    for doc in docs:
        m = doc.metadata
        if m.get("source_type") == "youtube":
            header = f"[YouTube @ {m.get('timestamp', '?')}]"
        else:
            header = f"[PDF: {m.get('filename', '?')}, page {m.get('page', '?')}]"
        parts.append(f"{header}\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


def build_rag_chain(vectorstore: Chroma, k: int = 5):
    """Build retrieval + generation chain. Returns (chain, retriever)."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    llm = _get_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])

    chain = (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain, retriever


def ask(question: str, vectorstore: Chroma, k: int = 5) -> Answer:
    """Run RAG query, return Answer with text and source Documents."""
    chain, retriever = build_rag_chain(vectorstore, k=k)
    sources = retriever.invoke(question)
    text = chain.invoke(question)
    return Answer(text=text, sources=sources)
