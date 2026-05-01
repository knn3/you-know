"""YouTube transcript extraction with timestamp metadata."""

from __future__ import annotations

import re
from typing import Optional
from urllib.parse import parse_qs, urlparse

from langchain_core.documents import Document
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound


def extract_video_id(url: str) -> str:
    """Extract YouTube video ID from various URL formats."""
    patterns = [
        r"(?:v=|youtu\.be/|embed/|shorts/)([a-zA-Z0-9_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    # Assume raw video ID was passed
    if re.match(r"^[a-zA-Z0-9_-]{11}$", url):
        return url
    raise ValueError(f"Cannot extract video ID from: {url}")


def format_timestamp(seconds: float) -> str:
    """Convert seconds to HH:MM:SS or MM:SS string."""
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def load_youtube_transcript(
    url: str,
    languages: list[str] | None = None,
    chunk_duration_seconds: int = 120,
) -> list[Document]:
    """
    Fetch transcript and return LangChain Documents.

    Each Document covers ~chunk_duration_seconds of audio.
    Metadata includes start_seconds and timestamp string for citation.
    """
    video_id = extract_video_id(url)
    langs = languages or ["en", "en-US", "en-GB"]

    try:
        transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
        try:
            transcript = transcript_list.find_manually_created_transcript(langs)
        except Exception:
            transcript = transcript_list.find_generated_transcript(langs)
        entries = transcript.fetch()
    except TranscriptsDisabled:
        raise RuntimeError(f"Transcripts disabled for video {video_id}")
    except NoTranscriptFound:
        raise RuntimeError(f"No transcript in {langs} for video {video_id}")

    # Group entries into time-based chunks
    documents: list[Document] = []
    chunk_texts: list[str] = []
    chunk_start: float = entries[0]["start"] if entries else 0.0
    current_window_end = chunk_start + chunk_duration_seconds

    for entry in entries:
        if entry["start"] >= current_window_end and chunk_texts:
            text = " ".join(chunk_texts).strip()
            if text:
                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": f"https://youtu.be/{video_id}",
                            "video_id": video_id,
                            "start_seconds": chunk_start,
                            "timestamp": format_timestamp(chunk_start),
                            "source_type": "youtube",
                        },
                    )
                )
            chunk_texts = []
            chunk_start = entry["start"]
            current_window_end = chunk_start + chunk_duration_seconds

        chunk_texts.append(entry["text"])

    # Flush last chunk
    if chunk_texts:
        text = " ".join(chunk_texts).strip()
        if text:
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": f"https://youtu.be/{video_id}",
                        "video_id": video_id,
                        "start_seconds": chunk_start,
                        "timestamp": format_timestamp(chunk_start),
                        "source_type": "youtube",
                    },
                )
            )

    return documents
