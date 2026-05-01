# Second Brain — Chat with YouTube & PDFs

RAG-powered CLI to query YouTube transcripts and PDF collections.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env — add your GOOGLE_API_KEY (free at aistudio.google.com)
```

## Usage

### Ingest a YouTube video
```bash
python main.py ingest-youtube "https://youtu.be/VIDEO_ID"
# Custom collection name:
python main.py ingest-youtube "https://youtu.be/VIDEO_ID" --collection my-video
```

### Ingest PDFs
```bash
# Single file:
python main.py ingest-pdf ./data/paper.pdf --collection my-papers
# Whole directory:
python main.py ingest-pdf ./data/ --collection my-papers
```

### Chat
```bash
python main.py chat yt_VIDEO_ID
python main.py chat my-papers
```

Chat commands:
- `/sources` — toggle source citations on/off
- `/quit` — exit

### List / delete collections
```bash
python main.py collections
python main.py delete my-video
```

## Architecture

```
YouTube URL ──► transcript chunks ──┐
                                    ├──► ChromaDB (local) ──► RAG chain ──► Answer + timestamps
PDF files   ──► page chunks ────────┘         ▲
                                    HuggingFace embeddings (CPU, free)
```

- **Embeddings**: `all-MiniLM-L6-v2` via `sentence-transformers` (local CPU, no cost)  
  or Gemini `embedding-001` (free tier, set `EMBEDDING_BACKEND=gemini`)
- **LLM**: Gemini 1.5 Flash (free tier)
- **Vector store**: ChromaDB (local disk)
