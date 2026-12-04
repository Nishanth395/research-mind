# ResearchMind

ResearchMind is a local PDF question-answering app. Upload a PDF, ask a question about it, and open the cited source passage to verify the answer.

## What it does

- Indexes PDFs and lets users switch between previously indexed documents.
- Combines vector search with keyword matching for document-specific queries.
- Generates answers locally with Ollama and shows citations with PDF page numbers.

## Run locally on Windows

Prerequisites: Python and Docker Desktop.

From the repository root:

```powershell
docker compose up -d qdrant
docker run -d --name researchmind-ollama -p 127.0.0.1:11434:11434 -v researchmind_ollama:/root/.ollama ollama/ollama
docker exec researchmind-ollama ollama pull qwen2.5:1.5b
```

If the Ollama container already exists, use `docker start researchmind-ollama` in place of `docker run`.

Start the FastAPI backend:

```powershell
cd backend
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt fastembed
.\venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

Open [ResearchMind Reader](http://127.0.0.1:8000/reader). Upload a PDF with selectable text, click **Index PDF**, and ask a question. Click a citation to open its supporting passage. The first indexing request may take longer while the embedding model downloads.

## Retrieval benchmark

On one test PDF with four answerable questions, one-passage vector search retrieved an expected page for **1 of 4** questions. Three-passage hybrid search did so for **4 of 4**. Median answer times were **1.98 s** and **4.93 s**, respectively.

These are retrieval results from a small local benchmark. Generated answers and citations still need to be checked against the source.

## Stack

FastAPI, PyMuPDF, FastEmbed, Qdrant, Ollama, and vanilla HTML, CSS, and JavaScript.
