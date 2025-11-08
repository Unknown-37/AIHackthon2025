# AskBit.AI — Internal Policy Copilot (MVP)

This is a **working, local-first MVP** of an internal policy copilot designed to answer employee questions using only your organization's documents.
It includes ingestion (PDF/DOCX/MD/TXT), hybrid retrieval (FAISS + BM25), grounded Q&A with page citations, a PII/PCI redaction layer, and a FastAPI backend with a Streamlit UI.

## Quickstart
```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
# (Optional) export OPENAI_API_KEY=sk-...
python -m app.ingest --input ./data --index ./indices
uvicorn app.main:app --reload --port 8000
streamlit run ui/app.py
```
