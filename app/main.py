from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import List
from .models import IngestRequest, AskRequest, AskResponse, Citation
from . import settings
from .pii_redaction import redact
from . import ingest as ingest_mod
from .retriever import HybridRetriever
import os, threading, hashlib

app = FastAPI(title='AskBit.AI — Internal Policy Copilot (MVP)')

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'], allow_credentials=True, allow_methods=['*'], allow_headers=['*'],
)

retriever = None
retriever_lock = threading.Lock()

def get_retriever():
    global retriever
    with retriever_lock:
        if retriever is None:
            if not os.path.exists(settings.INDEX_DIR):
                raise HTTPException(status_code=400, detail='Index not found. Please ingest documents first.')
            retriever = HybridRetriever(settings.INDEX_DIR)
    return retriever

def _hash_key(q: str) -> str:
    return hashlib.sha256(q.strip().lower().encode('utf-8')).hexdigest()[:32]

CACHE = {}

def _extractive_answer(question: str, hits: List[dict]) -> str:
    import re
    from rank_bm25 import BM25Okapi
    sents = []
    for h in hits:
        for s in re.split(r'(?<=[.!?])\s+', h['text']):
            if s.strip(): sents.append(s.strip())
    if not sents:
        return ''
    bm = BM25Okapi([s.split() for s in sents])
    scores = bm.get_scores(question.split())
    best_idx = int(max(range(len(scores)), key=lambda i: scores[i]))
    return sents[best_idx]

def _llm_answer(question: str, hits: List[dict]) -> str:
    if not settings.OPENAI_API_KEY:
        return ''
    from openai import OpenAI
    client = OpenAI(api_key=settings.OPENAI_API_KEY)
    context = '\n\n'.join([f"[{h['doc_id']} p{h['page']}]\n{h['text']}" for h in hits])
    prompt = (
        'You are a strict internal policy assistant. Answer ONLY from the provided context. '
        'If unsure, say you do not know and ask a clarifying question.\n\n'
        f'Question: {question}\n\nContext:\n{context}'
    )
    resp = client.chat.completions.create(
        model=settings.MODEL_NAME,
        messages=[{'role':'user','content':prompt}],
        temperature=0.0,
        max_tokens=settings.MAX_TOKENS
    )
    return resp.choices[0].message.content.strip()

@app.post('/ingest')
def ingest(req: IngestRequest):
    rows = ingest_mod.load_corpus(req.input_dir)
    if not rows:
        raise HTTPException(status_code=400, detail='No documents found to ingest.')
    ingest_mod.build_index(rows, req.index_dir)
    global retriever
    with retriever_lock:
        retriever = None
    return {'chunks_indexed': len(rows), 'index_dir': req.index_dir}

@app.post('/ask', response_model=AskResponse)
def ask(req: AskRequest):
    red_q, red_applied_in = redact(req.question)
    r = get_retriever()
    cache_key = _hash_key(red_q)
    if cache_key in CACHE:
        ans = CACHE[cache_key]
        return AskResponse(**ans)
    hits = r.search(red_q, top_k=req.top_k)
    if not hits:
        payload = AskResponse(answer='I could not find relevant content in the corpus. Could you clarify or point me to the policy area?', citations=[], clarification_needed=True)
        CACHE[cache_key] = payload.model_dump()
        return payload
    answer = _llm_answer(red_q, hits)
    used_fallback = False
    if not answer:
        used_fallback = True
        answer = _extractive_answer(red_q, hits)
    clarification = (used_fallback and len(answer.split()) < 12)
    citations = [Citation(doc_id=h['doc_id'], page=h['page'], score=h['score'], snippet=h['text'][:300]) for h in hits]
    from .pii_redaction import redact as out_redact
    red_ans, red_applied_out = out_redact(answer)
    payload = AskResponse(answer=red_ans, citations=citations, clarification_needed=clarification, redaction_applied=(red_applied_in or red_applied_out), used_fallback=used_fallback, meta={'hits': len(hits)})
    CACHE[cache_key] = payload.model_dump()
    return payload
