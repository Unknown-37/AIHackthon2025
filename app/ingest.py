import argparse, os, re, pickle
from typing import List, Dict, Any
from pypdf import PdfReader
from docx import Document
from markdown_it import MarkdownIt
from bs4 import BeautifulSoup
from tqdm import tqdm
import hashlib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import faiss

INDEX_META = 'meta.pkl'
INDEX_FAISS = 'faiss.index'
INDEX_TOK = 'tok.pkl'

def _extract_pdf(path: str):
    r = PdfReader(path)
    out = []
    for i, page in enumerate(r.pages):
        text = page.extract_text() or ''
        out.append({'doc_id': os.path.basename(path), 'page': i+1, 'text': text})
    return out

def _extract_docx(path: str):
    d = Document(path)
    text = '\n'.join([p.text for p in d.paragraphs])
    chunks = [text[i:i+1200] for i in range(0, len(text), 1200)]
    return [{'doc_id': os.path.basename(path), 'page': i+1, 'text': t} for i, t in enumerate(chunks)]

def _extract_md(path: str):
    md = MarkdownIt()
    html = md.render(open(path, 'r', encoding='utf-8').read())
    soup = BeautifulSoup(html, 'html.parser')
    text = soup.get_text('\n')
    chunks = [text[i:i+1200] for i in range(0, len(text), 1200)]
    return [{'doc_id': os.path.basename(path), 'page': i+1, 'text': t} for i, t in enumerate(chunks)]

def _extract_txt(path: str):
    text = open(path, 'r', encoding='utf-8').read()
    chunks = [text[i:i+1200] for i in range(0, len(text), 1200)]
    return [{'doc_id': os.path.basename(path), 'page': i+1, 'text': t} for i, t in enumerate(chunks)]

def load_corpus(input_dir: str):
    rows = []
    for root, _, files in os.walk(input_dir):
        for f in files:
            path = os.path.join(root, f)
            if f.lower().endswith('.pdf'):
                rows += _extract_pdf(path)
            elif f.lower().endswith('.docx'):
                rows += _extract_docx(path)
            elif f.lower().endswith('.md'):
                rows += _extract_md(path)
            elif f.lower().endswith(('.txt','.text','.log')):
                rows += _extract_txt(path)
    for r in rows:
        m = re.search(r'v(\d+(?:\.\d+)*)', r['doc_id'], re.I)
        r['version'] = m.group(1) if m else None
        r['id'] = f"{r['doc_id']}#p{r['page']}"
    return rows

def build_index(rows, index_dir: str):
    os.makedirs(index_dir, exist_ok=True)
    texts = [r['text'] for r in rows]
    vectorizer = TfidfVectorizer(stop_words='english')
    X = vectorizer.fit_transform(texts).astype('float32')
    dim = X.shape[1]
    index = faiss.IndexFlatIP(dim)
    import faiss
    faiss.normalize_L2(X)
    index.add(X.toarray())
    faiss.write_index(index, os.path.join(index_dir, INDEX_FAISS))
    with open(os.path.join(index_dir, INDEX_META), 'wb') as f:
        import pickle
        pickle.dump({'rows': rows}, f)
    with open(os.path.join(index_dir, INDEX_TOK), 'wb') as f:
        import pickle
        pickle.dump({'vocab': vectorizer.vocabulary_, 'idf': vectorizer.idf_, 'stop': vectorizer.get_stop_words()}, f)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--index', required=True)
    args = ap.parse_args()
    rows = load_corpus(args.input)
    if not rows:
        print('No documents found to ingest.')
        return
    build_index(rows, args.index)
    print(f'Ingested {len(rows)} chunks into {args.index}')

if __name__ == '__main__':
    main()
