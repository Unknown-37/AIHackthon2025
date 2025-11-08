import os, pickle, numpy as np
from typing import List, Dict, Any
import faiss
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

INDEX_META = 'meta.pkl'
INDEX_FAISS = 'faiss.index'
INDEX_TOK = 'tok.pkl'

class HybridRetriever:
    def __init__(self, index_dir: str):
        self.index_dir = index_dir
        with open(os.path.join(index_dir, INDEX_META), 'rb') as f:
            meta = pickle.load(f)
        self.rows = meta['rows']
        self.index = faiss.read_index(os.path.join(index_dir, INDEX_FAISS))
        with open(os.path.join(index_dir, INDEX_TOK), 'rb') as f:
            tok = pickle.load(f)
        self.vocab = tok['vocab']; self.idf = tok['idf']; self.stop = tok['stop']
        self.corpus_tokens = [r['text'].split() for r in self.rows]
        self.bm25 = BM25Okapi(self.corpus_tokens)
        self.vectorizer = TfidfVectorizer(stop_words='english', vocabulary=self.vocab)
        self.vectorizer.idf_ = self.idf

    def search(self, query: str, top_k: int = 5):
        qv = self.vectorizer.transform([query]).astype('float32').toarray()
        faiss.normalize_L2(qv)
        sims, idxs = self.index.search(qv, top_k)
        vec_hits = [(int(i), float(s)) for i, s in zip(idxs[0], sims[0])]
        scores = self.bm25.get_scores(query.split())
        bm_idxs = np.argsort(scores)[::-1][:top_k]
        bm_hits = [(int(i), float(scores[i])) for i in bm_idxs]
        def scale(arr):
            if not arr: return arr
            import numpy as np
            vals = np.array([s for _, s in arr])
            if vals.max() == vals.min():
                return [(i, 0.0) for i, _ in arr]
            mn, mx = vals.min(), vals.max()
            return [(i, float((s-mn)/(mx-mn))) for i, s in arr]
        V = {i:s for i,s in scale(vec_hits)}
        B = {i:s for i,s in scale(bm_hits)}
        keys = set(V) | set(B)
        fused = [(k, V.get(k,0.0)+B.get(k,0.0)) for k in keys]
        fused.sort(key=lambda x: x[1], reverse=True)
        hits = []
        for k, s in fused[:top_k]:
            r = self.rows[k].copy()
            r['score'] = float(s)
            hits.append(r)
        return hits
