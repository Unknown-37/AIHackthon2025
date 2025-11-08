import argparse, json
from .retriever import HybridRetriever
from .pii_redaction import redact
from . import settings

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--questions', required=True)
    ap.add_argument('--index', default=settings.INDEX_DIR)
    args = ap.parse_args()
    r = HybridRetriever(args.index)
    total=0; hits_ok=0
    with open(args.questions, 'r', encoding='utf-8') as f:
        for line in f:
            total+=1
            obj = json.loads(line)
            q = obj['question']
            exp = obj.get('expected_substring','').lower()
            rq, _ = redact(q)
            hits = r.search(rq, top_k=5)
            blob = ' '.join([h['text'] for h in hits]).lower()
            ok = (exp in blob) if exp else (len(hits)>0)
            hits_ok += 1 if ok else 0
    print(f'Recall@5 proxy: {hits_ok}/{total} = {hits_ok/total:.3f}')

if __name__ == '__main__':
    main()
