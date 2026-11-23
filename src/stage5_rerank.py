import sys, json, time
from sentence_transformers import CrossEncoder
from common import load_beir, evaluate, save_json, doc_text, RESULTS

CE = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOPK = 20


def rerank(model, corpus, queries, run):
    out = {}
    for qid, docs in run.items():
        cands = [d for d, _ in sorted(docs.items(), key=lambda x: -x[1])[:TOPK]]
        if not cands:
            out[qid] = {}
            continue
        scores = model.predict([(queries[qid], doc_text(corpus[d])) for d in cands],
                               batch_size=64, show_progress_bar=False)
        reranked = {d: float(s) for d, s in zip(cands, scores)}
        floor = min(reranked.values()) - 1.0
        for i, (d, _) in enumerate(sorted(docs.items(), key=lambda x: -x[1])[TOPK:]):
            reranked[d] = floor - i * 1e-3
        out[qid] = reranked
    return out


model = CrossEncoder(CE, max_length=256)
for ds in sys.argv[1:] or ["scifact", "nfcorpus"]:
    corpus, queries, qrels = load_beir(ds)
    out = {"dataset": ds, "cross_encoder": CE, "topk": TOPK, "results": {}}
    for first in ["bm25", "static_bge"]:
        run = json.load(open(RESULTS / f"{ds}_{first}_run.json"))
        t = time.time()
        rr = rerank(model, corpus, queries, run)
        m = evaluate(qrels, rr)
        print(f"[{ds}] {first:11s} + CE rerank@{TOPK}: NDCG@10={m['NDCG@10']:.4f} MAP={m['MAP@100']:.4f} "
              f"R@100={m['Recall@100']:.4f}  {time.time()-t:.0f}s")
        out["results"][first] = m
        save_json(rr, RESULTS / f"{ds}_rerank_{first}_run.json")
    save_json(out, RESULTS / f"{ds}_rerank.json")
