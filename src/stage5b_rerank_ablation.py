import json
import time

import numpy as np
from sentence_transformers import CrossEncoder
from transformers import AutoTokenizer

from common import RESULTS, doc_text, evaluate, load_beir, save_json

CE = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DS = "scifact"
SETTINGS = [(20, 256), (20, 512), (50, 512)]


def rerank(model, corpus, queries, run, topk):
    out = {}
    for qid, docs in run.items():
        ranked = sorted(docs.items(), key=lambda x: -x[1])
        cands = [d for d, _ in ranked[:topk]]
        if not cands:
            out[qid] = {}
            continue
        scores = model.predict([(queries[qid], doc_text(corpus[d])) for d in cands],
                               batch_size=64, show_progress_bar=False)
        rr = {d: float(s) for d, s in zip(cands, scores)}
        floor = min(rr.values()) - 1.0
        for i, (d, _) in enumerate(ranked[topk:]):
            rr[d] = floor - i * 1e-3
        out[qid] = rr
    return out


corpus, queries, qrels = load_beir(DS)
first = json.load(open(RESULTS / f"{DS}_static_bge_run.json"))
base = evaluate(qrels, first)

tok = AutoTokenizer.from_pretrained(CE)
lens = [len(tok.encode(doc_text(corpus[d]), add_special_tokens=False))
        for d in list(corpus)[:1500]]
lens = np.array(lens)
trunc = {"sampled_docs": int(len(lens)), "median_tokens": int(np.median(lens)),
         "p90_tokens": int(np.percentile(lens, 90)),
         "share_over_256": float((lens > 256).mean()),
         "share_over_512": float((lens > 512).mean())}
print(f"[{DS}] document length: median {trunc['median_tokens']} tokens, "
      f"p90 {trunc['p90_tokens']}, {trunc['share_over_256']*100:.1f}% exceed 256, "
      f"{trunc['share_over_512']*100:.1f}% exceed 512")

out = {"dataset": DS, "cross_encoder": CE, "first_stage": "hybrid bge",
       "first_stage_metrics": base, "truncation": trunc, "settings": {}}
print(f"[{DS}] hybrid before reranking: NDCG@10={base['NDCG@10']:.4f}")

for topk, maxlen in SETTINGS:
    model = CrossEncoder(CE, max_length=maxlen)
    t0 = time.time()
    rr = rerank(model, corpus, queries, first, topk)
    m = evaluate(qrels, rr)
    out["settings"][f"top{topk}_len{maxlen}"] = {
        "topk": topk, "max_length": maxlen, "metrics": m,
        "delta_ndcg10": m["NDCG@10"] - base["NDCG@10"], "seconds": round(time.time() - t0, 1)}
    print(f"[{DS}] rerank top-{topk}, max_length {maxlen}: NDCG@10={m['NDCG@10']:.4f} "
          f"({m['NDCG@10'] - base['NDCG@10']:+.4f})  {time.time()-t0:.0f}s")
    save_json(rr, RESULTS / f"{DS}_rerank_abl_top{topk}_len{maxlen}_run.json")

save_json(out, RESULTS / f"{DS}_rerank_ablation.json")
