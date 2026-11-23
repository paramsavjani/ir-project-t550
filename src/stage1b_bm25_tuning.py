import json
import sys

import bm25s
import numpy as np
import Stemmer

from common import RESULTS, doc_text, evaluate, load_beir, save_json

K1 = [0.6, 0.9, 1.2, 1.5, 1.8]
B = [0.3, 0.4, 0.6, 0.75, 0.9]
DEFAULT = (0.9, 0.4)
TUNE_SPLIT = {"scifact": "train", "nfcorpus": "dev"}


def search(retriever, doc_ids, stemmer, queries, qids, k=100):
    qtok = bm25s.tokenize([queries[q] for q in qids], stopwords="en", stemmer=stemmer,
                          show_progress=False)
    idx, sc = retriever.retrieve(qtok, k=min(k, len(doc_ids)), show_progress=False)
    return {qid: {doc_ids[int(d)]: float(s) for d, s in zip(idx[i], sc[i]) if s > 0}
            for i, qid in enumerate(qids)}


for ds in sys.argv[1:] or ["scifact", "nfcorpus"]:
    corpus, queries_test, qrels_test = load_beir(ds)
    _, queries_tune, qrels_tune = load_beir(ds, TUNE_SPLIT[ds])

    doc_ids = list(corpus)
    stemmer = Stemmer.Stemmer("english")
    tokens = bm25s.tokenize([doc_text(corpus[d]) for d in doc_ids], stopwords="en",
                            stemmer=stemmer, show_progress=False)

    qids_tune = [q for q in queries_tune if q in qrels_tune]
    grid = {}
    for k1 in K1:
        for b in B:
            r = bm25s.BM25(k1=k1, b=b)
            r.index(tokens, show_progress=False)
            run = search(r, doc_ids, stemmer, queries_tune, qids_tune)
            grid[f"{k1}_{b}"] = evaluate(qrels_tune, run)["NDCG@10"]
    best_key = max(grid, key=grid.get)
    bk1, bb = (float(x) for x in best_key.split("_"))
    print(f"[{ds}] tuned on {TUNE_SPLIT[ds]}: best k1={bk1} b={bb} ({grid[best_key]:.4f}), "
          f"default k1={DEFAULT[0]} b={DEFAULT[1]} ({grid[f'{DEFAULT[0]}_{DEFAULT[1]}']:.4f})")

    qids_test = [q for q in queries_test if q in qrels_test]
    out = {"dataset": ds, "tune_split": TUNE_SPLIT[ds], "grid_on_tune": grid,
           "best": {"k1": bk1, "b": bb}, "default": {"k1": DEFAULT[0], "b": DEFAULT[1]}}
    for name, (k1, b) in [("tuned", (bk1, bb)), ("default", DEFAULT)]:
        r = bm25s.BM25(k1=k1, b=b)
        r.index(tokens, show_progress=False)
        run = search(r, doc_ids, stemmer, queries_test, qids_test)
        m = evaluate(qrels_test, run)
        out[f"{name}_test"] = {"k1": k1, "b": b, "metrics": m}
        if name == "tuned":
            save_json(run, RESULTS / f"{ds}_bm25tuned_run.json")
        print(f"[{ds}] TEST {name:8s} k1={k1} b={b}: NDCG@10={m['NDCG@10']:.4f}")
    out["gain_from_tuning"] = out["tuned_test"]["metrics"]["NDCG@10"] - out["default_test"]["metrics"]["NDCG@10"]
    save_json(out, RESULTS / f"{ds}_bm25_tuning.json")
