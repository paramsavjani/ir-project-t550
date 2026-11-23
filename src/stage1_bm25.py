import sys, time
from common import load_beir, bm25_search, evaluate, save_json, RESULTS

REPORTED = {"scifact": 0.665, "nfcorpus": 0.325, "scidocs": 0.158}

for ds in sys.argv[1:] or ["scifact", "nfcorpus"]:
    corpus, queries, qrels = load_beir(ds)
    t = time.time()
    run = bm25_search(corpus, queries, k=100)
    m = evaluate(qrels, run)
    ref = REPORTED.get(ds)
    print(f"[{ds}] BM25 NDCG@10={m['NDCG@10']:.4f} R@100={m['Recall@100']:.4f}"
          + (f"  (paper {ref})" if ref else "  (no published baseline)") + f"  {time.time()-t:.1f}s")
    save_json({"dataset": ds, "method": "bm25", "metrics": m, "paper_ndcg10": REPORTED.get(ds)},
              RESULTS / f"{ds}_bm25.json")
    save_json(run, RESULTS / f"{ds}_bm25_run.json")
