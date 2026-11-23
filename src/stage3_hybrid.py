import sys, json
import numpy as np
from common import load_beir, evaluate, save_json, fuse_convex, fuse_rrf, minmax, zscore, RESULTS

ALPHAS = [round(a, 1) for a in np.arange(0.0, 1.01, 0.1)]

for ds in sys.argv[1:] or ["scifact", "nfcorpus"]:
    _, _, qrels = load_beir(ds)
    bm25 = json.load(open(RESULTS / f"{ds}_bm25_run.json"))
    out = {"dataset": ds, "sweep": {}, "rrf": {}}
    for dtag in ["minilm", "bge"]:
        dense = json.load(open(RESULTS / f"{ds}_dense_{dtag}_run.json"))
        out["sweep"][dtag] = {}
        for norm_name, norm in [("minmax", minmax), ("zscore", zscore)]:
            row = {}
            for a in ALPHAS:
                m = evaluate(qrels, fuse_convex(bm25, dense, a, norm=norm))
                row[str(a)] = m
            out["sweep"][dtag][norm_name] = row
            best = max(row.items(), key=lambda x: x[1]["NDCG@10"])
            print(f"[{ds}] hybrid bm25+{dtag} {norm_name:6s} best alpha={best[0]} NDCG@10={best[1]['NDCG@10']:.4f} "
                  f"R@100={best[1]['Recall@100']:.4f}")
        rrf = fuse_rrf([bm25, dense])
        save_json(rrf, RESULTS / f"{ds}_rrf_{dtag}_run.json")
        m = evaluate(qrels, rrf)
        out["rrf"][dtag] = m
        print(f"[{ds}] RRF    bm25+{dtag}          NDCG@10={m['NDCG@10']:.4f} R@100={m['Recall@100']:.4f}")
    save_json(out, RESULTS / f"{ds}_hybrid.json")
