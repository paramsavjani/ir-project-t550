import json
import numpy as np
from common import RESULTS, evaluate, fuse_convex, load_beir, save_json

TARGETS = ["scifact", "nfcorpus", "scidocs"]
ALPHAS = [round(a, 2) for a in np.arange(0.0, 1.001, 0.05)]
DTAG = "bge"

sources = {}
for ds in ["scifact", "nfcorpus"]:
    a = json.load(open(RESULTS / f"{ds}_adaptive.json"))
    sources[f"{ds} ({a['tune_split']})"] = a["results"][DTAG]["static_alpha"]
sources["naive 0.5"] = 0.5

rows = {}
for tgt in TARGETS:
    _, _, qrels = load_beir(tgt)
    bm25 = json.load(open(RESULTS / f"{tgt}_bm25_run.json"))
    dense = json.load(open(RESULTS / f"{tgt}_dense_{DTAG}_run.json"))
    runs = {a: fuse_convex(bm25, dense, a) for a in ALPHAS}
    full = {a: evaluate(qrels, r) for a, r in runs.items()}
    on_test = {a: m["NDCG@10"] for a, m in full.items()}
    best_a = max(on_test, key=on_test.get)
    row = {"bm25_only": on_test[1.0], "dense_only": on_test[0.0],
           "best_alpha_on_test": best_a, "best_ndcg_on_test": on_test[best_a],
           "transfer": {}}
    for name, a in sources.items():
        row["transfer"][name] = {"alpha": a, "ndcg10": on_test[a],
                                 "metrics": full[a],
                                 "loss_vs_best": on_test[best_a] - on_test[a]}
    default_run = RESULTS / f"{tgt}_static_bge_run.json"
    if not (RESULTS / f"{tgt}_adaptive.json").exists():
        src_name = next(k for k in sources if k.startswith("scifact"))
        a = sources[src_name]
        save_json(runs[a], default_run)
        row["zero_shot"] = {"alpha_from": src_name, "alpha": a, "metrics": full[a]}
        print(f"    -> saved zero-shot hybrid run for {tgt} using alpha={a} from {src_name}")
    rows[tgt] = row
    print(f"[{tgt}] BM25 {on_test[1.0]:.4f} | dense {on_test[0.0]:.4f} | "
          f"best-on-test a={best_a} {on_test[best_a]:.4f}")
    for name, v in row["transfer"].items():
        print(f"    alpha from {name:20s} = {v['alpha']:<5} -> {v['ndcg10']:.4f} "
              f"(gives up {v['loss_vs_best']:.4f})")
save_json({"dense_model": DTAG, "sources": sources, "targets": rows},
          RESULTS / "transfer.json")
