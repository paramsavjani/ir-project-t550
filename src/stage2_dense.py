import os, sys, time, json
from common import load_beir, dense_search, evaluate, save_json, RESULTS

MODELS = {
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", ""),
    "bge":    ("BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: "),
}

WANT = [m for m in os.environ.get("MODELS", "").split(",") if m]

for ds in sys.argv[1:] or ["scifact", "nfcorpus"]:
    corpus, queries, qrels = load_beir(ds)
    for tag, (name, prefix) in MODELS.items():
        if WANT and tag not in WANT:
            continue
        t = time.time()
        run = dense_search(corpus, queries, name, ds, k=100, query_prefix=prefix)
        m = evaluate(qrels, run)
        print(f"[{ds}] dense-{tag:6s} {m}  {time.time()-t:.0f}s")
        save_json({"dataset": ds, "method": f"dense_{tag}", "model": name, "metrics": m},
                  RESULTS / f"{ds}_dense_{tag}.json")
        save_json(run, RESULTS / f"{ds}_dense_{tag}_run.json")
