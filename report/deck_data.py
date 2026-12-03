import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
RES, FIG, OUT = ROOT / "results", ROOT / "figures", ROOT / "report"

AUTHORS = "Param Savjani (202303046)  |  Nidhi Dodiya (202303009)"
NICE = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "scidocs": "SciDocs",
        "bright_pony": "BRIGHT Pony",
        "bright_theoremqa_theorems": "BRIGHT TheoremQA-T",
        "bright_economics": "BRIGHT Economics",
        "bright_psychology": "BRIGHT Psychology"}
ALL_DS = ["scifact", "nfcorpus", "scidocs", "bright_pony",
          "bright_theoremqa_theorems", "bright_economics", "bright_psychology"]
BEIR = ["scifact", "nfcorpus", "scidocs"]
TUNED_IN_DOMAIN = ["scifact", "nfcorpus"]


def load(n):
    p = RES / f"{n}.json"
    return json.load(open(p)) if p.exists() else None


def show_param(v):
    s = "-" if v is None else str(v)
    return re.sub(r"np\.float64\(([^)]*)\)", r"\1", s)


FUS = {d: load(f"{d}_fusion") for d in ALL_DS}
FUS = {d: v for d, v in FUS.items() if v}
DS = list(FUS)
OOD = [d for d in DS if d not in TUNED_IN_DOMAIN]
BRIGHT_DS = [d for d in DS if d.startswith("bright_")]
MAIN = "scifact" if "scifact" in DS else DS[0]

bm = {d: load(f"{d}_bm25") for d in DS}
dn = {d: load(f"{d}_dense_bge") for d in DS}
diag = {d: load(f"{d}_diagnostics") for d in DS}
sigf = {d: load(f"{d}_fusion_significance") for d in DS}
pooled = load("bright_pooled_fusion_significance")
samp = {d: load(f"{d}_sample_efficiency") for d in DS}


def M(ds):
    return FUS[ds]["methods"]


def score(ds, m):
    return M(ds)[m]["metrics"]["NDCG@10"]


def has(ds, m):
    return m in M(ds)


def ranked(ds):
    return sorted(M(ds).items(), key=lambda kv: -kv[1]["metrics"]["NDCG@10"])


BASELINES = ("BM25 only", "Dense only")
CONTROLS = ("CC (raw, no norm)", "CombSUM (raw, no norm)")


def fusion_only(ds):
    return [(m, r) for m, r in ranked(ds) if m not in BASELINES]


def ranked_fusion(ds):
    return [(m, r) for m, r in fusion_only(ds) if m not in CONTROLS]


def spread(ds):
    v = [r["metrics"]["NDCG@10"] for _, r in fusion_only(ds)]
    return max(v) - min(v)


WORDS = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
         6: "six", 7: "seven"}


def word(n):
    return WORDS.get(n, str(n))


def family(name):
    if name in ("BM25 only", "Dense only"):
        return "baseline"
    if name.startswith("CC+RR"):
        return "score+rank"
    if name.startswith("Learned"):
        return "learned"
    if name.startswith(("CC ", "CombSUM", "CombMNZ", "CombANZ", "CombMAX",
                        "CombMIN", "CombMED")):
        return "score-based"
    return "rank-based"


def family_best(ds, f):
    v = [(m, r["metrics"]["NDCG@10"]) for m, r in M(ds).items() if family(m) == f]
    return max(v, key=lambda x: x[1]) if v else (None, float("nan"))


n_methods = len([m for m in M(MAIN) if m not in ("BM25 only", "Dense only")])
winner, winner_r = ranked_fusion(MAIN)[0]
rrf_gap = {d: score(d, "RRF (tuned k)") - score(d, "RRF (k=60)")
           for d in DS if has(d, "RRF (tuned k)")}
rrf_flip = [d for d in rrf_gap if rrf_gap[d] <= 0]
spread_main = spread(MAIN)
repro_max = max(abs(bm[d]["metrics"]["NDCG@10"] - bm[d]["paper_ndcg10"])
                for d in BEIR if d in DS and bm[d].get("paper_ndcg10"))

