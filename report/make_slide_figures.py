import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "figures" / "slides"
OUT.mkdir(parents=True, exist_ok=True)

NICE = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "scidocs": "SciDocs",
        "bright_pony": "BRIGHT Pony",
        "bright_theoremqa_theorems": "BRIGHT TheoremQA-T",
        "bright_economics": "BRIGHT Economics",
        "bright_psychology": "BRIGHT Psychology"}
ORDER = ["scifact", "nfcorpus", "scidocs", "bright_pony",
         "bright_theoremqa_theorems", "bright_economics", "bright_psychology"]

NAVY, SKY, AMBER, TEAL, PLUM, GREY = \
    "#14407A", "#4C8FD1", "#D98A00", "#1B8A7A", "#8C6BB1", "#8A8A8A"
FAM = {"score-based": NAVY, "rank-based": AMBER, "score+rank": TEAL,
       "learned": PLUM, "baseline": GREY}
SERIES = [NAVY, SKY, "#7FB3E3", AMBER, "#E8B04B", TEAL, PLUM]

plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#555555", "axes.grid": True, "grid.alpha": 0.22,
    "grid.linewidth": 0.7, "figure.dpi": 200, "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

DATA = {ds: json.load(open(RES / f"{ds}_fusion.json"))
        for ds in ORDER if (RES / f"{ds}_fusion.json").exists()}
DS = list(DATA)
OOD = [d for d in DS if d not in ("scifact", "nfcorpus")]
MAIN = "scifact" if "scifact" in DS else DS[0]


def methods(ds):
    return DATA[ds]["methods"]


def nd(ds, m):
    return methods(ds)[m]["metrics"]["NDCG@10"]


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


def legend_families(ax, **kw):
    keys = ["score-based", "rank-based", "score+rank", "learned", "baseline"]
    bars = [plt.Rectangle((0, 0), 1, 1, color=FAM[k]) for k in keys]
    ax.legend(bars, keys, frameon=False, **kw)


def ranking(ds=MAIN, top=11):
    """The best few, the two deployed defaults and the floor: readable from the back row."""
    items = sorted(methods(ds).items(), key=lambda kv: -kv[1]["metrics"]["NDCG@10"])
    fus = [(k, v) for k, v in items if k not in ("BM25 only", "Dense only")]
    keep = fus[:top]
    for d in ("RRF (k=60)", "CC (minmax)"):
        if d not in [k for k, _ in keep] and d in methods(ds):
            keep.append((d, methods(ds)[d]))
    keep.sort(key=lambda kv: -kv[1]["metrics"]["NDCG@10"])
    floor = [fus[-1], (("Dense only", methods(ds)["Dense only"])),
             ("BM25 only", methods(ds)["BM25 only"])]
    floor.sort(key=lambda kv: -kv[1]["metrics"]["NDCG@10"])
    rows = list(reversed(keep + floor))

    names = [k for k, _ in rows]
    vals = [v["metrics"]["NDCG@10"] for _, v in rows]
    lo, hi = min(vals), max(vals)
    fig, ax = plt.subplots(figsize=(12.6, 6.2))
    ax.barh(range(len(names)), vals, color=[FAM[family(n)] for n in names],
            height=0.72)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlim(lo - 0.055 * (hi - lo) - 0.004, hi + 0.16 * (hi - lo))
    ax.set_xlabel("NDCG@10  (axis starts above zero, to show the spread)")
    for i, v in enumerate(vals):
        ax.text(v + 0.012 * (hi - lo), i, f"{v:.4f}", va="center", fontsize=11,
                fontweight="bold" if i == len(names) - 1 else "normal")
    ax.axhline(len(floor) - 0.5, color="#555555", lw=1.0, ls="--")
    ax.grid(axis="y", visible=False)
    legend_families(ax, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.26))
    fig.savefig(OUT / "sf_ranking.png")
    plt.close(fig)


def normalisation():
    norms = ["minmax", "zscore", "tmm", "sum", "max", "rank", "log", "sigmoid",
             "raw, no norm"]
    labels = ["min-max", "z-score", "TMM", "sum", "max", "rank", "log", "sigmoid",
              "none"]
    fig, ax = plt.subplots(figsize=(12.6, 5.2))
    w = 0.84 / len(DS)
    x = np.arange(len(norms))
    for i, ds in enumerate(DS):
        base = max(nd(ds, "BM25 only"), nd(ds, "Dense only"))
        vals = [100 * (methods(ds).get(f"CC ({n})", {})
                       .get("metrics", {}).get("NDCG@10", np.nan) - base)
                for n in norms]
        ax.bar(x + i * w - 0.42 + w / 2, vals, w, label=NICE[ds],
               color=SERIES[i % len(SERIES)])
    ax.axhline(0, color="#333333", lw=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("NDCG@10 gain over the better\nsingle retriever (points)")
    ax.legend(frameon=False, ncol=4, loc="lower left")
    fig.savefig(OUT / "sf_normalisation.png")
    plt.close(fig)


def sensitivity():
    panels = [("CC (minmax)", r"convex weight $\alpha$", False,
               "convex combination"),
              ("RRF (tuned k)", r"RRF $k$", True, "reciprocal rank fusion"),
              ("RBC (tuned phi)", r"RBC $\phi$", False, "rank-biased centroids")]
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.4))
    for ax, (m, xlab, logx, title) in zip(axes, panels):
        for i, ds in enumerate(DS):
            r = methods(ds).get(m)
            if not r or "curve_on_test" not in r:
                continue
            xs = np.array([float(k) for k in r["curve_on_test"]])
            ys = np.array(list(r["curve_on_test"].values()))
            o = np.argsort(xs)
            ax.plot(xs[o], 100 * (ys[o] - ys.max()), marker="o", ms=4, lw=1.8,
                    label=NICE[ds], color=SERIES[i % len(SERIES)])
        if logx:
            ax.set_xscale("log")
        ax.axhline(0, color="#333333", lw=1.0)
        ax.axhline(-1, color="#999999", lw=1.0, ls=":")
        ax.set_xlabel(xlab)
        ax.set_title(title)
    axes[0].set_ylabel("NDCG@10 below the best value\non that grid (points)")
    axes[1].legend(frameon=False, ncol=4, loc="lower center",
                   bbox_to_anchor=(0.5, -0.40))
    fig.savefig(OUT / "sf_sensitivity.png")
    plt.close(fig)


def transfer(keep=12):
    tun = [m for m, r in methods(DS[0]).items() if r["kind"] == "tunable"]
    tun.sort(key=lambda m: np.mean([methods(d)[m]["loss_vs_best"]
                                    for d in OOD if m in methods(d)]))
    tun = tun[:keep]
    fig, ax = plt.subplots(figsize=(12.6, 5.0))
    w = 0.84 / len(OOD)
    x = np.arange(len(tun))
    for i, ds in enumerate(OOD):
        vals = [100 * methods(ds).get(m, {}).get("loss_vs_best", np.nan) for m in tun]
        ax.bar(x + i * w - 0.42 + w / 2, vals, w, label=NICE[ds],
               color=SERIES[i % len(SERIES)])
    ax.set_xticks(x)
    ax.set_xticklabels(tun, rotation=28, ha="right")
    ax.set_ylabel("NDCG@10 given up by a parameter\nfrozen on SciFact (points)")
    ax.legend(frameon=False, ncol=5, loc="upper left")
    ax.grid(axis="x", visible=False)
    fig.savefig(OUT / "sf_transfer.png")
    plt.close(fig)


def headroom():
    rows = []
    for ds in DS:
        p = RES / f"{ds}_diagnostics.json"
        if not p.exists():
            continue
        c = json.load(open(p))["complementarity_top10"]
        tot = (c["relevant_found_by_bm25_only"] + c["relevant_found_by_dense_only"]
               + c["relevant_found_by_both"])
        rows.append((NICE[ds], 100 * c["relevant_found_by_bm25_only"] / tot,
                     100 * c["relevant_found_by_both"] / tot,
                     100 * c["relevant_found_by_dense_only"] / tot))
    if not rows:
        return
    labels = [r[0] for r in rows]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(12.6, 4.4))
    left = np.zeros(len(rows))
    for j, (name, col) in enumerate([("lexical only", NAVY), ("both", GREY),
                                     ("dense only", AMBER)]):
        vals = np.array([r[j + 1] for r in rows])
        ax.barh(y, vals, left=left, color=col, label=name, height=0.62)
        for i, v in enumerate(vals):
            if v > 6:
                ax.text(left[i] + v / 2, i, f"{v:.0f}%", ha="center", va="center",
                        color="white", fontsize=11, fontweight="bold")
        left += vals
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of the relevant documents the two retrievers surface (%)")
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.38))
    fig.savefig(OUT / "sf_headroom.png")
    plt.close(fig)


def normalisation_small():
    norms = ["minmax", "zscore", "tmm", "rank", "log", "raw, no norm"]
    labels = ["min-max", "z-score", "TMM", "rank", "log", "none"]
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    w = 0.86 / len(DS)
    x = np.arange(len(norms))
    for i, ds in enumerate(DS):
        base = max(nd(ds, "BM25 only"), nd(ds, "Dense only"))
        vals = [100 * (methods(ds).get(f"CC ({n})", {})
                       .get("metrics", {}).get("NDCG@10", np.nan) - base)
                for n in norms]
        ax.bar(x + i * w - 0.43 + w / 2, vals, w, color=SERIES[i % len(SERIES)],
               label=NICE[ds])
    ax.axhline(0, color="#333333", lw=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("gain over the better single\nretriever (NDCG@10 points)")
    ax.legend(frameon=False, ncol=2, fontsize=9, loc="lower left")
    fig.savefig(OUT / "sf_norm_small.png")
    plt.close(fig)


def rrf_k_small():
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    for i, ds in enumerate(DS):
        r = methods(ds).get("RRF (tuned k)")
        if not r or "curve_on_test" not in r:
            continue
        xs = np.array([float(k) for k in r["curve_on_test"]])
        ys = np.array(list(r["curve_on_test"].values()))
        o = np.argsort(xs)
        ax.plot(xs[o], 100 * (ys[o] - ys.max()), marker="o", ms=4, lw=1.8,
                color=SERIES[i % len(SERIES)], label=NICE[ds])
    ax.set_xscale("log")
    ax.axvline(60, color="#333333", lw=1.2, ls="--")
    ax.annotate("the default $k=60$", xy=(60, 0), xytext=(4, 0.35),
                textcoords="offset points", fontsize=10, color="#333333")
    ax.axhline(0, color="#333333", lw=1.0)
    ax.set_xlabel(r"RRF $k$")
    ax.set_ylabel("NDCG@10 below the best $k$\non that collection (points)")
    ax.legend(frameon=False, ncol=2, fontsize=9, loc="upper center",
              bbox_to_anchor=(0.5, -0.17))
    fig.savefig(OUT / "sf_rrfk_small.png")
    plt.close(fig)


if __name__ == "__main__":
    ranking()
    normalisation()
    sensitivity()
    transfer()
    headroom()
    normalisation_small()
    rrf_k_small()
    print("slide figures written to", OUT)
