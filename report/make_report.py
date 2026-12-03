import json
import re
from pathlib import Path

import subprocess

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"
OUT = ROOT / "report"

AUTHORS = ["Param Savjani (202303046)", "Nidhi Dodiya (202303009)"]
COURSE = "IT550 - Information Retrieval"
REPO = "https://github.com/paramsavjani/ir-project-t550"

NICE = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "scidocs": "SciDocs",
        "bright_pony": "BRIGHT Pony",
        "bright_theoremqa_theorems": "BRIGHT TheoremQA-T",
        "bright_economics": "BRIGHT Economics",
        "bright_psychology": "BRIGHT Psychology"}
ALL_DS = ["scifact", "nfcorpus", "scidocs", "bright_pony",
          "bright_theoremqa_theorems", "bright_economics", "bright_psychology"]
BEIR = ["scifact", "nfcorpus", "scidocs"]
TUNED_IN_DOMAIN = ["scifact", "nfcorpus"]


def load(name):
    p = RES / f"{name}.json"
    return json.load(open(p)) if p.exists() else None


FUS = {d: load(f"{d}_fusion") for d in ALL_DS}
FUS = {d: v for d, v in FUS.items() if v}
DS = list(FUS)
BRIGHT_DS = [d for d in DS if d.startswith("bright_")]
OOD = [d for d in DS if d not in TUNED_IN_DOMAIN]

bm = {d: load(f"{d}_bm25") for d in DS}
dn = {d: load(f"{d}_dense_bge") for d in DS}
sigf = {d: load(f"{d}_fusion_significance") for d in DS}
samp = {d: load(f"{d}_sample_efficiency") for d in DS}
diag = {d: load(f"{d}_diagnostics") for d in DS}
ada = {d: load(f"{d}_adaptive") for d in DS}
rr = {d: load(f"{d}_rerank") for d in DS}
rrab = load("scifact_rerank_ablation")
bm25tune = {d: load(f"{d}_bm25_tuning") for d in DS}
srctune = load("fusion_tuning_source")
pooled = load("bright_pooled_fusion_significance")
binfo = json.load(open(ROOT / "datasets" / "bright_info.json")) \
    if (ROOT / "datasets" / "bright_info.json").exists() else []


def M(ds):
    return FUS[ds]["methods"]


def score(ds, m):
    return M(ds)[m]["metrics"]["NDCG@10"]


def has(ds, m):
    return m in M(ds)


def best_single(ds):
    return max(score(ds, "BM25 only"), score(ds, "Dense only"))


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


def show_param(v):
    s = "-" if v is None else str(v)
    return re.sub(r"np\.float64\(([^)]*)\)", r"\1", s)


def points(x):
    return f"{100 * x:+.2f}"


def and_list(items):
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


NORM_NICE = {"minmax": "min-max", "zscore": "z-score", "tmm": "theoretical min-max",
             "sum": "sum", "max": "max", "rank": "rank", "log": "log",
             "sigmoid": "sigmoid", "raw, no norm": "none"}


PREAMBLE = r"""\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{newtxtext,newtxmath}
\usepackage[top=2.0cm,bottom=2.0cm,left=1.9cm,right=1.9cm]{geometry}
\usepackage{booktabs}
\usepackage{makecell}
\usepackage{graphicx}
\usepackage{caption}
\usepackage{microtype}
\usepackage{xcolor}
\usepackage{titlesec}
\usepackage{enumitem}
\usepackage{fancyhdr}
\usepackage{abstract}
\usepackage[hidelinks]{hyperref}

\captionsetup[table]{font=footnotesize,labelfont=bf,labelsep=period,skip=3pt}
\captionsetup[figure]{font=footnotesize,labelfont=bf,labelsep=period,skip=4pt}

\setlength{\parindent}{1.4em}
\setlength{\parskip}{0pt}
\setlength{\tabcolsep}{5pt}
\renewcommand{\arraystretch}{1.06}

\titleformat{\section}{\normalfont\large\bfseries}{\thesection}{0.7em}{}
\titleformat{\subsection}{\normalfont\normalsize\bfseries}{\thesubsection}{0.7em}{}
\titlespacing*{\section}{0pt}{11pt plus 2pt minus 2pt}{4pt}
\titlespacing*{\subsection}{0pt}{9pt plus 2pt minus 1pt}{3pt}
\setlist[itemize]{leftmargin=1.4em,topsep=2pt,itemsep=1pt,parsep=0pt}

\renewcommand{\abstractnamefont}{\normalfont\bfseries}
\renewcommand{\abstracttextfont}{\normalfont\small}
\setlength{\absleftindent}{0.6cm}
\setlength{\absrightindent}{0.6cm}

\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\footnotesize\itshape Fusion functions for hybrid retrieval}
\fancyhead[R]{\footnotesize\thepage}
\renewcommand{\headrulewidth}{0.4pt}
\setlength{\headheight}{14pt}

\renewcommand{\topfraction}{0.92}
\renewcommand{\bottomfraction}{0.75}
\renewcommand{\textfraction}{0.08}
\renewcommand{\floatpagefraction}{0.80}

\begin{document}
"""

ESCAPES = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
           "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
           "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}

GREEK = {"alpha": r"\alpha", "beta": r"\beta", "gamma": r"\gamma", "phi": r"\phi"}


def esc(text):
    s = "".join(ESCAPES.get(ch, ch) for ch in str(text))
    for word, sym in GREEK.items():
        s = re.sub(rf"\b{word}\b", "$" + sym.replace("\\", "\\\\") + "$", s)
    s = re.sub(r"\bk = (\d+)", r"$k = \1$", s)
    s = s.replace(" - ", " -- ")
    return s


LINES = [PREAMBLE]
_counters = {"table": 0, "figure": 0}
_pending = {"table": None, "figure": None}
_state = {"abstract": False}


def emit(s=""):
    LINES.append(s)


def title_block(title, subtitle, authors, course, repo):
    emit(r"\begin{center}")
    emit(r"{\LARGE\bfseries " + esc(title) + r"}\\[7pt]")
    emit(r"{\large " + esc(subtitle) + r"}\\[11pt]")
    emit(r"{\large " + r"\quad\textbullet\quad ".join(esc(a) for a in authors)
         + r"}\\[5pt]")
    emit(r"{\normalsize " + esc(course) + r"}\\[6pt]")
    emit(r"{\small Code and data: \textbf{\url{" + repo + r"}}}")
    emit(r"\end{center}")
    emit(r"\vspace{4pt}")


def _close_abstract():
    if _state["abstract"]:
        emit(r"\end{abstract}")
        emit(r"\vspace{4pt}")
        _state["abstract"] = False


def heading(text, level=1):
    text = re.sub(r"^\d+(\.\d+)*\.?\s*", "", str(text))
    if text.strip() == "Abstract":
        emit(r"\begin{abstract}")
        _state["abstract"] = True
        return
    _close_abstract()
    if text.startswith(("Appendix", "References")):
        emit(r"\section*{" + esc(text) + "}")
        emit(r"\addcontentsline{toc}{section}{" + esc(text) + "}")
    else:
        emit("\\" + ("section" if level == 1 else "subsection")
             + "{" + esc(text) + "}")


def para(text, italic=False, **kw):
    body = esc(text)
    emit(r"\textit{" + body + "}" if italic else body)
    emit()


def bullets(items):
    emit(r"\begin{itemize}")
    for it in items:
        emit(r"\item " + esc(it))
    emit(r"\end{itemize}")
    emit()


def reference(text):
    emit(r"\par\hangindent=1.3em\hangafter=1 {\small " + esc(text) + r"}")


NUM = re.compile(r"^[-+]?[\d.,]+%?$|^-$|^$")


def _colspec(headers, rows):
    """Left-align the label column; right-align a column that is all numbers."""
    spec = ["l"]
    for i in range(1, len(headers)):
        vals = [str(r[i]).strip() for r in rows if i < len(r)]
        spec.append("r" if vals and all(NUM.match(v) for v in vals) else "c")
    return "".join(spec)


def table(headers, rows, widths=None, bold_rows=(), size=9):
    spec = _colspec(headers, rows)
    wide = len(headers) >= 7
    body = []
    if wide:
        body.append(r"\setlength{\tabcolsep}{3.5pt}")
    body.append(r"\scriptsize" if wide else r"\small")
    body.append(r"\begin{tabular}{" + spec + "}")
    body.append(r"\toprule")
    head = []
    for h in headers:
        h = str(h)
        head.append(r"\textbf{" + esc(h).replace("\n", r"\\") + "}" if "\n" not in h
                    else r"\makecell[c]{\textbf{"
                         + r"}\\\textbf{".join(esc(x) for x in h.split("\n")) + "}}")
    body.append(" & ".join(head) + r" \\")
    body.append(r"\midrule")
    for ri, row in enumerate(rows):
        cells = [esc(v).replace("\n", " ") for v in row]
        if ri in bold_rows:
            cells = [r"\textbf{" + c + "}" for c in cells]
        body.append(" & ".join(cells) + r" \\")
    body += [r"\bottomrule", r"\end{tabular}"]
    _pending["table"] = "\n".join(body)


def figure(name, width=6.2):
    if not (FIG / name).exists():
        return False
    frac = min(width / 6.4, 1.0)
    _pending["figure"] = (r"\includegraphics[width=" + f"{frac:.2f}"
                          + r"\linewidth]{" + str((FIG / name).as_posix()) + "}")
    return True


def caption(kind, text):
    _counters[kind] += 1
    content = _pending[kind]
    _pending[kind] = None
    if content is None:
        return _counters[kind]
    emit(r"\begin{" + kind + "}[!htbp]")
    emit(r"\centering")
    if kind == "table":
        emit(r"\caption{" + esc(text) + "}")
        emit(content)
    else:
        emit(content)
        emit(r"\caption{" + esc(text) + "}")
    emit(r"\end{" + kind + "}")
    emit()
    return _counters[kind]


MAIN = "scifact" if "scifact" in DS else DS[0]
top_main = ranked(MAIN)
winner, winner_r = ranked_fusion(MAIN)[0]
n_methods = len([m for m in M(MAIN) if m not in ("BM25 only", "Dense only")])

rrf_default = {d: score(d, "RRF (k=60)") for d in DS}
rrf_tuned = {d: score(d, "RRF (tuned k)") for d in DS if has(d, "RRF (tuned k)")}
rrf_gap = {d: rrf_tuned[d] - rrf_default[d] for d in rrf_tuned}

rrf_better_tuned = [d for d in rrf_tuned if rrf_gap[d] > 0]
rrf_better_default = [d for d in rrf_tuned if rrf_gap[d] <= 0]

cc_mm = {d: score(d, "CC (minmax)") for d in DS}
cc_raw = {d: score(d, "CC (raw, no norm)") for d in DS if has(d, "CC (raw, no norm)")}
cs_mm = {d: score(d, "CombSUM (minmax)") for d in DS}
cs_raw = {d: score(d, "CombSUM (raw, no norm)") for d in DS}


def family_best(ds, f):
    vals = [(m, r["metrics"]["NDCG@10"]) for m, r in M(ds).items() if family(m) == f]
    return max(vals, key=lambda x: x[1]) if vals else (None, float("nan"))


FAMS = ["score-based", "rank-based", "score+rank", "learned"]


def family_wins():
    w = {f: 0 for f in FAMS}
    for d in DS:
        best = max(FAMS, key=lambda f: family_best(d, f)[1])
        w[best] += 1
    return w


def betas_chosen():
    out = {}
    for d in DS:
        r = M(d).get("CC+RR (score-rank)")
        if r and r.get("param"):
            try:
                out[d] = float(str(r["param"]).strip("()").split(",")[1])
            except (ValueError, IndexError):
                pass
    return out


def mean_loss(ds, f):
    vals = [r["loss_vs_best"] for m, r in M(ds).items()
            if r["kind"] == "tunable" and family(m) == f]
    return sum(vals) / len(vals) if vals else float("nan")


title_block(
    "Which Fusion Function Should a Hybrid Retriever Use?",
    f"A controlled comparison of {n_methods} score, rank and learned fusion functions "
    f"on BEIR and BRIGHT",
    AUTHORS, COURSE, REPO)

heading("Abstract", 1)
para(
    f"A hybrid retriever merges a lexical and a dense ranked list, and the merging step is "
    f"usually left at a library default. We make it the object of study: {n_methods} fusion "
    f"functions across four families -- score-based, rank-based, a score-and-rank hybrid "
    f"and learned -- compared under one fixed protocol on {len(DS)} collections, three from "
    f"BEIR and {word(len(BRIGHT_DS))} from the 2024 reasoning benchmark BRIGHT, with the "
    f"same two retrievers feeding every function. Three results stand out. Normalisation is "
    f"not cosmetic: removing it costs {100 * (cs_mm[MAIN] - cs_raw[MAIN]):.1f} NDCG@10 points "
    f"and collapses the convex combination onto a single retriever. Reciprocal rank fusion\u2019s "
    f"k = 60 is not a constant: tuning it gains {100 * max(rrf_gap.values()):.1f} points on "
    f"BEIR, yet on BRIGHT every parameter tuned elsewhere transfers badly and the untuned "
    f"default is the best of all {n_methods} functions. And generalising a fusion function "
    f"does not pay: the score-and-rank family contains both standard choices as special "
    f"cases and still beats neither.", space_after=10)

heading("1. What this project does, and why", 1)
para(
    "Lexical retrieval matches words. Dense retrieval matches meaning. They fail on "
    "different queries, so running both and merging the results is now the default design "
    "for a first-stage retriever. The merge itself is the part that gets the least "
    "attention: it is a one-line formula buried in a library, and its parameters are "
    "whatever the library shipped with.")
para(
    "The course brief asks for a paper to be reproduced and then improved on. We take "
    "Bruch, Gai and Ingber's analysis of fusion functions for hybrid retrieval as the "
    "basis. That paper argues, analytically and then empirically, that the convex "
    "combination of normalised scores is preferable to reciprocal rank fusion, that "
    "reciprocal rank fusion is sensitive to its parameter, and that the convex "
    "combination's weight can be learned from very little data. It studies a handful of "
    "functions. Our extension is to widen the comparison a long way and to run it on data "
    "that did not exist when the paper was written:")
bullets([
    f"{n_methods} fusion functions instead of a handful, organised into four families, "
    f"including two-parameter families and a learned tree model that the paper does not consider.",
    f"{word(len(BRIGHT_DS))} subset{'' if len(BRIGHT_DS) == 1 else 's'} of BRIGHT (2024), a reasoning-intensive benchmark on which "
    f"both of our first-stage retrievers are weak. It is a much harder test of a fusion "
    f"rule than BEIR, because there is far less signal to merge.",
    "A per-query significance test of every function against the two functions people "
    "actually deploy, so the reader can see which parts of the ranking are real.",
    "A measurement of what each tunable function gives up when its parameter is frozen on "
    "one collection and applied to another, which is the situation in practice.",
])
para(
    "Everything is run on one CPU-only laptop. No retriever is fine-tuned; the point is to "
    "isolate the fusion step, so the inputs to it are held fixed throughout.")

heading("2. Background and the three papers this builds on", 1)
para(
    "Fusing several ranked lists is an old idea. Fox and Shaw introduced the CombSUM, "
    "CombMNZ and CombANZ family in 1994 for merging the outputs of different retrieval "
    "models over the same collection. Reciprocal rank fusion was proposed by Cormack, "
    "Clarke and Buettcher in 2009 as a rank-only rule that needs no score normalisation, "
    "which is exactly why it became the default in hybrid search libraries: scores from "
    "BM25 and from a cosine similarity are not on a common scale, and rank-only rules "
    "sidestep the problem entirely.")
para(
    "Bruch, Gai and Ingber revisit that choice. They show that a convex combination of "
    "properly normalised scores dominates reciprocal rank fusion in and out of domain, "
    "that reciprocal rank fusion is in fact sensitive to its parameter despite being "
    "advertised as parameter-free, and that the convex weight is sample efficient. They "
    "also point out that ordinary min-max normalisation discards information, because the "
    "lowest-scoring document in every list is forced to zero no matter how good it was, and "
    "propose a theoretical min-max variant that anchors the minimum at zero instead.")
para(
    "BEIR is the benchmark used for the zero-shot evaluation, and our BM25 numbers are "
    "checked against the ones published there. BRIGHT, released in 2024, is the newer "
    "benchmark: its queries need reasoning rather than keyword or paraphrase matching, and "
    "both of our retrievers score very low on it. That makes it a useful stress test, "
    "because a fusion rule that only looks good when both inputs are already strong is not "
    "much of a rule.")

heading("3. Data and the two retrievers being fused", 1)
def n_queries(ds):
    p = RES / f"{ds}_bm25_run.json"
    return len(json.load(open(p))) if p.exists() else "-"


rows = []
for d in DS:
    n_docs = diag[d]["cost"]["n_docs"] if diag.get(d) else next(
        (b["documents"] for b in binfo if b["dataset"] == d), "-")
    nq = n_queries(d)
    rows.append([NICE[d], "BEIR" if d in BEIR else "BRIGHT (2024)",
                 f"{n_docs:,}" if isinstance(n_docs, int) else n_docs,
                 f"{nq:,}" if isinstance(nq, int) else nq,
                 "train" if d == "scifact" else ("dev" if d == "nfcorpus" else "none")])
table(["Collection", "Source", "Documents", "Test queries", "Tuning split"], rows,
      widths=[1.6, 1.3, 1.1, 1.0, 1.0])
caption("table", "The collections. Where a collection has no tuning split, any parameter "
                 "used on it is the one tuned on SciFact.")

para(
    "The lexical retriever is Lucene-style BM25 with k1 = 0.9 and b = 0.4, Porter stemming "
    "and English stopword removal. The dense retriever is bge-small-en-v1.5, a 33M-parameter "
    "sentence encoder used zero-shot with exact cosine search. Both return their top 100 "
    "documents per query, and those two lists are the only input every fusion function gets.")
para(
    "Before studying fusion we checked that the lexical baseline is correct, by comparing it "
    "against the BM25 numbers published with BEIR.")
rows = []
for d in BEIR:
    if d not in DS:
        continue
    ref = bm[d].get("paper_ndcg10")
    rows.append([NICE[d], f"{ref:.3f}" if ref else "-",
                 f"{bm[d]['metrics']['NDCG@10']:.4f}",
                 f"{bm[d]['metrics']['NDCG@10'] - ref:+.4f}" if ref else "-",
                 f"{dn[d]['metrics']['NDCG@10']:.4f}"])
for d in BRIGHT_DS:
    rows.append([NICE[d], "-", f"{bm[d]['metrics']['NDCG@10']:.4f}", "-",
                 f"{dn[d]['metrics']['NDCG@10']:.4f}"])
table(["Collection", "BEIR paper BM25", "Our BM25", "Difference", "Our dense"], rows,
      widths=[1.6, 1.2, 1.0, 1.0, 1.0])
caption("table", "First-stage retrievers, NDCG@10. BRIGHT has no comparable published "
                 "BM25 number in this configuration, so no reference is given.")
worst = max((abs(bm[d]["metrics"]["NDCG@10"] - bm[d]["paper_ndcg10"]), d)
            for d in BEIR if d in DS and bm[d].get("paper_ndcg10"))
para(
    f"The largest disagreement with the published figures is "
    f"{100 * worst[0]:.1f} points, on {NICE[worst[1]]}. That is the expected size of "
    f"difference between two BM25 implementations with different tokenisers, and it is small "
    f"enough that the baseline can be trusted. On BRIGHT both retrievers are very weak, which "
    f"is the point of that benchmark.")

heading("4. The fusion functions", 1)
para(
    "Write the lexical list for a query as scores over documents, and the dense list the "
    "same way. Every function below turns those two lists into one. A detail that sounds "
    "minor and is not: each retriever returns only its top 100, so most candidate documents "
    "appear in one list and not the other, and need a stand-in value for the list that "
    "missed them. Every normalisation we use maps retrieved documents strictly above the "
    "value given to an absent document, so a document a retriever actually returned can "
    "never be outranked by one it never saw. Getting this wrong is a silent bug: it makes "
    "the convex combination fail to reproduce its own endpoints, which is how we found it.")

heading("4.1 Score-based", 2)
para(
    "Normalise both score lists onto a comparable scale, then combine them arithmetically. "
    "The convex combination takes a weighted sum, with weight alpha on the lexical list. We "
    "run it under nine normalisations: min-max, z-score, theoretical min-max, sum, max, "
    "rank, log, a logistic squashing of the z-score, and no normalisation at all. We also "
    "run a gamma-sharpened min-max, where the normalised score is raised to a power, which "
    "adds a second parameter. The Fox and Shaw family replaces the weighted sum with a "
    "different arithmetic rule on the same normalised scores: CombSUM adds them, CombMNZ "
    "multiplies the sum by how many retrievers found the document, CombANZ divides by the "
    "same count, and CombMAX, CombMIN and CombMED take the maximum, minimum and median.")

heading("4.2 Rank-based", 2)
para(
    "Throw the scores away and keep only the positions. Reciprocal rank fusion sums "
    "1/(k + rank); the inverse square rank rule sums 1/rank squared; Borda count scores a "
    "document by how many documents it beats; and the rank-biased centroid weights rank r "
    "by a geometrically decaying factor with persistence phi. For reciprocal rank fusion "
    "and the rank-biased centroid we run both the standard form and a weighted form that "
    "also lets the two lists count unequally, which turns a one-parameter method into a "
    "two-parameter one.")

heading("4.3 Score and rank together", 2)
para(
    "Neither pure family is obviously right: scores carry magnitude information that ranks "
    "discard, and ranks are robust to the score-scale problem that normalisation only "
    "partly fixes. So we add a family that uses both. Each list contributes beta times its "
    "normalised score plus one minus beta times its reciprocal rank weight, and the two "
    "contributions are then combined convexly with alpha. Setting beta to one recovers the "
    "ordinary convex combination and setting it to zero recovers weighted reciprocal rank "
    "fusion, so this family strictly contains the two standard choices, and any improvement "
    "it shows is an improvement over both.")

heading("4.4 Learned", 2)
para(
    "Rather than picking a formula, fit one. For each candidate document we build ten "
    "features from the two lists: min-max score, z-score, reciprocal rank, a found or "
    "not-found indicator and normalised rank, for the lexical and for the dense list. All "
    "ten are computed per query, so no information crosses between easy and hard queries. "
    "We fit two models on the tuning split: logistic regression, and gradient-boosted "
    "trees, which can represent interactions that no fixed formula can.")

rows = [
    ["Convex combination", "score-based", "9 normalisations x alpha", "21 per normalisation"],
    ["CC, gamma-sharpened min-max", "score-based", "alpha and gamma", "55"],
    ["CombSUM / MNZ / ANZ / MAX / MIN / MED", "score-based", "none", "-"],
    ["CombSUM under 5 normalisations", "score-based", "none", "-"],
    ["CombMNZ, weighted", "score-based", "list weight", "9"],
    ["Reciprocal rank fusion", "rank-based", "k, and k with a list weight", "11 and 63"],
    ["Rank-biased centroid", "rank-based", "phi, and phi with a list weight", "8 and 72"],
    ["Inverse square rank, Borda", "rank-based", "list weight", "9 each"],
    ["CC + reciprocal rank", "score+rank", "alpha and beta", "55"],
    ["Logistic regression, gradient-boosted trees", "learned", "fitted, 10 features", "-"],
]
table(["Function", "Family", "Parameters", "Grid points"], rows,
      widths=[2.4, 1.1, 1.6, 0.9])
caption("table", f"The {n_methods} fusion functions, grouped. Parameter grids are searched "
                 f"exhaustively on the tuning split.")

heading("5. Protocol", 1)
bullets([
    "The two first-stage runs are produced once per collection and saved. Every fusion "
    "function then reads the same two files, so no difference between functions can come "
    "from a difference in the inputs.",
    "A function with parameters searches its whole grid on a train or dev split, keeps the "
    "best setting, and is then applied once to the test split. The test split is never used "
    "to choose anything.",
    f"{and_list(NICE[d] for d in OOD)} "
    f"{'has' if len(OOD) == 1 else 'have'} no tuning split. For "
    f"{'it' if len(OOD) == 1 else 'these'}, the parameter tuned on SciFact is carried over "
    f"unchanged. This is the out-of-domain setting and it is the one that matters in "
    f"practice, because a new collection rarely comes with labels.",
    "For reference each tunable function also reports the best setting found on the target "
    "test split. That is an upper bound no deployed system could reach. It is reported only "
    "to measure what the frozen parameter gives up, and is always labelled as such.",
    "Rankings are made deterministic by sorting on score and then on document id, so tied "
    "documents cannot be ordered differently between runs. The 33 fixed-formula functions "
    "reproduce exactly on a re-run; the two learned ones move by less than 0.001 NDCG@10, "
    "because the model fit itself is not bit-reproducible across BLAS thread counts.",
    "Differences are tested with a paired bootstrap over per-query NDCG@10 with 10,000 "
    "resamples, and a Bonferroni correction for the number of functions compared.",
])

heading("6. Results", 1)

heading("6.1 Headline", 2)
para(
    "The table below is the short version of the whole study: the two single retrievers, the "
    "two fusion functions people actually deploy, and the best function we found, on every "
    "collection.")
rows = []
for d in DS:
    best_m, best_r = ranked_fusion(d)[0]
    rows.append([NICE[d], f"{score(d, 'BM25 only'):.4f}", f"{score(d, 'Dense only'):.4f}",
                 f"{score(d, 'RRF (k=60)'):.4f}", f"{score(d, 'CC (minmax)'):.4f}",
                 f"{best_m} = {score(d, best_m):.4f}",
                 points(score(d, best_m) - max(score(d, "RRF (k=60)"), score(d, "CC (minmax)")))])
table(["Collection", "BM25", "Dense", "RRF k=60", "CC min-max", "Best function here",
       "vs the better default"], rows,
      widths=[1.1, 0.7, 0.7, 0.8, 0.8, 1.6, 1.0])
caption("table", "NDCG@10. The last column is what the study buys over whichever of the "
                 "two deployed defaults is better on that collection. The best-function "
                 "column skips the two unnormalised controls, which exist to show what "
                 "normalisation buys and which degenerate into a single retriever on some "
                 "collections.")
gain_vs_default = [score(d, ranked_fusion(d)[0][0])
                   - max(score(d, "RRF (k=60)"), score(d, "CC (minmax)")) for d in DS]
para(
    f"Searching the whole space of fusion functions is worth "
    f"{100 * min(gain_vs_default):.1f} to {100 * max(gain_vs_default):.1f} points of "
    f"NDCG@10 over the better of the two defaults, for no extra retrieval cost. That is a "
    f"smaller number than the gap between the best and the worst fusion rule, which is the "
    f"honest way to put it: the upside of searching is modest, and the downside of choosing "
    f"badly is large.")
no_gain = [d for d in DS if score(d, ranked_fusion(d)[0][0]) <= best_single(d) + 1e-9]
if no_gain:
    para(
        f"One row deserves to be read carefully rather than skipped. On "
        f"{and_list(NICE[d] for d in no_gain)}, no fusion function beats the better single "
        f"retriever at all: the best of the {n_methods} only matches it. BM25 is simply too "
        f"weak there relative to the dense retriever, so there is nothing for a merge to "
        f"add, and every rule is spending part of its score budget on a list that is mostly "
        f"noise. A fusion function cannot manufacture signal that is not in its inputs, and "
        f"no amount of searching over fusion rules fixes a weak retriever.")

heading("6.2 The whole ranking", 2)
para(
    f"Table {_counters['table'] + 1} gives the top and bottom of the ranking on "
    f"{NICE[MAIN]}, where parameters are tuned in domain. The full table for every "
    f"collection is in FUSION_RESULTS.md in the repository.")
rows = []
show = top_main[:12] + [("...", None)] + top_main[-6:]
for m, r in show:
    if r is None:
        rows.append(["...", "", "", ""])
        continue
    rows.append([m, family(m), f"{r['metrics']['NDCG@10']:.4f}",
                 show_param(r.get("param"))])
table(["Fusion function", "Family", "NDCG@10", "Parameter"], rows,
      widths=[2.4, 1.1, 0.9, 1.0], bold_rows=(0,))
caption("table", f"{NICE[MAIN]}, in domain. Top twelve and bottom six of "
                 f"{n_methods} functions. BM25 alone is "
                 f"{score(MAIN, 'BM25 only'):.4f} and the dense retriever alone is "
                 f"{score(MAIN, 'Dense only'):.4f}.")
if figure(f"fig_fusion_ranking_{MAIN}.png", width=5.6):
    caption("figure", f"Every fusion function on {NICE[MAIN]}, coloured by family. The "
                      f"spread between the best and the worst fusion rule is "
                      f"{100 * spread(MAIN):.1f} "
                      f"points of NDCG@10, against {100 * (score(MAIN, 'Dense only') - score(MAIN, 'BM25 only')):.1f} "
                      f"points for adding the dense retriever to BM25 in the first place.")
para(
    f"Two things are worth saying before any detail. First, the choice of fusion rule "
    f"matters about as much as the choice of retriever: on {NICE[MAIN]} the gap between the "
    f"best and the worst fusion rule is {100 * spread(MAIN):.1f} points, while adding the "
    f"dense retriever to BM25 at all is worth "
    f"{100 * (score(MAIN, 'Dense only') - score(MAIN, 'BM25 only')):.1f}. Second, several functions are clustered within a few thousandths of each "
    f"other at the top, and Section 6.7 shows that most of those gaps are not "
    f"statistically distinguishable. The ranking is informative at the level of families "
    f"and of clearly bad choices, not at the level of fourth decimal places.")

heading("6.3 Normalisation is not a detail", 2)
rows = []
for d in DS:
    rows.append([NICE[d], f"{cs_mm[d]:.4f}", f"{cs_raw[d]:.4f}",
                 points(cs_raw[d] - cs_mm[d]),
                 f"{cc_mm[d]:.4f}", f"{cc_raw.get(d, float('nan')):.4f}",
                 show_param(M(d).get("CC (raw, no norm)", {}).get("param"))])
table(["Collection", "CombSUM min-max", "CombSUM raw", "Change", "CC min-max",
       "CC raw", "CC raw alpha"], rows, widths=[1.3, 1.0, 0.9, 0.7, 0.9, 0.8, 0.8])
caption("table", "What happens when the normalisation step is removed. The last column is "
                 "the weight the tuner chose for the unnormalised convex combination.")
degenerate = [d for d in DS
              if str(M(d).get("CC (raw, no norm)", {}).get("param")) in ("0.0", "1.0")]
para(
    f"Removing normalisation costs CombSUM "
    f"{100 * min(cs_mm[d] - cs_raw[d] for d in DS):.1f} to "
    f"{100 * max(cs_mm[d] - cs_raw[d] for d in DS):.1f} points of NDCG@10. The convex "
    f"combination fails more interestingly. Without normalisation, BM25 scores and cosine "
    f"similarities are on scales that differ by an order of magnitude, so any intermediate "
    f"weight is dominated by whichever scale is larger. The tuner notices this and escapes "
    f"by picking an extreme weight"
    + (f": on {and_list(NICE[d] for d in degenerate)} it chooses a weight that switches one "
       f"retriever off entirely, so the 'hybrid' is not a hybrid at all. " if degenerate else ". ")
    + "This is the clearest result in the project, and it explains why rank-based fusion "
      "became the default: it is not that ranks are better than scores, it is that ranks "
      "cannot be used wrongly.")
if figure("fig_fusion_normalisation.png", width=6.0):
    caption("figure", "The convex combination under nine normalisations, measured as the "
                      "gain over the better of the two single retrievers. The choice of "
                      "normalisation moves the result about as much as the choice between "
                      "the fusion rules themselves. The near-zero bars in the last group "
                      "are not missing data: without normalisation the tuner picks an "
                      "extreme weight, so the result is exactly one of the single "
                      "retrievers and the gain is zero by construction.")
norm_names = ["minmax", "zscore", "tmm", "sum", "max", "rank", "log", "sigmoid"]
norm_rank_main = sorted(((score(MAIN, f"CC ({n})"), n) for n in norm_names
                         if has(MAIN, f"CC ({n})")), reverse=True)
para(
    f"Among the normalisations that do work, the differences are small. On {NICE[MAIN]} the "
    f"best is {NORM_NICE[norm_rank_main[0][1]]} at {norm_rank_main[0][0]:.4f} and the worst "
    f"of the working set is {NORM_NICE[norm_rank_main[-1][1]]} at "
    f"{norm_rank_main[-1][0]:.4f}. Bruch et al. "
    f"argue for the theoretical min-max variant on the grounds that ordinary min-max throws "
    f"away the information in the lowest-scoring document; we reproduce the direction of "
    f"that claim but the size of it is small, "
    f"{100 * (score(MAIN, 'CC (tmm)') - score(MAIN, 'CC (minmax)')):+.2f} points on {NICE[MAIN]}.")

heading("6.4 Reciprocal rank fusion's k is not a constant", 2)
rows = []
for d in DS:
    if d not in rrf_tuned:
        continue
    r = M(d)["RRF (tuned k)"]
    rows.append([NICE[d], f"{rrf_default[d]:.4f}", show_param(r["param"]),
                 f"{rrf_tuned[d]:.4f}", points(rrf_gap[d]),
                 show_param(r["best_param_on_test"]), f"{r['best_ndcg_on_test']:.4f}"])
table(["Collection", "RRF k=60", "Tuned k", "NDCG@10", "Change",
       "Best k on test", "Its NDCG@10"], rows, widths=[1.3, 0.9, 0.7, 0.9, 0.7, 0.9, 0.9])
caption("table", "Reciprocal rank fusion at its default parameter and at a tuned one. The "
                 "last two columns are the test-set upper bound, shown for reference only.")
best_ks = [str(k) for k in sorted({int(show_param(M(d)["RRF (tuned k)"]["best_param_on_test"]))
                                   for d in rrf_tuned})]
para(
    f"Reciprocal rank fusion is usually described as parameter-free, and k = 60 is the value "
    f"in the original paper and in essentially every library. On the BEIR collections it is "
    f"not a good value: tuning k on a held-out split gains up to "
    f"{100 * max(rrf_gap.values()):.1f} points, and the best value on test there is small, "
    f"nowhere near 60. The reason is structural. k controls how fast the rank weight decays, "
    f"and with two lists of 100 documents a large k flattens the weights until the fusion is "
    f"close to a simple vote on membership. When both retrievers are reasonably good, "
    f"flattening throws away usable information.")
if rrf_better_default:
    flip = max(rrf_better_default, key=lambda d: -rrf_gap[d])
    para(
        f"On {and_list(NICE[d] for d in rrf_better_default)} the finding reverses, and this "
        f"is the most useful thing in the section. There the best k on test is "
        f"{show_param(M(flip)['RRF (tuned k)']['best_param_on_test'])}, at the far opposite end of "
        f"the grid, so the small k tuned on SciFact is badly wrong and the untuned k = 60 "
        f"beats it by {100 * -rrf_gap[flip]:.1f} points. "
        f"Flattening the weights is the right thing to do when both retrievers are weak and "
        f"their scores are close to noise: all the information that survives is whether a "
        f"document appeared in both lists at all, which is exactly what a large k measures. "
        f"The advice is therefore conditional, not universal - tune k if you can tune it on "
        f"the collection you will serve, and prefer a large k rather than a small one when "
        f"your retrievers are weak.")
else:
    para(
        f"The best value on test is small on every collection "
        f"({and_list(best_ks)}), never anywhere near 60. This confirms the sensitivity claim "
        f"in Bruch et al. and sharpens it into concrete advice: if you are using reciprocal "
        f"rank fusion with the default k, try a small k first.")
if figure("fig_fusion_sensitivity.png", width=6.3):
    caption("figure", "How much each parameter costs when set badly, measured against the "
                      "best value on that method's own grid. The dotted line is one point "
                      "of NDCG@10. The convex weight has a broad flat optimum on every "
                      "collection. The middle panel is the interesting one: on the three "
                      "BEIR collections the reciprocal rank fusion parameter prefers a "
                      "small k and decays above it, while on the BRIGHT subsets the curve runs the "
                      "other way and keeps climbing to the end of the grid.")

heading("6.5 Which family wins", 2)
fams = ["score-based", "rank-based", "score+rank", "learned"]
rows = []
for d in DS:
    row = [NICE[d]]
    for f in fams:
        m, v = family_best(d, f)
        row.append(f"{v:.4f}" if m else "-")
    row.append(f"{best_single(d):.4f}")
    rows.append(row)
table(["Collection"] + fams + ["Best single retriever"], rows,
      widths=[1.3, 1.0, 1.0, 1.0, 0.9, 1.0])
caption("table", "The best fusion function in each family, NDCG@10.")
wins = family_wins()
order = sorted(fams, key=lambda f: -wins[f])
losses = {f: sum(1 for d in DS if family_best(d, f)[1] == min(family_best(d, g)[1] for g in fams))
          for f in fams}
bet = betas_chosen()
para(
    f"{order[0].capitalize()} fusion is the best family on {wins[order[0]]} of {len(DS)} "
    f"collections, and {max(losses, key=losses.get)} fusion is the weakest on "
    f"{max(losses.values())} of {len(DS)}, which is the "
    f"opposite of the picture you would get from library defaults: the rank-only rules are "
    f"what the defaults use.")
if bet:
    endpoint = [d for d, b in bet.items() if b in (0.0, 1.0)]
    para(
        f"The score-and-rank family is the most informative entry in this table, and it is "
        f"informative by failing. It contains the convex combination (beta = 1) and weighted "
        f"reciprocal rank fusion (beta = 0) as special cases, so it cannot be worse than "
        f"either of them at its own optimum, and yet it wins on "
        f"{wins['score+rank']} of {len(DS)} collections. The reason is visible in the "
        f"parameter it selects: on "
        f"{and_list(NICE[d] for d in endpoint) if endpoint else 'most collections'} "
        f"the tuner lands on an endpoint, which means the tuning split sees no benefit in "
        f"mixing the two signals, and the extra degree of freedom only adds variance to the "
        f"selection. Generalising a fusion function is not free: a larger family has to be "
        f"searched on the same small tuning split, and the search is where the loss comes "
        f"from. That is a result about the tuning budget rather than about the formula.")
if False:
    caption("figure", "Best function per family, as a gain over the better single retriever.")
learn_cmp = [(d, family_best(d, "learned")[1] - family_best(d, "score-based")[1]) for d in DS]
para(
    f"The learned models are the most interesting negative result. With ten features and a "
    f"tree model they have every opportunity to beat a one-parameter formula, and they beat "
    f"the best score-based function on only {sum(1 for _, v in learn_cmp if v > 0)} of "
    f"{len(DS)} collections. "
    f"The tuning splits here are small - a few hundred queries - and the features are "
    f"exactly the quantities the fixed formulas already use, so there is little left for the "
    f"model to discover and plenty of room for it to overfit. A fixed formula with one "
    f"well-chosen parameter is a strong baseline precisely because it cannot overfit.")

heading("6.6 Carrying a parameter to a new collection", 2)
para(
    "This is the setting that decides what to actually deploy. A tunable function is only "
    "useful if the parameter you tuned somewhere else still works. The measurement is the "
    "gap between the frozen parameter and the best parameter on the target test set, so "
    "smaller is better and zero means the transfer was free.")
rows = []
for d in OOD:
    row = [NICE[d]]
    for f in ["score-based", "rank-based", "score+rank"]:
        v = mean_loss(d, f)
        row.append("-" if v != v else f"{100 * v:.2f}")
    rows.append(row)
if rows:
    table(["Collection", "score-based", "rank-based", "score+rank"], rows,
          widths=[1.6, 1.2, 1.2, 1.2])
    caption("table", "Mean NDCG@10 points given up by freezing the parameter on SciFact "
                     "instead of tuning on the target collection. Lower is better.")
if False:
    caption("figure", "Per-function transfer cost, on the five collections that inherit a "
                      "parameter rather than tuning their own. Functions on the left are the "
                      "ones whose parameter can safely be reused; the two-parameter rank "
                      "families on the right are the ones that cannot.")
cc_loss = [M(d)["CC (minmax)"]["loss_vs_best"] for d in OOD if has(d, "CC (minmax)")]
rrf_loss = [M(d)["RRF (tuned k)"]["loss_vs_best"] for d in OOD if has(d, "RRF (tuned k)")]
if cc_loss and rrf_loss:
    para(
        f"Averaged over the out-of-domain collections, the convex combination with min-max "
        f"normalisation gives up {100 * sum(cc_loss) / len(cc_loss):.2f} points by using a "
        f"transferred weight, and reciprocal rank fusion gives up "
        f"{100 * sum(rrf_loss) / len(rrf_loss):.2f} points by using a transferred k. "
        f"Those averages hide a split, and the split is the real result. Within BEIR, transfer "
        f"is nearly free, because the optima are broad: a transferred parameter does not have "
        f"to be right, only to land somewhere in the flat region around the optimum. On the "
        f"BRIGHT subsets it is not free at all. There the optimum sits at the opposite end of "
        f"the grid from where SciFact puts it, so a transferred parameter lands outside the "
        f"flat region entirely, and the parameter-free rules - which have nothing to transfer "
        f"and therefore nothing to get wrong - come out ahead of every tuned function. "
        f"The two-parameter families suffer most, which is the expected price of the extra "
        f"flexibility and the main argument against them.")
    para(
        "The practical reading is that a tuned fusion parameter is worth having when the new "
        "collection resembles the one it was tuned on, and is a liability when it does not. "
        "Since you cannot tell which case you are in without labels, the safe default on an "
        "unfamiliar collection is a parameter-free rule, and the right investment is a small "
        "labelled sample - the next section shows how small.")

heading("6.7 Which differences are real", 2)
para(
    f"Many of the {n_methods} functions land within a few thousandths of each other, and a "
    f"ranking of that kind invites over-reading. Every function is therefore compared against the two "
    "that people actually deploy, with a paired bootstrap over per-query NDCG@10 and a "
    "Bonferroni correction.")
rows = []
for d in DS:
    s = sigf.get(d)
    if not s:
        continue
    for ref, blk in s["references"].items():
        n_better = sum(1 for r in blk["rows"] if r["significant"] and r["mean_diff"] > 0)
        n_worse = sum(1 for r in blk["rows"] if r["significant"] and r["mean_diff"] < 0)
        rows.append([NICE[d], ref, len(blk["rows"]), n_better, n_worse,
                     f"{blk['threshold']:.5f}"])
if rows:
    table(["Collection", "Reference", "Compared", "Beat it", "Lost to it", "p threshold"],
          rows, widths=[1.3, 1.2, 0.8, 0.8, 0.8, 1.0])
    caption("table", "Significant differences against the two deployed defaults, after "
                     "Bonferroni correction.")
    def nq(ds):
        q = RES / f"{ds}_bm25_run.json"
        return len(json.load(open(q))) if q.exists() else 0

    big = max(DS, key=nq)
    blk = sigf[big]["references"].get("RRF (k=60)") if sigf.get(big) else None
    if blk:
        beat = [r for r in blk["rows"] if r["significant"] and r["mean_diff"] > 0
                and r["method"] not in BASELINES + CONTROLS]
        beat.sort(key=lambda r: -r["mean_diff"])
        para(
            f"Statistical power tracks the number of queries, and this is where having a "
            f"collection with {nq(big):,} of them pays off. On {NICE[big]}, "
            f"{len(beat)} fusion functions beat the reciprocal rank "
            f"fusion default significantly, led by {beat[0]['method']} at "
            f"{100 * beat[0]['mean_diff']:+.2f} points "
            f"(95% interval {100 * beat[0]['ci95'][0]:+.2f} to "
            f"{100 * beat[0]['ci95'][1]:+.2f}). That is the positive result the smaller "
            f"collections cannot deliver: the gap between a properly normalised score-based "
            f"fusion and the rank-only default is real, not noise, once there are enough "
            f"queries to see it.")
    para(
        "On the collections with a few hundred queries the picture is the reverse, and the "
        "table above shows it: almost nothing is significantly better than a sensible "
        "default, while the clearly bad choices - unnormalised CombSUM, CombANZ, a single "
        "retriever on its own - are significantly worse. So the top of the ranking on those "
        "collections should be read as a cluster rather than an order, and the reliable use "
        "of the significance tests there is to rule choices out rather than to crown one.")
if pooled:
    nb = {ref: sum(1 for r in blk["rows"] if r["significant"] and r["mean_diff"] > 0)
          for ref, blk in pooled["references"].items()}
    import re as _re
    m = _re.search(r"\((\d+) subsets, (\d+) queries\)", pooled["name"])
    beaten = [k for k, v in nb.items() if v > 0]
    lead = ("The BRIGHT subsets have about a hundred queries each, which is too few to "
            "separate functions on their own, so their per-query scores are pooled into a "
            + (f"single test over all {word(int(m.group(1)))} subsets and "
               f"{m.group(2)} queries." if m else
               f"single test, {pooled['name']}."))
    if not beaten:
        para(lead + " Even pooled, not one of the 35 functions beats either deployed default "
             "significantly. On reasoning-intensive data the untuned defaults are not merely "
             "adequate, they are unimprovable by any fusion rule we implemented at this "
             "sample size, which is the strongest argument in this report for leaving the "
             "fusion rule alone when you have no labels for the collection you are serving.")
    else:
        para(lead + " Pooled, "
             + and_list([f"{word(nb[k])} {'function' if nb[k] == 1 else 'functions'} beat {k}"
                         for k in nb]) + " significantly.")

if any(samp.values()):
    heading("6.8 How many labelled queries a parameter needs", 2)
    para(
        "If a parameter needs thousands of labelled queries it is not practical, whatever it "
        "scores. We subsample the tuning split at increasing sizes, pick the parameter on the "
        "subsample, freeze it and read off the test score, twenty times per size.")
    rows = []
    for d, s in samp.items():
        if not s:
            continue
        for m, r in s["methods"].items():
            full = r["full_split"]["test"]
            reach = next((c["n"] for c in r["curve"] if c["mean"] >= 0.99 * full), None)
            rows.append([NICE[d], m, f"{full:.4f}",
                         reach if reach else "> all",
                         f"{r['curve'][0]['mean']:.4f}"])
    table(["Collection", "Function", "Full split", "Queries for 99% of it",
           "With 2 queries"], rows, widths=[1.2, 1.4, 0.9, 1.2, 1.0])
    caption("table", "Sample efficiency of parameter selection.")
    if figure("fig_fusion_sample_efficiency.png", width=6.3):
        caption("figure", "Test NDCG@10 against the number of labelled queries used to pick "
                          "the parameter. Shaded band is one standard deviation over twenty "
                          "random subsamples.")
    para(
        "The curves flatten early. A few dozen labelled queries are enough to put most of "
        "these parameters within one percent of what the whole split gives, which reproduces "
        "the sample-efficiency claim in Bruch et al. and extends it to the rank-based "
        "parameters, which that paper does not test this way. The practical reading is that "
        "there is no excuse for leaving a fusion parameter at its default: labelling fifty "
        "queries is an afternoon's work.")
    para(
        "The two families get there differently, and the figure shows it more clearly than "
        "the table. The rank-based parameters start high and stay almost flat, because their "
        "grids are coarse and the choice is close to insensitive; two labelled queries "
        "already get most of what the full split gets. The convex weight starts lower and "
        "climbs, because it has a finer grid to resolve, and it ends higher. If you have "
        "almost no labels, a rank-based parameter is the safer bet; if you have fifty, the "
        "convex weight overtakes it.")

heading("7. Why fusion helps at all", 1)
if any(diag.values()):
    rows = []
    for d in DS:
        if not diag.get(d):
            continue
        c = diag[d]["complementarity_top10"]
        p = diag[d]["pool_recall_100"]
        surfaced = (c["relevant_found_by_bm25_only"] + c["relevant_found_by_dense_only"]
                    + c["relevant_found_by_both"])
        rows.append([NICE[d], f"{100 * c['mean_top10_list_overlap']:.0f}%",
                     f"{100 * c['relevant_found_by_bm25_only'] / surfaced:.0f}%",
                     f"{100 * c['relevant_found_by_dense_only'] / surfaced:.0f}%",
                     f"{100 * c['relevant_found_by_both'] / surfaced:.0f}%",
                     f"{p['bm25']:.4f}", f"{p['dense']:.4f}", f"{p['union_ceiling']:.4f}"])
    table(["Collection", "Top-10 overlap", "lexical only", "dense only", "both",
           "Recall@100 lexical", "dense", "union"], rows,
          widths=[1.0, 0.9, 0.8, 0.8, 0.6, 0.9, 0.7, 0.7])
    caption("table", "Why there is anything to fuse. The three middle columns split the "
                     "relevant documents that reach either top ten by which retriever "
                     "found them, and they sum to 100 per cent by construction.")
    ovl = [diag[d]["complementarity_top10"]["mean_top10_list_overlap"] for d in DS if diag.get(d)]
    para(
        f"The two retrievers agree on only {100 * min(ovl):.0f} to {100 * max(ovl):.0f} "
        f"percent of their top ten, and each surfaces relevant documents the other misses. "
        f"That is the headroom every fusion function is competing for, and it also bounds "
        f"what any of them can achieve: the union of the two candidate pools is the ceiling, "
        f"and no fusion rule can exceed it.")
    para(
        f"These diagnostics were run on the BEIR collections only, because they need the "
        f"baseline hybrid run from the earlier part of the pipeline. On "
        f"{and_list(NICE[d] for d in BRIGHT_DS)} both retrievers are so weak that the "
        f"interesting quantity is not how much they disagree but how little either of them "
        f"finds: Recall@100 is below a quarter for each, which is why the fusion rules there "
        f"separate so differently from the way they separate on BEIR.")

heading("8. Two things we tried that did not work", 1)
para(
    "Both are reported because a negative result that is bounded is more useful than an "
    "unreported one.")
heading("8.1 Choosing the weight per query", 2)
if any(ada.values()):
    d0 = next(d for d in ada if ada[d])
    a = ada[d0]
    para(
        "If different queries want different weights, a per-query weight should beat a "
        "single global one. We tried a confidence heuristic based on the shape of each "
        "retriever's score distribution, and separately a learned gate over sixteen query "
        "and run features. Neither beat the single tuned weight on any collection, although "
        "a per-query oracle shows several points of headroom. The idea is sound and the "
        "headroom is real; what is missing is a signal that predicts, before seeing the "
        "labels, which retriever to trust on a given query.")
heading("8.2 Reranking the fused list", 2)
if rrab:
    para(
        "Putting a cross-encoder on top of the fused list made it worse at every setting we "
        "tried, by three to four points of NDCG@10. The reranker is a small out-of-domain "
        "model and the fused ranking it is asked to improve is already good, so its mistakes "
        "cost more than its corrections gain. We varied the depth it reranks to and the "
        "maximum sequence length to rule out truncation as the explanation, and the sign did "
        "not change.")

heading("9. Cost", 1)
if any(diag.values()):
    rows = []
    for d in DS:
        if not diag.get(d):
            continue
        c = diag[d]["cost"]
        rows.append([NICE[d], f"{c['n_docs']:,}", f"{c['bm25_index_seconds']:.1f} s",
                     f"{c['dense_corpus_encode_estimated_min']:.0f} min",
                     f"{c['bm25_query_ms']:.2f} ms", f"{c['dense_query_encode_ms']:.0f} ms",
                     f"{c['embedding_index_mb']:.1f} MB"])
    table(["Collection", "Documents", "BM25 index", "Dense encode", "BM25 query",
           "Dense query", "Embeddings"], rows,
          widths=[1.1, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9])
    caption("table", "Cost of the two first-stage retrievers on one CPU.")
para(
    "The fusion step itself is free in comparison. Every function here is a pass over at "
    "most two hundred candidate documents per query, which takes microseconds; even the "
    "gradient-boosted model is a few hundred tree evaluations. The cost of a hybrid system "
    "is entirely in running the second retriever, which means the choice of fusion function "
    "is a free choice. There is no efficiency argument for leaving it at a default.")

heading("10. Threats to validity", 1)
bullets([
    f"{word(len(DS)).capitalize()} collections, all English, and the BRIGHT "
    f"subset{'' if len(BRIGHT_DS) == 1 else 's'} "
    f"{'has' if len(BRIGHT_DS) == 1 else 'have'} around a hundred queries. Section 6.7 is "
    f"explicit about which differences survive that.",
    "One dense model and one BM25 configuration. The fusion conclusions are about the "
    "merging step given these two inputs; a much stronger dense model would shift where the "
    "optimal weight sits, though the normalisation and sensitivity findings are structural "
    "and should not depend on it.",
    "The out-of-domain parameters all come from SciFact. A different source collection would "
    "give different transfer numbers, and the transfer section should be read as one draw "
    "rather than an average over source collections.",
    "The best-parameter-on-test columns are upper bounds that no deployed system could "
    "reach. They are labelled as such everywhere they appear and are never used as a result.",
    "The learned models are fitted on small tuning splits. Their poor showing is evidence "
    "about this data regime, not about learned fusion in general.",
])

heading("11. Conclusion", 1)
para(
    f"The merging step in a hybrid retriever is usually a default, and it should not be. "
    f"Across {n_methods} fusion functions and {len(DS)} collections, the spread between the "
    f"best and the worst fusion rule reaches {100 * max(spread(d) for d in DS):.1f} points, "
    f"larger on {NICE[MAIN]} than the gain from adding the second retriever at all, "
    f"and the step costs nothing to change.")
bullets([
    f"Normalise the scores. Without normalisation CombSUM loses several points and the "
    f"convex combination degenerates into using one retriever. Which normalisation you pick "
    f"matters much less than picking one.",
    f"Reciprocal rank fusion's k is not a constant. A small k is better on the BEIR "
    f"collections, worth up to {100 * max(rrf_gap.values()):.1f} points; where both "
    f"retrievers are weak the optimum moves to the other end of the grid and the default "
    f"k = 60 beats every parameter tuned elsewhere. Tune it on the collection you will "
    f"serve, or leave it alone.",
    f"Do not reach for a more general fusion function just because it contains the simple "
    f"one. The score-and-rank family subsumes both standard choices and still does not beat "
    f"them, because the extra parameter has to be chosen on the same small tuning split.",
    f"Learned fusion did not pay off at this data scale, with ten features and a few hundred "
    f"tuning queries.",
    f"Read the top of the ranking as a cluster. The significance tests identify bad choices "
    f"much more reliably than they identify a single winner.",
    f"On an unfamiliar collection, prefer a parameter-free rule over a parameter tuned "
    f"somewhere else. A rule with nothing to transfer has nothing to get wrong.",
])

heading("12. References", 1)
for ref in [
    "Bruch, S., Gai, S., and Ingber, A. (2023). An analysis of fusion functions for hybrid "
    "retrieval. ACM Transactions on Information Systems, 42(1). arXiv:2210.11934.",
    "Thakur, N., Reimers, N., Ruckle, A., Srivastava, A., and Gurevych, I. (2021). BEIR: a "
    "heterogeneous benchmark for zero-shot evaluation of information retrieval models. "
    "NeurIPS Datasets and Benchmarks. arXiv:2104.08663.",
    "Su, H., Yen, H., Xia, M., et al. (2024). BRIGHT: a realistic and challenging benchmark "
    "for reasoning-intensive retrieval. arXiv:2407.12883.",
    "Fox, E. A., and Shaw, J. A. (1994). Combination of multiple searches. TREC-2.",
    "Cormack, G. V., Clarke, C. L. A., and Buettcher, S. (2009). Reciprocal rank fusion "
    "outperforms Condorcet and individual rank learning methods. SIGIR.",
    "Bailey, P., Moffat, A., Scholer, F., and Thomas, P. (2017). Retrieval consistency in "
    "the presence of query variations. SIGIR. (Rank-biased centroid.)",
    "Robertson, S., and Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and "
    "beyond. Foundations and Trends in Information Retrieval, 3(4).",
    "Xiao, S., Liu, Z., Zhang, P., and Muennighoff, N. (2023). C-Pack: packaged resources to "
    "advance general Chinese embedding. arXiv:2309.07597.",
]:
    reference(ref)

heading("Appendix: reproducing these results", 1)
para(
    "The repository has one script per stage: the first-stage retrievers, the BRIGHT "
    "conversion, the fusion library, the comparison, the significance tests, the "
    "sample-efficiency study and the figures. Every stage writes its metrics and its full "
    "run file to results/, so any stage can be re-run on its own, and the fusion stages "
    "read the saved runs rather than re-retrieving. run_all.sh runs the whole pipeline in "
    "order and README.md has the environment setup and the dataset download commands. "
    "The complete per-collection table for every fusion function is in FUSION_RESULTS.md.")

emit(r"\end{document}")
tex = OUT / "IR_Project_Report.tex"
tex.write_text("\n".join(LINES))

for _ in range(2):
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                        tex.name], cwd=OUT, capture_output=True, text=True)
if r.returncode != 0:
    print(r.stdout[-3000:])
    raise SystemExit("pdflatex failed")
for junk in ("aux", "log", "out"):
    (OUT / f"IR_Project_Report.{junk}").unlink(missing_ok=True)
print("wrote", tex, "and", OUT / "IR_Project_Report.pdf")
