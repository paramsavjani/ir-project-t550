import json
import re
import subprocess

from deck_data import (BASELINES, BEIR, BRIGHT_DS, CONTROLS, DS, FIG, M, MAIN,
                       NICE, OOD, OUT, RES, bm, diag, dn, family, family_best,
                       has, n_methods, pooled, ranked_fusion, repro_max, score,
                       show_param, sigf, spread_main, rrf_gap, winner, word)

SFIG = FIG / "slides"
REPO = "https://github.com/paramsavjani/ir-project-t550"
AUTHORS = r"Param Savjani (202303046) \quad\textbullet\quad Nidhi Dodiya (202303009)"

PREAMBLE = r"""\documentclass[aspectratio=169,10pt]{beamer}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{booktabs}
\usepackage{makecell}
\usepackage{graphicx}
\usepackage{tikz}
\usepackage{xcolor}
\usepackage{amsmath}

\usetheme{metropolis}
\metroset{sectionpage=none, numbering=fraction, progressbar=frametitle,
          block=fill}

\definecolor{Navy}{HTML}{14407A}
\definecolor{Sky}{HTML}{4C8FD1}
\definecolor{Amber}{HTML}{D98A00}
\definecolor{Teal}{HTML}{1B8A7A}
\definecolor{Ink}{HTML}{1A1A1A}
\definecolor{Paper}{HTML}{FFFFFF}
\definecolor{Mist}{HTML}{EEF2F8}

\setbeamercolor{normal text}{fg=Ink, bg=Paper}
\setbeamercolor{alerted text}{fg=Navy}
\setbeamercolor{example text}{fg=Teal}
\setbeamercolor{frametitle}{bg=Navy, fg=white}
\setbeamercolor{progress bar}{fg=Amber, bg=Sky}
\setbeamercolor{title separator}{fg=Amber}
\setbeamercolor{block title}{bg=Mist, fg=Navy}
\setbeamercolor{block body}{bg=Mist, fg=Ink}
\setbeamercolor{itemize item}{fg=Navy}
\setbeamercolor{itemize subitem}{fg=Sky}
\setbeamercolor{footline}{fg=Navy}
\setbeamerfont{frametitle}{size=\large, series=\bfseries}
\setbeamerfont{footnote}{size=\scriptsize}
\setbeamertemplate{itemize item}{\textbullet}
\setbeamertemplate{itemize subitem}{--}

\renewcommand\cellalign{tl}
\renewcommand\theadalign{tc}
\setlength{\tabcolsep}{4.5pt}
\renewcommand{\arraystretch}{1.18}

\newcommand{\stat}[3]{%
  \begin{minipage}[t]{0.31\textwidth}\centering
    \textcolor{#1}{\fontsize{34}{36}\selectfont\textbf{#2}}\\[4pt]
    {\footnotesize #3}
  \end{minipage}}

\newcommand{\statw}[3]{%
  \begin{minipage}[t]{0.42\textwidth}\centering
    \textcolor{#1}{\fontsize{30}{32}\selectfont\textbf{#2}}\\[3pt]
    {\footnotesize #3}
  \end{minipage}}

\newcommand{\lead}[1]{{\small\textcolor{Navy}{\textbf{#1}}}}

\begin{document}
"""

LINES = [PREAMBLE]
ESCAPES = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
           "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
           "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
GREEK = {"alpha": r"\alpha", "beta": r"\beta", "gamma": r"\gamma", "phi": r"\phi"}
NUM = re.compile(r"^[-+]?[\d.,]+%?$|^-$|^$")


def esc(text):
    s = "".join(ESCAPES.get(ch, ch) for ch in str(text))
    for w, sym in GREEK.items():
        s = re.sub(rf"\b{w}\b", "$" + sym.replace("\\", "\\\\") + "$", s)
    s = re.sub(r"\bk = (\d+)", r"$k = \1$", s)
    return s.replace(" - ", " -- ")


def emit(s=""):
    LINES.append(s)


def frame(title, subtitle=None):
    emit(r"\begin{frame}{" + esc(title) + "}")
    if subtitle:
        emit(r"\vspace{-6pt}{\footnotesize\itshape\textcolor{Sky}{"
             + esc(subtitle) + r"}}\par\vspace{6pt}")


def end():
    emit(r"\end{frame}")
    emit()


def bullets(items, size=r"\small", sep=2):
    emit(size)
    emit(r"\begin{itemize}\setlength{\itemsep}{" + str(sep) + "pt}")
    for it in items:
        if isinstance(it, tuple):
            emit(r"\item[] \smallskip \lead{" + esc(it[0]) + "}")
            emit(r"\begin{itemize}\setlength{\itemsep}{1pt}")
            for sub in it[1]:
                emit(r"\item " + esc(sub))
            emit(r"\end{itemize}")
        else:
            emit(r"\item " + esc(it))
    emit(r"\end{itemize}")


def table(headers, rows, bold_last=False, size=r"\footnotesize", colour_col=None):
    spec = ["l"]
    for i in range(1, len(headers)):
        vals = [str(r[i]).strip() for r in rows if i < len(r)]
        if vals and all(NUM.match(v) for v in vals):
            spec.append("r")                       # numbers line up on the right
        elif vals and max(len(v) for v in vals) > 24:
            spec.append("l")                       # prose reads better flush left
        else:
            spec.append("c")
    emit(r"\centering" + size)
    emit(r"\begin{tabular}{" + "".join(spec) + "}")
    emit(r"\toprule")
    head = []
    for h in headers:
        h = str(h)
        head.append(r"\makecell[c]{\textbf{"
                    + r"}\\\textbf{".join(esc(x) for x in h.split("\n")) + "}}"
                    if "\n" in h else r"\textbf{" + esc(h) + "}")
    emit(r"\rowcolor{Mist}" if False else "")
    emit(" & ".join(head) + r" \\")
    emit(r"\midrule")
    for ri, row in enumerate(rows):
        cells = [r"\makecell[l]{" + r"\\".join(esc(x) for x in str(v).split("\n")) + "}"
                 if "\n" in str(v) else esc(v) for v in row]
        if colour_col is not None and ri < len(rows):
            cells[colour_col] = r"\textcolor{Navy}{\textbf{" + cells[colour_col] + "}}"
        if bold_last and ri == len(rows) - 1:
            cells = [r"\textbf{" + c + "}" for c in cells]
        emit(" & ".join(cells) + r" \\")
    emit(r"\bottomrule")
    emit(r"\end{tabular}")


def picture(name, width=0.92, folder=SFIG):
    emit(r"\centering")
    emit(r"\includegraphics[width=" + f"{width}" + r"\linewidth]{"
         + str((folder / name).as_posix()) + "}")


def columns(left, right, split=0.5, gap=0.02):
    emit(r"\begin{columns}[T]")
    emit(r"\begin{column}{" + f"{split - gap:.2f}" + r"\textwidth}")
    left()
    emit(r"\end{column}")
    emit(r"\begin{column}{" + f"{1 - split - gap:.2f}" + r"\textwidth}")
    right()
    emit(r"\end{column}")
    emit(r"\end{columns}")


def note(text, size=r"\scriptsize"):
    emit(r"\vspace{4pt}")
    emit(r"{" + size + r"\textcolor{Navy}{" + esc(text) + "}}")


# --------------------------------------------------------------------------- #
# 1. title
# --------------------------------------------------------------------------- #
emit(r"""\begin{frame}[plain]
\vspace{1.1cm}
\begin{center}
{\Large\bfseries\textcolor{Navy}{Which fusion function should a hybrid retriever use?}}\\[10pt]
{\normalsize A controlled comparison of """ + str(n_methods) + r""" score, rank and learned
fusion functions on BEIR and BRIGHT}\\[22pt]
{\small """ + AUTHORS + r"""}\\[6pt]
{\small IT550 Information Retrieval}\\[14pt]
{\footnotesize\texttt{""" + REPO.replace("_", r"\_") + r"""}}
\end{center}
\end{frame}
""")

# --------------------------------------------------------------------------- #
# 2. the problem
# --------------------------------------------------------------------------- #
frame("A hybrid retriever has to merge two ranked lists",
      "and the merge rule is almost always left at a library default")


bullets([
    "BM25 matches words. A dense encoder matches meaning. They fail on different "
    "queries, so first-stage retrieval now runs both and merges the two lists.",
    "The merge is one line of code with one parameter. Almost everyone uses "
    "reciprocal rank fusion at k = 60, or a weighted sum of min-max normalised "
    "scores, because that is what the library shipped with -- and nobody checks "
    "whether it was the right choice for their data.",
], size=r"\footnotesize", sep=4)
emit(r"\vspace{2pt}")
picture("sf_headroom.png", 0.60)
emit(r"\par\vspace{1pt}")
emit(r"{\scriptsize " + esc(
    "Each retriever finds relevant documents the other misses. That disagreement "
    "is the headroom every fusion rule competes for.") + "}")
end()

# --------------------------------------------------------------------------- #
# 3. basis paper
# --------------------------------------------------------------------------- #
frame("What we reproduce, and what we add",
      "Bruch, Gai and Ingber, An Analysis of Fusion Functions for Hybrid "
      "Retrieval, ACM TOIS 2023")


def _claims():
    emit(r"\begin{block}{Their claims, which we test}")
    bullets([
        "a convex combination of normalised scores beats reciprocal rank fusion",
        "reciprocal rank fusion is sensitive to its parameter, despite its "
        "reputation for being parameter-free",
        "ordinary min-max throws information away; a theoretical variant is better",
        "the convex weight is sample efficient",
    ], size=r"\scriptsize", sep=3)
    emit(r"\end{block}")


def _ours():
    emit(r"\begin{block}{What we add}")
    bullets([
        f"{n_methods} functions in four families instead of a handful, including "
        f"two-parameter families and a learned tree model",
        "a family that uses score and rank together, which contains both standard "
        "choices as special cases",
        f"BRIGHT (2024), {word(len(BRIGHT_DS))} subsets, where both retrievers are "
        f"weak, as a stress test",
        "per-query significance tests against the two defaults people deploy",
    ], size=r"\scriptsize", sep=3)
    emit(r"\end{block}")


columns(_claims, _ours)
end()

# --------------------------------------------------------------------------- #
# 4. setup
# --------------------------------------------------------------------------- #
frame("Setup and protocol",
      "the inputs are held fixed, so every difference comes from the fusion rule")
rows = []
for d in DS:
    ref = bm[d].get("paper_ndcg10")
    rows.append([NICE[d], "BEIR" if d in BEIR else "BRIGHT",
                 f"{bm[d]['metrics']['NDCG@10']:.4f}",
                 f"{ref:.3f}" if ref else "-",
                 f"{dn[d]['metrics']['NDCG@10']:.4f}",
                 "train" if d == "scifact" else ("dev" if d == "nfcorpus" else "none")])
table(["Collection", "Source", "Our BM25", "BEIR paper BM25", "Dense (bge-small)",
       "Tuning split"], rows)
emit(r"\vspace{6pt}")
bullets([
    f"BM25 (k1 = 0.9, b = 0.4, Porter stemming) reproduces the published BEIR "
    f"numbers to within {100 * repro_max:.1f} points. bge-small-en-v1.5, zero-shot, "
    f"exact cosine. Nothing is fine-tuned; everything runs on one CPU.",
    "The two runs are computed once per collection and saved, so every fusion "
    "function reads the same two files.",
    f"A function with parameters searches its grid on a train or dev split, is "
    f"frozen, and is applied once to test. The {len(OOD)} collections with no "
    f"tuning split inherit the parameter tuned on SciFact -- the out-of-domain, "
    f"and realistic, setting.",
    "Paired bootstrap over per-query NDCG@10, 10,000 resamples, Bonferroni corrected.",
], size=r"\scriptsize", sep=3)
end()

# --------------------------------------------------------------------------- #
# 5. the functions
# --------------------------------------------------------------------------- #
frame(f"The {n_methods} fusion functions", "four families")
table(["Family", "Functions", "Idea"], [
    ["score-based",
     "CC under 9 normalisations, gamma-sharpened CC, CombSUM / MNZ /\n"
     "ANZ / MAX / MIN / MED, weighted CombMNZ",
     "put both score lists on a\ncomparable scale, then add"],
    ["rank-based",
     "RRF (fixed k, tuned k, tuned weight and k), RBC (phi, weight\n"
     "and phi), inverse square rank, Borda count",
     "discard the scores,\nuse only the positions"],
    ["score+rank", "CC + reciprocal rank, with a mixing weight beta",
     "use both; contains the two\nstandard choices as special cases"],
    ["learned", "logistic regression and gradient-boosted trees over 10 features",
     "fit the rule instead of\nchoosing a formula"],
], size=r"\scriptsize")
emit(r"\vspace{8pt}")
emit(r"\begin{block}{The invariant that makes the comparison valid}")
emit(r"{\scriptsize " + esc(
    "Every normalisation maps a retrieved document strictly above the stand-in "
    "value for an absent one, so a document a retriever returned can never be "
    "outranked by one it never saw. Getting that wrong is a silent bug: it breaks "
    "the convex combination's own endpoints, which is how we caught it.") + "}")
emit(r"\end{block}")
end()

# --------------------------------------------------------------------------- #
# 6. headline
# --------------------------------------------------------------------------- #
frame("The merge rule matters as much as the second retriever")
emit(r"\vspace{10pt}")
emit(r"\begin{center}")
emit(r"\stat{Navy}{" + str(n_methods) + r"}{fusion functions compared, under one "
     r"fixed protocol on " + str(len(DS)) + r" collections}\hfill")
emit(r"\stat{Amber}{" + f"{100 * spread_main:.1f}" + r"}{NDCG@10 points between the "
     r"best and the worst rule on " + NICE[MAIN] + r"}\hfill")
emit(r"\stat{Teal}{" + f"{100 * max(rrf_gap.values()):.1f}" + r"}{points lost on "
     r"SciFact by leaving RRF at its default $k=60$}")
emit(r"\end{center}")
emit(r"\vspace{14pt}")
emit(r"{\small " + esc(
    f"Adding the dense retriever to BM25 at all is worth "
    f"{100 * (score(MAIN, 'Dense only') - score(MAIN, 'BM25 only')):.1f} points on "
    f"{NICE[MAIN]} - less than the spread between fusion rules. And changing the "
    f"fusion rule costs nothing: same two runs, same latency.") + "}")
end()

# --------------------------------------------------------------------------- #
# 7. the ranking figure
# --------------------------------------------------------------------------- #
frame(f"Every fusion function on {NICE[MAIN]}",
      f"best is {winner} at {score(MAIN, winner):.4f}; the other 24 sit between "
      f"the two groups shown")
picture("sf_ranking.png", 0.88)
end()

# --------------------------------------------------------------------------- #
# 8. the main table
# --------------------------------------------------------------------------- #
frame("All seven collections",
      "the two single retrievers, the two deployed defaults, and the best "
      "function we found")
rows = []
for d in DS:
    bm_, _ = ranked_fusion(d)[0]
    best_def = max(score(d, "RRF (k=60)"), score(d, "CC (minmax)"))
    rows.append([NICE[d], f"{score(d, 'BM25 only'):.4f}",
                 f"{score(d, 'Dense only'):.4f}", f"{score(d, 'RRF (k=60)'):.4f}",
                 f"{score(d, 'CC (minmax)'):.4f}", bm_, f"{score(d, bm_):.4f}",
                 f"{100 * (score(d, bm_) - best_def):+.2f}"])
table(["Collection", "BM25", "Dense", "RRF k=60", "CC min-max",
       "best function here", "its\nNDCG@10", "points over the\nbetter default"],
      rows, size=r"\scriptsize")
gains = [score(d, ranked_fusion(d)[0][0])
         - max(score(d, "RRF (k=60)"), score(d, "CC (minmax)")) for d in DS]
no_gain = [d for d in DS if score(d, ranked_fusion(d)[0][0])
           <= max(score(d, "BM25 only"), score(d, "Dense only")) + 1e-9]
emit(r"\vspace{8pt}")
bullets([
    f"Searching the whole space is worth {100 * min(gains):.1f} to "
    f"{100 * max(gains):.1f} points over the better default, for no extra "
    f"retrieval cost.",
    f"That is smaller than the {100 * spread_main:.1f}-point gap between the best "
    f"and the worst rule. The upside of searching is modest; the downside of "
    f"choosing badly is large.",
] + ([f"On {', '.join(NICE[d] for d in no_gain)} no fusion function beats the "
      f"better single retriever at all. A fusion rule cannot manufacture signal "
      f"that is not in its inputs."] if no_gain else []), size=r"\scriptsize", sep=3)
end()

# --------------------------------------------------------------------------- #
# 9. normalisation
# --------------------------------------------------------------------------- #
frame("Result 1: normalisation is not cosmetic")


def _tab():
    rows = []
    for d in DS:
        rows.append([NICE[d], f"{score(d, 'CombSUM (minmax)'):.4f}",
                     f"{score(d, 'CombSUM (raw, no norm)'):.4f}",
                     f"{100 * (score(d, 'CombSUM (raw, no norm)') - score(d, 'CombSUM (minmax)')):+.1f}",
                     show_param(M(d).get("CC (raw, no norm)", {}).get("param"))])
    table(["Collection", "CombSUM\nmin-max", "CombSUM\nraw", "points",
           "weight chosen\nfor CC raw"], rows, size=r"\tiny")
    deg = [d for d in DS
           if show_param(M(d).get("CC (raw, no norm)", {}).get("param")) in ("0.0", "1.0")]
    emit(r"\vspace{6pt}")
    bullets([
        "BM25 scores and cosine similarities differ by an order of magnitude, so "
        "an unnormalised weighted sum is dominated by whichever scale is larger.",
        "The tuner escapes by choosing an extreme weight"
        + (f": on {len(deg)} of {len(DS)} collections it switches one retriever "
           f"off completely, so the hybrid is not a hybrid." if deg else "."),
        "This is why rank-based fusion became the default -- not because ranks are "
        "better, but because ranks cannot be used wrongly.",
    ], size=r"\tiny", sep=3)


columns(_tab, lambda: picture("sf_norm_small.png", 1.0), split=0.56)
end()

# --------------------------------------------------------------------------- #
# 10. RRF k
# --------------------------------------------------------------------------- #
frame("Result 2: there is no single right k for reciprocal rank fusion",
      "k = 60 is the value in the original paper and in essentially every library")


def _tab2():
    rows = []
    for d in DS:
        if d not in rrf_gap:
            continue
        r = M(d)["RRF (tuned k)"]
        rows.append([NICE[d], f"{score(d, 'RRF (k=60)'):.4f}", show_param(r["param"]),
                     f"{score(d, 'RRF (tuned k)'):.4f}", f"{100 * rrf_gap[d]:+.1f}"])
    table(["Collection", "RRF k = 60", "tuned k", "NDCG@10", "points"], rows,
          size=r"\tiny")
    emit(r"\vspace{6pt}")
    bullets([
        "k controls how fast the rank weight decays. A large k flattens the "
        "weights until fusion is close to a vote on membership.",
        "On BEIR a small k is right and tuning gains up to 0.9 points. On BRIGHT "
        "the finding reverses: the optimum runs to the far end of the grid, and "
        "the untuned k = 60 beats a k tuned on SciFact by up to 3.1 points.",
        "Flattening is right when both retrievers are weak, because all that "
        "survives is whether a document appeared in both lists at all.",
        "Advice: tune k on the collection you will serve. If you cannot, leave it "
        "at 60 rather than importing a value tuned somewhere else.",
    ], size=r"\tiny", sep=3)


columns(_tab2, lambda: picture("sf_rrfk_small.png", 1.0), split=0.52)
end()

# --------------------------------------------------------------------------- #
# 11. families
# --------------------------------------------------------------------------- #
fams = ["score-based", "rank-based", "score+rank", "learned"]
wins = {f: 0 for f in fams}
for d in DS:
    wins[max(fams, key=lambda f: family_best(d, f)[1])] += 1
order = sorted(fams, key=lambda f: -wins[f])
losses = {f: sum(1 for d in DS
                 if family_best(d, f)[1] == min(family_best(d, g)[1] for g in fams))
          for f in fams}

frame(f"Result 3: {order[0]} fusion wins, and generalising does not help")
rows = [[NICE[d]] + [f"{family_best(d, f)[1]:.4f}" for f in fams]
        + [f"{max(score(d, 'BM25 only'), score(d, 'Dense only')):.4f}"] for d in DS]
table(["Collection"] + fams + ["best single\nretriever"], rows, size=r"\scriptsize")
emit(r"\vspace{8pt}")
bullets([
    f"{order[0].capitalize()} fusion is best on {wins[order[0]]} of {len(DS)} "
    f"collections. The weakest family is {max(losses, key=losses.get)}, which is "
    f"what library defaults use.",
    f"The score-and-rank family contains the convex combination (beta = 1) and "
    f"weighted RRF (beta = 0) as special cases, so at its optimum it cannot be "
    f"worse than either -- and it still wins on only {wins['score+rank']} of "
    f"{len(DS)}. The tuner lands on an endpoint: the extra degree of freedom adds "
    f"variance to the selection and buys nothing.",
    "Learned fusion did not pay off either: ten features, a tree model, small "
    "tuning splits, and features the formulas already use.",
    "Lesson: a more general fusion function still has to be searched on the same "
    "small tuning split. Generality is not free.",
], size=r"\scriptsize", sep=3)
end()

# --------------------------------------------------------------------------- #
# 12. transfer
# --------------------------------------------------------------------------- #
cc_loss = [M(d)["CC (minmax)"]["loss_vs_best"] for d in OOD if has(d, "CC (minmax)")]
rrf_loss = [M(d)["RRF (tuned k)"]["loss_vs_best"] for d in OOD if has(d, "RRF (tuned k)")]
frame("Result 4: can you reuse a parameter on a new collection?",
      "NDCG@10 given up by freezing the parameter on SciFact instead of tuning "
      "on the target")
emit(r"\begin{center}")
emit(r"\statw{Navy}{" + f"{100 * sum(cc_loss) / len(cc_loss):.2f}"
     + r"}{points given up by the convex combination, transferred weight}"
       r"\hspace{1.2cm}")
emit(r"\statw{Amber}{" + f"{100 * sum(rrf_loss) / len(rrf_loss):.2f}"
     + r"}{points given up by RRF, transferred $k$}")
emit(r"\end{center}")
emit(r"\vspace{4pt}")
picture("sf_transfer.png", 0.58)

end()

# --------------------------------------------------------------------------- #
# 13. significance
# --------------------------------------------------------------------------- #
frame("Which differences are actually real",
      "paired bootstrap over per-query NDCG@10, 10,000 resamples, Bonferroni "
      "corrected")


def nq(ds):
    p = RES / f"{ds}_bm25_run.json"
    return len(json.load(open(p))) if p.exists() else 0


def counts(d, ref):
    blk = sigf[d]["references"].get(ref)
    if not blk:
        return "-", "-"
    return (sum(1 for r in blk["rows"] if r["significant"] and r["mean_diff"] > 0),
            sum(1 for r in blk["rows"] if r["significant"] and r["mean_diff"] < 0))


rows = []
for d in DS:
    if not sigf.get(d):
        continue
    rb, rw = counts(d, "RRF (k=60)")
    cb, cw = counts(d, "CC (minmax)")
    rows.append([NICE[d], f"{nq(d):,}", rb, rw, cb, cw])
if pooled:
    def pc(ref):
        blk = pooled["references"].get(ref)
        if not blk:
            return "-", "-"
        return (sum(1 for r in blk["rows"] if r["significant"] and r["mean_diff"] > 0),
                sum(1 for r in blk["rows"] if r["significant"] and r["mean_diff"] < 0))
    rb, rw = pc("RRF (k=60)")
    cb, cw = pc("CC (minmax)")
    rows.append(["BRIGHT, all four pooled", "392", rb, rw, cb, cw])
table(["Collection", "queries", "beat\nRRF k=60", "lost to\nRRF k=60",
       "beat\nCC min-max", "lost to\nCC min-max"], rows, size=r"\scriptsize",
      bold_last=bool(pooled))

big = max(DS, key=nq)
blk = sigf[big]["references"].get("RRF (k=60)") if sigf.get(big) else None
bul = []
if blk:
    beat = sorted([r for r in blk["rows"] if r["significant"] and r["mean_diff"] > 0
                   and r["method"] not in BASELINES + CONTROLS],
                  key=lambda r: -r["mean_diff"])
    if beat:
        bul.append(f"Power tracks query count. On {NICE[big]} ({nq(big):,} queries) "
                   f"{len(beat)} fusion functions beat the RRF default "
                   f"significantly, led by {beat[0]['method']} at "
                   f"{100 * beat[0]['mean_diff']:+.2f} points. The table's count "
                   f"also includes the unnormalised controls.")
bul += [
    "With a few hundred queries it reverses: almost nothing is significantly "
    "better than a sensible default, while the bad choices are significantly "
    "worse. Read the top of the ranking as a cluster -- the tests rule choices "
    "out far more reliably than they crown one.",
]
if pooled and not any(r["significant"] and r["mean_diff"] > 0
                      for b in pooled["references"].values() for r in b["rows"]):
    bul.append(f"Pooling all four BRIGHT subsets into one 392-query test is the "
               f"strongest result here: not one of the {n_methods} functions beats "
               f"either default significantly. On reasoning-intensive data, leave "
               f"the fusion rule alone.")
emit(r"\vspace{6pt}")
bullets(bul, size=r"\scriptsize", sep=3)
end()

# --------------------------------------------------------------------------- #
# 14. negative results
# --------------------------------------------------------------------------- #
frame("Two things that did not work",
      "reported because a bounded negative result is worth more than an "
      "unreported one")


def _a():
    emit(r"\begin{block}{Choosing the weight per query}")
    emit(r"{\scriptsize " + esc(
        "A confidence heuristic, then a learned gate over sixteen features. "
        "Neither beat the single tuned weight on any collection, although a "
        "per-query oracle shows several points of headroom. The idea is sound; "
        "the missing piece is a signal that predicts which retriever to trust "
        "before seeing the labels.") + "}")
    emit(r"\end{block}")


def _b():
    emit(r"\begin{block}{Reranking the fused list}")
    emit(r"{\scriptsize " + esc(
        "A cross-encoder on top of the fused ranking made it worse at every "
        "setting, by three to four points. The reranker is small and out of "
        "domain, and the ranking it is asked to improve is already good, so its "
        "mistakes cost more than its corrections gain. Varying the depth and the "
        "sequence length did not change the sign.") + "}")
    emit(r"\end{block}")


columns(_a, _b)
emit(r"\vspace{6pt}")
emit(r"{\scriptsize " + esc(
    "Both are reported with the bound attached: the oracle gap says how much a "
    "better per-query signal could still be worth, and the ablation says the "
    "reranking result is not a truncation artefact.") + "}")
end()

# --------------------------------------------------------------------------- #
# 15. takeaways
# --------------------------------------------------------------------------- #
frame("What to take away")
bullets([
    "Normalise the scores. Without it CombSUM loses several points and the convex "
    "combination degenerates into using one retriever. Which normalisation you "
    "pick matters much less than picking one.",
    f"RRF's k is not a constant. A small k is better on BEIR, worth up to "
    f"{100 * max(rrf_gap.values()):.1f} points; where both retrievers are weak the "
    f"optimum moves to the other end of the grid and the default k = 60 beats "
    f"everything tuned elsewhere.",
    "Do not reach for a more general fusion function just because it contains the "
    "simple one. The score-and-rank family subsumes both standard choices and "
    "still does not beat them.",
    "Read the top of the ranking as a cluster. The tests identify bad choices far "
    "more reliably than they crown a single winner.",
    "On an unfamiliar collection, prefer a parameter-free rule over a parameter "
    "tuned somewhere else.",
], size=r"\small", sep=4)
emit(r"\vspace{6pt}")
emit(r"\begin{block}{Limitations}")
emit(r"{\scriptsize " + esc(
    f"{word(len(DS)).capitalize()} English collections, around a hundred queries "
    f"on each BRIGHT subset, one dense model, and every out-of-domain parameter "
    f"transferred from SciFact.") + "}")
emit(r"\end{block}")
end()

emit(r"\begin{frame}[plain]")
emit(r"\vspace{2.2cm}\begin{center}")
emit(r"{\Large\bfseries\textcolor{Navy}{Thank you}}\\[16pt]")
emit(r"{\small Code, data and the full per-collection table:}\\[5pt]")
emit(r"{\footnotesize\texttt{" + REPO.replace("_", r"\_") + r"}}")
emit(r"\end{center}\end{frame}")
emit(r"\end{document}")

tex = OUT / "IR_Project_Presentation.tex"
tex.write_text("\n".join(LINES) + "\n")
for _ in range(2):
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                        tex.name], cwd=OUT, capture_output=True, text=True)
if r.returncode:
    print(r.stdout[-3000:])
    raise SystemExit("pdflatex failed")
for ext in ("aux", "log", "out", "nav", "snm", "toc", "vrb"):
    (OUT / f"IR_Project_Presentation.{ext}").unlink(missing_ok=True)
print("wrote", tex.with_suffix(".pdf"))
