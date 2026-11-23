# Which fusion function should a hybrid retriever use?

IT550 Information Retrieval course project. We compare 35 score, rank and learned
fusion functions for hybrid BM25 + dense retrieval, on 3 BEIR and 4 BRIGHT
collections, under one fixed protocol.

Main findings: score normalisation matters (removing it costs 4.1 NDCG@10
points), RRF's default `k = 60` is too large on BEIR and too small on BRIGHT,
and on BRIGHT no function beats the untuned defaults significantly.

## Setup

```bash
uv venv && uv pip install -r requirements.txt
```

BEIR sets are fetched by the loader in `src/common.py`, BRIGHT by
`src/fetch_bright.py`.

## Run

```bash
bash run_all.sh
```

Each stage in `src/` writes its metrics to `results/`, so stages can be re-run on
their own. The scripts in `report/` read those
metrics and rebuild the report and the presentation (LaTeX, needs `pdflatex`),
the slide figures, and a pptx copy of the deck.

Full per-collection results are in `FUSION_RESULTS.md`; the write-up is
`report/IR_Project_Report.pdf` and the talk is
`report/IR_Project_Presentation.pdf`.
