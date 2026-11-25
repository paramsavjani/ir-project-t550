import json
import sys
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "datasets"
REPO = "xlangai/BRIGHT"

DEFAULT = ["pony", "theoremqa_theorems", "economics", "psychology"]


def grab(folder, subset):
    path = hf_hub_download(REPO, f"{folder}/{subset}-00000-of-00001.parquet",
                           repo_type="dataset")
    return pd.read_parquet(path)


def clean_ids(value):
    if value is None:
        return []
    out = [str(v) for v in list(value) if str(v) not in ("N/A", "", "nan")]
    return out


def convert(subset):
    name = f"bright_{subset}"
    out = DATA / name
    (out / "qrels").mkdir(parents=True, exist_ok=True)

    docs = grab("documents", subset)
    ex = grab("examples", subset)

    with open(out / "corpus.jsonl", "w") as f:
        for doc_id, content in zip(docs["id"], docs["content"]):
            f.write(json.dumps({"_id": str(doc_id), "title": "",
                                "text": str(content)}) + "\n")

    known = set(str(d) for d in docs["id"])
    exclusions, n_rel, n_missing, kept = {}, 0, 0, 0
    with open(out / "queries.jsonl", "w") as fq, open(out / "qrels" / "test.tsv", "w") as ft:
        ft.write("query-id\tcorpus-id\tscore\n")
        for _, row in ex.iterrows():
            qid = f"{subset}_{row['id']}"
            gold = [g for g in clean_ids(row["gold_ids"])]
            present = [g for g in gold if g in known]
            n_missing += len(gold) - len(present)
            if not present:
                continue
            kept += 1
            fq.write(json.dumps({"_id": qid, "text": str(row["query"])}) + "\n")
            for g in present:
                ft.write(f"{qid}\t{g}\t1\n")
                n_rel += 1
            exc = [e for e in clean_ids(row["excluded_ids"]) if e in known]
            if exc:
                exclusions[qid] = exc

    with open(out / "exclusions.json", "w") as f:
        json.dump(exclusions, f)

    info = {"dataset": name, "documents": len(docs), "queries_total": len(ex),
            "queries_kept": kept, "relevance_judgements": n_rel,
            "gold_ids_not_in_corpus": n_missing,
            "queries_with_exclusions": len(exclusions)}
    print(f"[{name}] {info['documents']:,} docs | {kept}/{len(ex)} queries kept | "
          f"{n_rel} qrels | {len(exclusions)} queries have exclusions"
          + (f" | WARNING {n_missing} gold ids missing from corpus" if n_missing else ""))
    return info


if __name__ == "__main__":
    subsets = sys.argv[1:] or DEFAULT
    summary = [convert(s) for s in subsets]
    with open(DATA / "bright_info.json", "w") as f:
        json.dump(summary, f, indent=2)
