"""Check whether adding documents changes what V2 and V3 retrieved.

Retrieval is deterministic: the same search query against the same index returns the
same chunks. So if, after adding new documents, every saved search query in
part_b_results.csv (V2) and part_c_hyde_results.csv (V3) still returns the same top-5
chunks, the LLM saw exactly the same passages and the recorded answers stay valid.

Run:
    python -m eval.compare_retrieval save      # BEFORE adding documents and re-ingesting
    python -m src.ingest                        # after adding the new documents
    python -m eval.compare_retrieval compare   # lists any question whose chunks changed
"""
import csv
import json
import sys

from src import config
from src.rag import retrieve

FILES = {"V2": config.ROOT / "part_b_results.csv", "V3": config.ROOT / "part_c_hyde_results.csv"}
SNAPSHOT = config.ROOT / "eval" / "retrieval_snapshot.json"


def current():
    """{"V2:Q01": [chunk ids], ...} for every saved search query."""
    out = {}
    for v, path in FILES.items():
        with open(path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                query = (row.get("search_query") or "").strip()
                if query:
                    out[f"{v}:{row['id']}"] = [f"{c['doc_id']}::{c['chunk']}" for c in retrieve(query)]
    return out


def main(step):
    if step == "save":
        SNAPSHOT.write_text(json.dumps(current(), indent=1), encoding="utf-8")
        print("saved", SNAPSHOT)
    elif step == "compare":
        before = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
        after = current()
        changed = [k for k in before if before[k] != after.get(k)]
        print(f"{len(before) - len(changed)}/{len(before)} questions retrieve exactly the same chunks")
        for k in changed:
            new = [c for c in after[k] if c not in before[k]]
            print(f"  CHANGED {k}: new chunks {new}")
        if not changed:
            print("No change: the recorded V2/V3 answers are still valid for the bigger corpus.")
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
