"""Build data/corpus/<name>_{train,valid}.jsonl.gz: short messages cut from FineWeb web text (ODC-BY), for
vocabulary breadth. SODA (build_corpus.py) is everyday dialogue and lacks words like "prediction engine".

  uv run python scripts/build_web_corpus.py web HuggingFaceFW/fineweb-edu     # educational pages
  uv run python scripts/build_web_corpus.py casual HuggingFaceFW/fineweb      # everything: forums, blogs, news

Each line: {"t": 1-2 consecutive sentences of 3-30 words, "c": []}.
"""
import gzip
import json
import random
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

OUT = Path(__file__).resolve().parent.parent / "data" / "corpus"
SPLIT = re.compile(r"(?<=[.!?])\s+")
OK = re.compile(r"^[A-Za-z0-9 ,.?!'\"():;/&@$-]+$")
TARGET = 1_500_000


def main(name: str, dataset: str):
    rng = random.Random(0)
    path = hf_hub_download(dataset, "sample/10BT/000_00000.parquet", repo_type="dataset")
    pf = pq.ParquetFile(path)
    n = 0
    with gzip.open(OUT / f"{name}_train.jsonl.gz", "wt") as tr, gzip.open(OUT / f"{name}_valid.jsonl.gz", "wt") as va:
        for batch in pf.iter_batches(batch_size=2000, columns=["text"]):
            for doc in batch.column(0).to_pylist():
                sents = [s.strip() for s in SPLIT.split(doc.replace("\n", " ")) if s.strip()]
                for i in range(0, len(sents), 8):  # a few messages per document, spread out
                    k = rng.choice([1, 1, 2])
                    text = " ".join(sents[i:i + k])
                    words = text.split()
                    if 3 <= len(words) <= 30 and len(text) <= 220 and OK.match(text):
                        (va if rng.random() < 0.02 else tr).write(json.dumps({"t": text, "c": []}) + "\n")
                        n += 1
            if n >= TARGET:
                break
    print(f"{name}: {n} messages")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
