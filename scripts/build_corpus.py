"""Build data/corpus/{train,valid}.jsonl.gz from SODA (allenai/soda, CC-BY-4.0): chat messages with context.

Each line: {"t": target message, "c": [[who, text], ...]} where who is "me" (the target's speaker) or "them".
A target is the first 1-3 sentences of a dialogue turn; the context is up to 3 earlier turns.
"""
import gzip
import json
import random
import re
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

OUT = Path(__file__).resolve().parent.parent / "data" / "corpus"
SPLIT_SENT = re.compile(r"(?<=[.!?])\s+")


def messages(dialogue, speakers, rng, per_dialogue):
    turns = list(range(len(dialogue)))
    rng.shuffle(turns)
    for i in turns[:per_dialogue]:
        sents = SPLIT_SENT.split(dialogue[i].strip())
        text = " ".join(sents[: rng.choice([1, 1, 2, 2, 3])]).strip()
        if not 2 <= len(text) <= 280:
            continue
        ctx = [["me" if speakers[j] == speakers[i] else "them", dialogue[j][:200]] for j in range(max(0, i - 3), i)]
        yield {"t": text, "c": ctx}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    for split, per in (("train", 2), ("valid", 1)):
        path = hf_hub_download("allenai/soda", f"{split}.parquet", repo_type="dataset")
        df = pd.read_parquet(path, columns=["dialogue", "speakers"])
        n = 0
        with gzip.open(OUT / f"{split}.jsonl.gz", "wt") as f:
            for dialogue, speakers in zip(df["dialogue"], df["speakers"]):
                for m in messages(list(dialogue), list(speakers), rng, per):
                    f.write(json.dumps(m, ensure_ascii=False) + "\n")
                    n += 1
        print(f"{split}: {n} messages from {len(df)} dialogues -> {OUT / f'{split}.jsonl.gz'}", flush=True)


if __name__ == "__main__":
    main()
