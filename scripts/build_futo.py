"""Turn FUTO's real swipe corpus (futo-org/swipe.futo.org, MIT) into training and eval data.

Writes data/futo/:
  swipes.npz   every valid English QWERTY swipe from train.jsonl, keyed by lowercase word: real swipe shapes for
               the simulator (kb/textsim.py) to use instead of synthetic paths;
  sentences_{train,test}.jsonl.gz   sentences swiped word by word by one person: {"t": text, "swipes": [paths]}.
Coordinates are mapped onto our keyboard: FUTO's canvas is the three letter rows in [0,1]^2 with 10 key widths
across and the same 1.35 key aspect, so x*10 and y*3 give our key pitches.
"""
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "futo"
MAX_DISTANCE = 110.0  # FUTO's validity score; ~95% of swipes pass, the rest are mostly wrong words
MAX_POINTS = 48


def path_of(rec) -> np.ndarray:
    p = np.array([[d["x"] * 10.0, d["y"] * 3.0] for d in rec["data"]], dtype=np.float32)
    if len(p) > MAX_POINTS:  # keep shape, cap size
        p = p[np.linspace(0, len(p) - 1, MAX_POINTS).round().astype(int)]
    return p


def records(split):
    path = hf_hub_download("futo-org/swipe.futo.org", split, repo_type="dataset", local_dir=OUT)
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r["distance"] <= MAX_DISTANCE and not r.get("potentially_invalid_sentence") and len(r["data"]) >= 2:
                yield r


def word_key(w: str) -> str:
    return w.lower().strip(".,?!;:\"'()")


def sentences(recs):
    groups = defaultdict(dict)
    for r in recs:
        groups[(r["session"], r["sentence"])][r["word_idx"]] = path_of(r)
    for (_, sent), paths in groups.items():
        n = len(sent.split())
        if sorted(paths) == list(range(n)):
            yield {"t": sent, "swipes": [paths[i].round(3).tolist() for i in range(n)]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    words, offsets, pts, train = [], [0], [], []
    for r in records("train.jsonl"):
        train.append(r)
        k = word_key(r["word"])
        if k.isalpha():
            p = path_of(r)
            words.append(k)
            pts.append(p)
            offsets.append(offsets[-1] + len(p))
    np.savez(OUT / "swipes.npz", words=np.array(words), offsets=np.array(offsets, dtype=np.int64),
             points=np.concatenate(pts).astype(np.float16))
    print(f"swipes.npz: {len(words)} swipes of {len(set(words))} distinct words", flush=True)
    for split, recs in (("train", train), ("test", list(records("test.jsonl")))):
        n = 0
        with gzip.open(OUT / f"sentences_{split}.jsonl.gz", "wt") as f:
            for s in sentences(recs):
                f.write(json.dumps(s) + "\n")
                n += 1
        print(f"sentences_{split}: {n} fully swiped sentences", flush=True)


if __name__ == "__main__":
    main()
