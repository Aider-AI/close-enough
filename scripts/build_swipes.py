"""Build the reader's training and test swipes from FUTO's corpus (futo-org/swipe.futo.org, MIT), with timestamps.

Sources (downloaded into data/futo/ on first use):
  train.jsonl, dev.jsonl   the main collection: Wikipedia sentences, about 1M swipes;
  swipe-2                  informal text (reviews, TV dialogue);
  swipe-3                  many distinct words, more informal text, some misspellings;
  swipe-4                  words that are easy to confuse when swiped.
test.jsonl is kept apart, as the yardstick. swipe-5 (other layouts and languages) is not used.

Writes data/futo/:
  swipes_v2.npz            every valid swipe: `words`, `offsets`, `points` (x, y in key pitches), `times` (ms from the
                           swipe's first point), `source` (index into SOURCES);
  sentences_test_t.jsonl.gz  the test split's fully swiped sentences: {"t": text, "swipes": [[[x, y, ms], ...], ...]}.
FUTO's canvas is the three letter rows in [0,1]^2, 10 key widths across: x*10 and y*3 give our key pitches.

  uv run python scripts/build_swipes.py
"""
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "futo"
SOURCES = ["train.jsonl", "dev.jsonl", "swipe-2/swipe2.jsonl", "swipe-3/swipe3.jsonl", "swipe-4/swipe4.jsonl"]
MAX_DISTANCE = 110.0  # FUTO's validity score; the swipes beyond it are mostly of a wrong word
MAX_POINTS = 300


def records(name):
    path = OUT / name
    if not path.exists():
        path = Path(hf_hub_download("futo-org/swipe.futo.org", name, repo_type="dataset", local_dir=OUT))
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if (r["distance"] <= MAX_DISTANCE and not r.get("potentially_invalid_sentence")
                    and isinstance(r["data"], list) and len(r["data"]) >= 2):
                yield r


def path_of(rec) -> tuple[np.ndarray, np.ndarray]:
    """(points (n, 2) in key pitches, times (n,) in ms from the first point)."""
    d = rec["data"]
    if len(d) > MAX_POINTS:  # keep the shape, cap the size
        d = [d[i] for i in np.linspace(0, len(d) - 1, MAX_POINTS).round().astype(int)]
    p = np.array([[q["x"] * 10.0, q["y"] * 3.0] for q in d], dtype=np.float32)
    t = np.array([q["t"] for q in d], dtype=np.float64)
    return p, np.clip(t - t[0], 0, 65535)


def word_key(w: str) -> str:
    return w.lower().strip(".,?!;:\"'()")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    words, offsets, pts, times, source = [], [0], [], [], []
    for si, name in enumerate(SOURCES):
        n = 0
        for r in records(name):
            k = word_key(r["word"])
            if not k.replace("'", "").isalpha() or not k.isascii():
                continue
            p, t = path_of(r)
            words.append(k)
            pts.append(p)
            times.append(t)
            offsets.append(offsets[-1] + len(p))
            source.append(si)
            n += 1
        print(f"{name}: {n} swipes", flush=True)
    np.savez(OUT / "swipes_v2.npz", words=np.array(words), offsets=np.array(offsets, dtype=np.int64),
             points=np.concatenate(pts).astype(np.float16), times=np.concatenate(times).astype(np.uint16),
             source=np.array(source, dtype=np.int8), sources=np.array(SOURCES))
    print(f"swipes_v2.npz: {len(words)} swipes of {len(set(words))} distinct words", flush=True)

    groups = defaultdict(dict)
    for r in records("test.jsonl"):
        p, t = path_of(r)
        groups[(r["session"], r["sentence"])][r["word_idx"]] = np.concatenate([p, t[:, None]], axis=1)
    n = 0
    with gzip.open(OUT / "sentences_test_t.jsonl.gz", "wt") as f:
        for (_, sent), paths in groups.items():
            k = len(sent.split())
            if sorted(paths) == list(range(k)):
                f.write(json.dumps({"t": sent, "swipes": [paths[i].round(3).tolist() for i in range(k)]}) + "\n")
                n += 1
    print(f"sentences_test_t: {n} fully swiped sentences", flush=True)


if __name__ == "__main__":
    main()
