"""Score a decoder on simulated tapping (kb/textsim.py): a second test set, to tune settings on.

The user's sends are too few to tune on, and they are the real test. Simulated typists give as many tapped
messages as needed, with known text: sloppy taps, offsets, left-out and swapped letters, careful rare words,
and deliberate shorthand. Swipes are left out: the simulator's swipes are the reader's training swipes.

  uv run python scripts/eval_sim.py new [--n 200] [--set KEY=VALUE ...]
  uv run python scripts/eval_sim.py live
Sets: "taps" (exact typing) and "shorthand" (abbreviated typing, decoded with shorthand on).
"""

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kb import textsim, yardstick  # noqa: E402


def cases(n: int, seed: int = 7) -> list[dict]:
    textsim.P_PARTIAL = 0.0  # whole messages only: the decoders finish the last word
    rng = np.random.default_rng(seed)
    msgs = []
    for name in ("valid.jsonl.gz", "casual_valid.jsonl.gz"):
        with gzip.open(ROOT / "data" / "corpus" / name, "rt") as f:
            msgs += [json.loads(line) for _, line in zip(range(4000), f)]
    out = []
    for k in range(2 * n):
        shorthand = k >= n
        msg = msgs[int(rng.integers(len(msgs)))]
        typist = textsim.Typist(rng)
        typist.p_swipe = 0.0
        events, target = textsim.simulate(msg["t"], rng, shorthand, typist)
        if not events or not target:
            continue
        out.append({"set": "sim shorthand" if shorthand else "sim taps", "events": events, "context": [],
                    "shorthand": shorthand, "ref": target})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("decoder", choices=["live", "new"])
    ap.add_argument("--n", type=int, default=200, help="messages per set")
    ap.add_argument("--judge", type=Path, default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--only", choices=["taps", "shorthand"], default=None)
    a = ap.parse_args()
    cs = [c for c in cases(a.n) if a.only is None or c["set"].endswith(a.only)]
    if a.decoder == "live":
        from kb.local import LocalDecoder

        dec = LocalDecoder(ROOT / "models" / "touch-style-s10000")
    else:
        from kb.decoder import Decoder

        dec = Decoder(judge=a.judge, **{k: json.loads(v) for k, v in (kv.split("=", 1) for kv in a.set)})
    rows, t0 = [], time.time()
    for c in cs:
        out = dec.decode(c["events"], c["context"], c["shorthand"])
        rows.append({"set": c["set"], "ref": c["ref"], "hyp": out["text"], "ms": out["ms"]})
    print(yardstick.report(rows))
    print(f"{(time.time() - t0) / len(rows) * 1000:.0f} ms per message")
    wrong = [r for r in rows if yardstick.norm(r["hyp"]) != yardstick.norm(r["ref"])]
    for r in wrong[: a.show]:
        print(f"  [{r['set']}]\n    ref {r['ref']!r}\n    hyp {r['hyp']!r}")


if __name__ == "__main__":
    main()
