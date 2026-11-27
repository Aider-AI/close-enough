"""Parity cases for the Swift tap matcher (ios/Decoder): runs of taps from the phone's logged messages, read by the
default tap model, with what kb/taps.py's TapMatcher gives for them.

  uv run python scripts/dump_tap_cases.py data/phone/tap-cases-sends.json [--cases 400]

Each case: "L" (T rows of 27 float32 log-probabilities) and "out" ({taps used: [[word, evidence], ...]}). The cases
come from the user's typing, so the file's name must contain "sends" (data/ is git-ignored).
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from replay_typing import messages  # noqa: E402

from kb.taps import MAX_TAPS, TapMatcher, TapModel  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--cases", type=int, default=400)
    a = ap.parse_args()
    if "sends" not in a.out.name:
        sys.exit("the cases come from the user's typing: the name must contain 'sends'")
    tm, matcher, runs = TapModel(), TapMatcher(), []
    for m in messages([]):
        ev = [e for e in m[-1]["events"] if not e.get("deleted")]
        i = 0
        while i < len(ev):
            j = i
            while j < len(ev) and ev[j]["type"] == "tap" and ev[j].get("layer", "abc") == "abc":
                j += 1
            for s in range(i, j):  # a run from each start, as the lattice asks
                runs.append([ev[k]["pts"][0][:2] for k in range(s, min(j, s + MAX_TAPS))])
            i = max(j, i + 1)
    random.Random(0).shuffle(runs)
    cases = []
    for pts in runs[: a.cases]:
        L = np.stack([tm.read(x, y)["L"] for x, y in pts]).astype(np.float32)
        out = matcher._words(L, 16, 0.3)
        cases.append({"L": [[float(v) for v in row] for row in L],
                      "out": {str(k): [[w, e] for w, e in v] for k, v in out.items()}})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(cases))
    print(f"{a.out}: {len(cases)} cases of {len(runs)} runs; taps per case p50 {sorted(len(c['L']) for c in cases)[len(cases) // 2]}")


if __name__ == "__main__":
    main()
