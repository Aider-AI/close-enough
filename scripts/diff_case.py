"""Compare two saved send runs (scripts/eval_real.py --out) in case only. The yardstick ignores case; this does not.

For the scored sends, it counts word errors with case: punctuation is dropped as in kb/yardstick.norm, but case
stays ("LA" and "La" differ). Then it lists each word whose case changed between the runs, and says which run's form
the reference has. For the phone sends, the reference is the text that was sent: the user often left the old
decoder's case as it was (a lower-case "iphone"), so there a change toward the standard form can count as "away".

  uv run python scripts/diff_case.py A-sends.json B-sends.json
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kb import yardstick  # noqa: E402


def cased(s: str) -> str:
    """Words only, as kb/yardstick.norm, but with case."""
    return " ".join(re.sub(r"[^A-Za-z0-9 ]", "", s.replace("-", " ")).split())


def errors(hyp: str, ref: str) -> int:
    """Word edit distance with case (yardstick.word_errors lower-cases both sides)."""
    h, r = hyp.split(), ref.split()
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
    return d[len(h)]


def main():
    A, B = (json.loads(Path(p).read_text()) for p in sys.argv[1:3])
    key = lambda x: (x["set"], x.get("ts"), x["ref"])  # noqa: E731
    in_b = {key(x): x for x in B}
    pairs = [(a, in_b[key(a)]) for a in A if key(a) in in_b and a["set"] in ("sends, tap-heavy", "sends, swipe-heavy",
                                                                              yardstick.PHONE)]
    scored = [(a, b) for a, b in pairs if a["set"] != yardstick.PHONE]
    words = sum(len(cased(a["ref"]).split()) for a, _ in scored)
    err = np.array([[errors(cased(x["hyp"]), cased(x["ref"])) for x in (a, b)] for a, b in scored])
    ea, eb = err.sum(0)
    d = err[:, 1] - err[:, 0]
    pick = np.random.default_rng(0).integers(0, len(d), (2000, len(d)))  # resampled over sends, as diff_sends
    print(f"scored sends: {len(scored)} cases, {words} words; word errors with case {ea} -> {eb} "
          f"({ea / words:.1%} -> {eb / words:.1%}); change {d.sum():+d} ± {d[pick].sum(1).std():.1f}")
    for name, group in (("scored", scored), ("phone", [p for p in pairs if p[0]["set"] == yardstick.PHONE])):
        toward = away = 0
        for a, b in group:
            if a["hyp"] == b["hyp"] or yardstick.norm(a["hyp"]) != yardstick.norm(b["hyp"]):
                continue  # the same text, or a change in words (scripts/diff_sends.py lists those)
            ref = set(cased(a["ref"]).split())
            for x, y in zip(cased(a["hyp"]).split(), cased(b["hyp"]).split()):
                if x != y:
                    side = "B" if y in ref and x not in ref else "A" if x in ref and y not in ref else "neither"
                    toward += side == "B"
                    away += side == "A"
                    print(f"  {name}: {x!r} -> {y!r}, the reference has {side}: {a['ref'][:70]!r}")
        print(f"{name}: case changes toward the reference {toward}, away from it {away}")


if __name__ == "__main__":
    main()
