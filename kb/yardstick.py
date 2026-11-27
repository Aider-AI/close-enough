"""The yardstick: the real typing that every change is judged on.

- The user's sent messages (data/log). `data/log/labels.json` corrects or drops the sends whose final text is
  wrong (a wrong decode that was sent unfixed): {"<ts>": "text" | null}.
  - A send with a label, or one whose "source" is not "ios", is scored: its text is what the user wanted.
  - A send from the phone with no label is not scored. Its final text is the decoder's own output of that day, so
    it would count as right by construction. Its set is PHONE. It shows what a change does to a text that the user
    accepted (scripts/diff_sends.py), and it gives no error rate.
- FUTO's real swiped sentences (data/futo): one swipe per word, by many people.

Scores are word error rates. "Words only" ignores case, punctuation and apostrophes. It is the fair measure:
the references carry whatever punctuation an earlier model happened to write.
"""

import glob
import gzip
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "data" / "log" / "labels.json"
PHONE = "phone, not scored"  # the set of the phone's sends with no label
SWIPE_HEAVY_TAPS = 4  # a send with swipes and at most this many taps counts as swipe-heavy


def word_errors(hyp: str, ref: str) -> tuple[int, int]:
    """(word edit distance, reference words), case-insensitive."""
    h, r = hyp.lower().split(), ref.lower().split()
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
    return d[len(h)], len(r)


def norm(s: str) -> str:
    """Words only: no case, punctuation or apostrophes."""
    return " ".join(re.sub(r"[^a-z0-9 ]", "", s.lower().replace("-", " ")).split())


def _labels() -> dict:
    return json.loads(LABELS.read_text()) if LABELS.exists() else {}


def fold_flags(records) -> dict[str, bool]:
    """The flag on each message id, from the "flag" records of the keyboard's flag button (Debug build).
    A flag record names message ids ("msgs") and whether it puts the flag on or takes it off ("on"). The last one for
    an id wins. ios/App/Learner.swift (load) does the same on the phone."""
    out = {}
    for r in sorted((r for r in records if r.get("kind") == "flag"), key=lambda r: r["ts"]):
        for m in r.get("msgs", []):
            out[m] = bool(r.get("on"))
    return out


def labelled_sends() -> list[tuple[dict, str]]:
    """Each send record in data/log with the text the user wanted: its label, else its final text. A send labelled
    null in labels.json (a wrong text sent unfixed, or a test) is left out. A send that the user flagged in the
    keyboard gets "flagged": True: it was hard to type or came out wrong, and training leaves it out
    (scripts/finetune_judge.py, user_examples). Every reader of the sends uses this."""
    labels = _labels()
    recs = []
    for f in sorted(glob.glob(str(ROOT / "data" / "log" / "*.jsonl"))):
        recs += [r for r in map(json.loads, open(f)) if r["kind"] in ("send", "flag")]
    flags = fold_flags(recs)
    out = []
    for r in recs:
        if r["kind"] != "send":
            continue
        if flags.get(r.get("msg", "")):
            r["flagged"] = True
        ref = labels.get(f"{r['ts']:.3f}", r["final"])
        if ref is not None:
            out.append((r, ref))
    return out


def sends() -> list[dict]:
    """The user's sent messages, with corrected labels; sends with an unusable label are left out. A phone send
    with no label goes in the set PHONE, which is not scored."""
    labels, out = _labels(), []
    for r, ref in labelled_sends():
        live = [e for e in r["events"] if not e.get("deleted")]
        taps = sum(e["type"] != "swipe" for e in live)
        heavy = "swipe" if taps <= SWIPE_HEAVY_TAPS and len(live) > taps else "tap"
        ts = f"{r['ts']:.3f}"
        scored = r.get("source") != "ios" or ts in labels
        out.append({"set": f"sends, {heavy}-heavy" if scored else PHONE, "events": r["events"],
                    "context": r.get("context", []), "before": r.get("before", ""),
                    "shorthand": bool(r.get("shorthand", True)), "ref": ref, "ts": ts})
    return out


def _futo_test():
    path = ROOT / "data" / "futo" / "sentences_test_t.jsonl.gz"  # with timestamps (scripts/build_swipes.py)
    if not path.exists():
        path = ROOT / "data" / "futo" / "sentences_test.jsonl.gz"  # the older build: points only
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            target = re.sub(r"\s+", " ", re.sub(r"[.,?!;:\"()]", "", r["t"])).strip()
            if all(w.replace("'", "").isalpha() for w in target.split()):
                swipes = [[[float(q[0]), float(q[1]), float(q[2]) if len(q) > 2 else 16.0 * i] for i, q in enumerate(p)]
                          for p in r["swipes"]]
                yield target, swipes


def futo(n: int, start: int = 0) -> list[dict]:
    """Sentences start..start+n of FUTO's test split that are plain words, each word one real swipe."""
    out = []
    for k, (target, swipes) in enumerate(_futo_test()):
        if k < start:
            continue
        if len(out) >= n:
            break
        out.append({"set": "FUTO sentences", "events": [{"type": "swipe", "layer": "abc", "pts": p} for p in swipes],
                    "context": [], "shorthand": False, "ref": target})
    return out


def futo_words(n: int, start: int = 0) -> list[tuple[list, str]]:
    """(swipe path, word) for the words of those sentences: the reader's own test."""
    out = []
    for c in futo(n, start):
        for ev, w in zip(c["events"], c["ref"].split()):
            w = re.sub(r"[^a-z']", "", w.lower())
            if w:
                out.append((ev["pts"], w))
    return out


def user_swipes() -> list[tuple[list, str]]:
    """(swipe path, word) for the user's swipes, labelled by aligning each send's touches with its final text.
    A few labels are wrong where the alignment slips (a stray swipe, an edited message)."""
    from .layout import get_layer

    abc = get_layer("abc")

    def edit(a, b):
        d = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            prev, d[0] = d[0], i
            for j, cb in enumerate(b, 1):
                prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
        return d[len(b)]

    def sub(u, w):
        return 0.3 if u[0] == "swipe" else edit(u[1], w) / max(len(u[1]), len(w))

    out = []
    for c in sends():
        units, buf = [], ""  # the message as words: ("swipe", path) or ("tap", letters typed)
        for ev in c["events"]:
            if ev.get("deleted") or ev.get("layer", "abc") != "abc":
                continue
            if ev["type"] == "swipe":
                if buf:
                    units.append(("tap", buf))
                    buf = ""
                units.append(("swipe", ev["pts"]))
            else:
                key = abc.nearest(*ev["pts"][-1][:2])
                if key == " ":
                    if buf:
                        units.append(("tap", buf))
                        buf = ""
                else:
                    buf += key
        if buf:
            units.append(("tap", buf))
        words = [w for w in (re.sub(r"[^a-z']", "", x.lower()) for x in c["ref"].split()) if w]
        n, m = len(units), len(words)
        D = [[0.0] * (m + 1) for _ in range(n + 1)]
        for i in range(n + 1):
            D[i][0] = float(i)
        for j in range(m + 1):
            D[0][j] = float(j)
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + sub(units[i - 1], words[j - 1]))
        i, j = n, m
        while i and j:
            if D[i][j] == D[i - 1][j - 1] + sub(units[i - 1], words[j - 1]):
                if units[i - 1][0] == "swipe":
                    out.append((units[i - 1][1], words[j - 1]))
                i, j = i - 1, j - 1
            elif D[i][j] == D[i - 1][j] + 1:
                i -= 1
            else:
                j -= 1
    return out


def score(pairs: list[tuple[str, str]], resamples: int = 2000) -> dict:
    """pairs of (decoded text, reference) -> word error rates and exact matches. "se" is the standard error of the
    words-only rate, from a resampling over messages (the errors of one message are not independent)."""
    import numpy as np

    raw = [word_errors(h, r) for h, r in pairs]
    words = [word_errors(norm(h), norm(r)) for h, r in pairs]
    w = np.array(words, dtype=float).reshape(-1, 2)
    se = 0.0
    if len(w) > 1:
        pick = np.random.default_rng(0).integers(0, len(w), (resamples, len(w)))
        se = float((w[pick, 0].sum(1) / np.maximum(1, w[pick, 1].sum(1))).std())
    return {"cases": len(pairs), "words": sum(n for _, n in words),
            "raw": sum(e for e, _ in raw) / max(1, sum(n for _, n in raw)),
            "wer": sum(e for e, _ in words) / max(1, sum(n for _, n in words)), "se": se,
            "exact": sum(norm(h) == norm(r) for h, r in pairs)}


def report(rows: list[dict]) -> str:
    """rows: [{"set", "ref", "hyp"}] -> a table, one line per scored set, plus all scored sends together. For the
    set PHONE, one line: how many decodes differ from the text that was sent."""
    groups: dict[str, list] = {}
    for r in rows:
        groups.setdefault(r["set"], []).append((r["hyp"], r["ref"]))
    phone = groups.pop(PHONE, [])
    all_sends = [p for name, ps in groups.items() if name.startswith("sends") for p in ps]
    if all_sends:
        groups = {"sends, scored": all_sends, **groups}
    lines = [f"{'set':22s} {'cases':>5s} {'words':>6s} {'words only':>12s} {'raw':>6s} {'exact':>9s}"]
    for name, ps in groups.items():
        s = score(ps)
        rate = f"{100 * s['wer']:.1f}% ± {100 * s['se']:.1f}"
        lines.append(f"{name:22s} {s['cases']:5d} {s['words']:6d} {rate:>12s} {s['raw']:6.1%} {s['exact']:5d}/{s['cases']}")
    if phone:
        lines.append(f"{PHONE}: {sum(norm(h) != norm(r) for h, r in phone)} of {len(phone)} decodes differ in words "
                     f"from the text that was sent (not an error count)")
    return "\n".join(lines)
