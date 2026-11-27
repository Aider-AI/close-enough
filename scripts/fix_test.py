"""An offline test of the retype fix (kb/fix.py) on the phone's log (exploratory).

A pair is a message M that ended because the cursor moved, and the next message N, typed within 300 s where the
cursor landed inside M. N's touches stand for the retype. The truth is the word of M that follows the cursor: the
log does not say which word the user deleted, so this is assumed. A fix pair has the cursor at a word's start and a
retype of 3 words or fewer; the other pairs look like inserts or edits inside a word.

Every span is decoded with the judge once. The method (kb/fix.py) takes the first span by the cheap score; the
script counts how often it holds the truth word. For comparison, a sweep lets the judge choose: for each number of
spans decoded (by the cheap score) and each cost per word that a span's length differs from the retype's word
count, the span with the best judge score. The message after the method's fix is decoded again, and its text is
compared with the fix's text. "outside_changed" counts the fixes whose text changes a word outside the span.

With --anchor before (or after), each fix pair's retype also gets an anchor: the user's own touches of the
message word before (after) the truth, moved in time to just before (after) the retype. The log has no retypes
with anchors, so this stands for one; a new retype of the anchor word would differ. Only the fix pairs with a
one-word retype run: with more words, the word after the cursor may be one that the user replaced. Only the first
span is decoded. "right" means the span is the truth word alone. "text_right" means the fix's text is the
decode's words with the truth word replaced by the retype's logged text (compared as norm_text gives them). A pair
is "moot" when the decode already reads the retype's text at the truth: the decoder has changed since the user
typed it. The counts leave the moot pairs out. "doubled" counts the fixes with a word twice in a row that the
message did not have. --no-anchors runs kb/fix.py without anchors.

Run: uv run python scripts/fix_test.py [--judge data/models/smollm2-135m-q8] [--max N] [--no-hold]
     [--anchor before|after] [--no-anchors]
It writes results/fix/<UTC>-fix-test.json and prints one line per pair.
"""

import argparse
import copy
import glob
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kb import fix  # noqa: E402
from kb.decoder import Decoder  # noqa: E402
from kb.layout import get_layer  # noqa: E402

def pairs() -> list[dict]:
    recs = []
    for f in sorted(glob.glob(str(ROOT / "data/log/2026-*.jsonl"))):
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("source") == "ios" and r.get("kind") in ("send", "end"):
                recs.append(r)
    recs.sort(key=lambda r: r["ts"])
    out = []
    for m, nx in zip(recs, recs[1:]):
        if m.get("end") not in ("moved", "cursor") or nx["ts"] - m["ts"] > 300:
            continue
        mb, nb = m.get("before") or "", nx.get("before") or ""
        full = mb + (" " if mb and not mb[-1].isspace() else "") + m["final"]
        if not nb:
            continue
        k = min(len(nb), 12)
        p = full.rfind(nb[-k:])
        start = len(full) - len(m["final"])
        if p < 0 or not start <= p + k < len(full):
            continue
        rel = p + k - start  # the cursor, as an offset in M's final text
        # `at_start`: the cursor stands at the start of a word. Elsewhere the new typing is taken as an insert
        # or a part of a word, not a retype of a word.
        at_start = rel == 0 or m["final"][rel - 1].isspace()
        out.append({"m": m, "n": nx, "rel": rel, "at_start": at_start,
                    "word": len(m["final"][:rel].split()) - (0 if at_start else 1)})
    return out


def is_space(e: dict) -> bool:
    return e["type"] == "tap" and get_layer(e.get("layer", "abc")).nearest(*e["pts"][0][:2]) == " "


def outside_same(words: list[str], span: dict) -> bool:
    """The fix's text keeps the decode's words before and after the span (compared as norm_text gives them)."""
    got = fix.norm_text(span["text"])
    pre, post = fix.norm_text(" ".join(words[:span["k"]])), fix.norm_text(" ".join(words[span["k2"]:]))
    return got.startswith(pre) and got.endswith(post)


def pick(spans: list[dict], drop: float, top: int | None):
    """The best span when `top` spans by the cheap score are decoded, with the drop cost per word that the span's
    length differs from the retype's middle word count."""
    pool = sorted(spans, key=lambda s: -s["pre"])
    pool = [s for s in (pool[:top] if top else pool) if s["raw"] is not None]
    return max(pool, key=lambda s: s["raw"] - drop * abs(s["L"] - s["m"]), default=None)


def doubled(text: str, words: list[str]) -> bool:
    """`text` has a word twice in a row more often than the message's words."""
    def n(ws):
        return sum(x == y for x, y in zip(ws, ws[1:]))
    return n(fix.norm_text(text).split()) > n(fix.norm_text(" ".join(words)).split())


def with_anchor(live: list[dict], rt: list[dict], ws: list[dict], t: int, side: str) -> list[dict] | None:
    """The retype with the user's own touches of message word t - 1 (side "before") or t + 1 ("after"), moved in
    time to 300 ms before (after) the retype. "before" takes the word with its punctuation and the space tap after
    it; "after" takes the space tap before the word, and the word. None: there is no such word."""
    j = t - 1 if side == "before" else t + 1
    if not 0 <= j < len(ws) or ws[j]["a"] is None or ws[t]["a"] is None:
        return None
    if side == "before":
        i = ws[j]["b"]
        while i < ws[t]["a"] and not is_space(live[i]):
            i += 1
        add = copy.deepcopy(live[ws[j]["a"]:min(i + 1, ws[t]["a"])])
        d = add[-1]["pts"][-1][2] - (rt[0]["pts"][0][2] - 300)
    else:
        i = ws[j]["a"] - 1
        while i > ws[t]["b"] and not is_space(live[i]):
            i -= 1
        add = copy.deepcopy(live[max(i, ws[t]["b"]):ws[j]["b"]])
        d = add[0]["pts"][0][2] - (rt[-1]["pts"][-1][2] + 300)
    for e in add:
        for q in e["pts"]:
            q[2] -= d
        if e.get("t") is not None:
            e["t"] -= d
    return add + rt if side == "before" else rt + add


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", type=Path, default=ROOT / "data/models/smollm2-135m-q8")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--no-hold", dest="hold", action="store_false", help="let the fix change the words outside the span")
    ap.add_argument("--anchor", choices=("before", "after"), help="add the word before (after) the truth to the retype")
    ap.add_argument("--no-anchors", dest="anchors", action="store_false", help="no anchor alignment in kb/fix.py")
    args = ap.parse_args()
    if args.anchor:
        return anchor_main(args)
    ps = pairs()[: args.max or None]
    dec = Decoder(judge=args.judge)
    t0, rows = time.time(), []
    for n, pr in enumerate(ps):
        m, nx = pr["m"], pr["n"]
        live = [e for e in m["events"] if not e.get("deleted")]
        rt = [e for e in nx["events"] if not e.get("deleted")]
        while rt and is_space(rt[0]):
            rt = rt[1:]
        while rt and is_space(rt[-1]):
            rt = rt[:-1]
        if not rt or not live:
            continue
        before = m.get("before") or ""
        got = fix.candidates(dec, live, rt, before, top=None, session=f"fix-{n}", hold=args.hold,
                             anchor=fix.ANCHOR if args.anchors else None)
        spans = got["spans"]
        for sp in spans:
            sp["raw"] = sp.pop("score")
        truth = pr["word"]
        same = got["words"] == m["final"].split()
        chosen = spans[0] if spans and spans[0]["raw"] is not None else None  # kb/fix.py's order
        commit = None
        if chosen is not None:  # the message after the fix, decoded again as the keyboard will
            out = dec.decode(chosen["events"], [], False, None, True, before)
            commit = {"text": out["text"], "same": fix.norm_text(out["text"]) == fix.norm_text(chosen["text"])}
        row = {"ts": m["ts"], "final": m["final"], "redecode": got["text"], "redecode_same": same, "truth": truth,
               "truth_word": m["final"].split()[truth] if truth < len(m["final"].split()) else None,
               "at_start": pr["at_start"], "retype_words": len(nx["final"].split()), "nr": got["nr"],
               "retype_final": nx["final"], "retype_literal": nx.get("literal"),
               "spans": [{k: v for k, v in sp.items() if k != "events"} for sp in spans],
               "chosen": None if chosen is None else {k: v for k, v in chosen.items() if k != "events"}, "commit": commit,
               "outside_same": None if chosen is None else outside_same(got["words"], chosen)}
        rows.append(row)
        eta = time.strftime("%H:%M", time.localtime(time.time() + (time.time() - t0) / (n + 1) * (len(ps) - n - 1)))
        ok = chosen is not None and chosen["k"] <= truth < chosen["k2"]
        print(f"[{n + 1}/{len(ps)} eta {eta}] {row['truth_word']!r} -> {nx['final']!r} | fix pair "
              f"{pr['at_start'] and row['retype_words'] <= 3} | right {ok} | {(chosen or {}).get('text', '')[:90]!r}"
              f" | commit same {commit and commit['same']}", flush=True)

    fixes = [r for r in rows if r["at_start"] and r["retype_words"] <= 3]
    sweep = {}
    for drop in (0.0, 2.0, 4.0, 6.0, 10.0, 1e9):
        for top in (1, 2, 3, 4, 6, None):
            right = sum(1 for r in fixes if (c := pick(r["spans"], drop, top)) and c["k"] <= r["truth"] < c["k2"])
            sweep[f"drop {drop:g}, top {top}"] = right
    pre_recall = {t: sum(1 for r in fixes if any(s["k"] <= r["truth"] < s["k2"] for s in
                                                    sorted(r["spans"], key=lambda s: -s["pre"])[:t])) for t in (1, 2, 3, 4, 6)}
    commits = [r["commit"]["same"] for r in fixes if r["commit"]]
    first = sum(1 for r in fixes if r["chosen"] and r["chosen"]["k"] <= r["truth"] < r["chosen"]["k2"])
    outside = sum(1 for r in fixes if r["outside_same"] is False)
    summary = {"pairs": len(rows), "fix_pairs": len(fixes), "right_first_span": first,
               "right_by_judge_with_drop_and_top": sweep,
               "truth_in_top_by_cheap_score": pre_recall, "commit_same": f"{sum(commits)} of {len(commits)}",
               "outside_changed": f"{outside} of {len(fixes)}"}
    save(args, summary, rows)


def save(args, summary: dict, rows: list[dict]) -> None:
    print(json.dumps(summary, indent=1))
    out = ROOT / "results" / "fix"
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    commit_id = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True,
                                text=True).stdout.strip())
    (out / f"{stamp}-fix-test.json").write_text(json.dumps(
        {"commit": commit_id, "dirty": dirty, "argv": sys.argv, "judge": str(args.judge),
         "settings": {"FLOOR": fix.FLOOR, "PEN": fix.PEN, "TOP": fix.TOP, "JOIN_MS": fix.JOIN_MS, "hold": args.hold,
                      "ANCHOR": fix.ANCHOR if args.anchors else None, "anchor": args.anchor},
         "summary": summary, "rows": rows}, indent=1, ensure_ascii=False))
    print("wrote", out / f"{stamp}-fix-test.json")


def anchor_main(args) -> None:
    """The fix pairs, each fixed with the plain retype and with the anchored one; the first span only."""
    ps = [pr for pr in pairs() if pr["at_start"] and len(pr["n"]["final"].split()) == 1][: args.max or None]
    dec = Decoder(judge=args.judge)
    anchor = fix.ANCHOR if args.anchors else None
    t0, rows = time.time(), []
    for n, pr in enumerate(ps):
        m, nx = pr["m"], pr["n"]
        live = [e for e in m["events"] if not e.get("deleted")]
        rt = [e for e in nx["events"] if not e.get("deleted")]
        while rt and is_space(rt[0]):
            rt = rt[1:]
        while rt and is_space(rt[-1]):
            rt = rt[:-1]
        if not rt or not live:
            continue
        before, truth = m.get("before") or "", pr["word"]
        best, _ = fix.run(dec, live, before, session=f"fix-{n}")
        ws = fix.words(best)
        # The truth's index holds in the decode's words only when the decode has as many words as the logged text.
        art = with_anchor(live, rt, ws, truth, args.anchor) if len(ws) == len(m["final"].split()) else None
        words = [w["text"] for w in ws]
        want = fix.norm_text(" ".join(words[:truth] + [nx["final"]] + words[truth + 1:]))
        row = {"ts": m["ts"], "final": m["final"], "truth": truth, "truth_word": m["final"].split()[truth],
               "retype_final": nx["final"], "anchored": art is not None, "words": words,
               "moot": len(words) > truth and fix.norm_text(words[truth]) == fix.norm_text(nx["final"])}
        for name, r in (("plain", rt), ("anchor", art)):
            if r is None:
                continue
            got = fix.candidates(dec, live, r, before, top=1, session=f"fix-{n}", hold=args.hold, anchor=anchor)
            s = got["spans"][0] if got["spans"] and got["spans"][0]["text"] is not None else None
            row[name] = None if s is None else {
                **{k: v for k, v in s.items() if k != "events"}, "nr": got["nr"],
                "right": s["k"] == truth and s["k2"] == truth + 1, "outside_same": outside_same(got["words"], s),
                "doubled": doubled(s["text"], got["words"]), "text_right": fix.norm_text(s["text"]) == want,
                "commit_same": fix.norm_text(dec.decode(s["events"], [], False, None, True, before)["text"])
                == fix.norm_text(s["text"])}
        rows.append(row)
        eta = time.strftime("%H:%M", time.localtime(time.time() + (time.time() - t0) / (n + 1) * (len(ps) - n - 1)))
        a, p = row.get("anchor") or {}, row.get("plain") or {}
        print(f"[{n + 1}/{len(ps)} eta {eta}] {row['truth_word']!r} -> {nx['final']!r} | moot {row['moot']} | plain "
              f"{p.get('text_right')} {p.get('text', '')[:60]!r} | anchor {a.get('text_right')} p{a.get('p')} q{a.get('q')} "
              f"{a.get('text', '')[:60]!r}", flush=True)

    def count(name, key, rs):
        return sum(1 for r in rs if (r.get(name) or {}).get(key) is True)

    def bad(name, key, rs):
        return sum(1 for r in rs if r.get(name) and r[name][key] is False)

    an = [r for r in rows if r["anchored"] and not r["moot"]]
    summary = {"one_word_fix_pairs": len(rows), "with_anchor_word": sum(r["anchored"] for r in rows),
               "moot": sum(1 for r in rows if r["anchored"] and r["moot"]), "counted": len(an)}
    for name in ("plain", "anchor"):
        summary[name] = {"right_first_span": count(name, "right", an), "text_right": count(name, "text_right", an),
                         "outside_changed": bad(name, "outside_same", an), "doubled": count(name, "doubled", an),
                         "commit_same": count(name, "commit_same", an)}
    summary["anchor"]["anchor_used"] = sum(1 for r in an if r.get("anchor") and r["anchor"]["p"] + r["anchor"]["q"] > 0)
    save(args, summary, rows)


if __name__ == "__main__":
    main()
