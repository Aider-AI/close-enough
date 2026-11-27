"""Parity cases for the Swift retype fix (ios/Decoder, Fix.swift): the fix pairs of scripts/fix_test.py, with what
kb/fix.py gives for them with the llama.cpp judge.

  uv run python scripts/dump_fix_cases.py --judge data/models/smollm2-135m-q8 data/phone/fix-cases-sends.json [--top 3]
      [--anchor before|after]

{"cases": [{"live", "retype", "swipes", "before", "words", "nr", "text", "spans": [{"k", "k2", "a", "b", "L", "pre",
"score", "raw", "typed", "rs", "re", "p", "q", "m"}]}]}. Each case runs in its own typing session "fix-N": the first
`top` spans are decoded, then `more` spans one by one, as when the user flicks left again. A swipe carries "sw", an
index into "swipes" (the reader's candidates). "typed" lists the kept words of the message after the fix. With
--anchor, the one-word retypes get an anchor word as in fix_test.py --anchor, and the other pairs are left
out. The cases are the user's typing, so the name must contain "sends".
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from fix_test import is_space, pairs, with_anchor  # noqa: E402

from kb import fix  # noqa: E402
from kb.decoder import Decoder  # noqa: E402

KEEP = ("type", "pts", "layer", "shift", "typed", "t")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--judge", type=Path, required=True)
    ap.add_argument("--top", type=int, default=fix.TOP)
    ap.add_argument("--more", type=int, default=2, help="spans decoded on request after the first `top`")
    ap.add_argument("--anchor", choices=("before", "after"), help="add the word before (after) the truth to the retype")
    a = ap.parse_args()
    if "sends" not in a.out.name:
        sys.exit("the cases come from the user's typing: the name must contain 'sends'")
    dec = Decoder(judge=a.judge)
    cases = []
    for pr in pairs():
        live = [{f: e[f] for f in KEEP if f in e} for e in pr["m"]["events"] if not e.get("deleted")]
        rt = [{f: e[f] for f in KEEP if f in e} for e in pr["n"]["events"] if not e.get("deleted")]
        while rt and is_space(rt[0]):
            rt = rt[1:]
        while rt and is_space(rt[-1]):
            rt = rt[:-1]
        if not rt or not live:
            continue
        swipes, sw = [], {}
        for e in live + rt:  # with --anchor, the anchor's touches are copies of these, with their "sw"
            if e["type"] == "swipe":
                key = json.dumps(e["pts"])
                if key not in sw:
                    cands, spelled = dec.reader.candidates(e["pts"], top=dec.cfg["top_swipe"])
                    sw[key] = len(swipes)
                    swipes.append({"cands": [[w, float(v)] for w, v in cands], "spelled": spelled})
                e["sw"] = sw[key]
        before = pr["m"].get("before") or ""
        if a.anchor:
            if not (pr["at_start"] and len(pr["n"]["final"].split()) == 1):
                continue
            ws = fix.words(fix.run(dec, live, before)[0])
            if len(ws) != len(pr["m"]["final"].split()) or not (rt := with_anchor(live, rt, ws, pr["word"], a.anchor)):
                continue
        got = fix.candidates(dec, live, rt, before, top=a.top, session=f"fix-{len(cases)}")
        for i in range(a.top, min(a.top + a.more, len(got["spans"]))):  # as when the user flicks left again
            fix.decode_span(dec, got, i)
        cases.append({"live": live, "retype": rt, "swipes": swipes, "before": before, "words": got["words"],
                      "nr": got["nr"], "text": got["text"],
                      "spans": [{"k": s["k"], "k2": s["k2"], "a": s["a"], "b": s["b"], "L": s["L"], "pre": s["pre"],
                                 "score": s["score"], "raw": s["text"], "rs": s["rs"], "re": s["re"], "p": s["p"],
                                 "q": s["q"], "m": s["m"],
                                 "typed": None if s["events"] is None else [e["typed"] for e in s["events"] if e.get("fixed")]}
                                for s in got["spans"]]})
        print(f"{len(cases)}: {got['spans'][0]['text']!r}", flush=True)
    a.out.write_text(json.dumps({"top": a.top, "more": a.more, "cases": cases}))
    print(f"{a.out}: {len(cases)} cases")


if __name__ == "__main__":
    main()
