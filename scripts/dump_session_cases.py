"""Parity cases for the Swift lattice in a typing session (ios/Decoder, LatticeBuilder.session): the phone's logged
messages, request by request, with a digest of the pruned lattice that kb/decoder.py builds for each request
(_lattice_for with its kept fit, then prune), and Python's time for it.

  uv run python scripts/dump_session_cases.py data/phone/session-cases-sends.json [--messages 80]

A request holds its live touches and "final". Each swipe carries "sw", an index into the message's "swipes": the
reader's candidates. The digest is the md5 of the sorted arcs as "start|end|kind|texts|src|evidence to 0.01". The
cases are the user's typing, so the name must contain "sends".
"""

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from replay_typing import messages  # noqa: E402

from kb.decoder import DEFAULTS, Decoder  # noqa: E402
from kb.layout import get_layer  # noqa: E402
from kb.reader import SwipeReader  # noqa: E402
from kb.taps import TapMatcher, TapModel  # noqa: E402


def digest(arcs) -> tuple[str, int]:
    rows = sorted(f"{i}|{a.end}|{a.kind}|{'/'.join(a.texts)}|{a.src}|{a.ev:.2f}" for i, row in enumerate(arcs) for a in row)
    return hashlib.md5("\n".join(rows).encode()).hexdigest(), len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--messages", type=int, default=80)
    a = ap.parse_args()
    if "sends" not in a.out.name:
        sys.exit("the cases come from the user's typing: the name must contain 'sends'")
    dec = object.__new__(Decoder)  # the lattice needs no judge
    dec.cfg, dec.fits = dict(DEFAULTS), {}
    dec.reader = SwipeReader(None)
    dec.lex = dec.reader.lex
    dec.matcher = TapMatcher(dec.lex)
    dec.taps = TapModel()
    dec.abc = get_layer("abc")
    msgs = list(messages([]))
    random.Random(1).shuffle(msgs)
    out = []
    for k, m in enumerate(msgs[: a.messages]):
        swipes, ids, reqs = [], {}, []
        for r in m:
            live = []
            for e in r["events"]:
                if e.get("deleted"):
                    continue
                e = dict(e)
                if e["type"] == "swipe":
                    key = json.dumps(e["pts"])
                    if key not in ids:
                        cands, spelled = dec.reader.candidates(e["pts"], top=dec.cfg["top_swipe"])
                        ids[key] = len(swipes)
                        swipes.append({"cands": [[w, float(v)] for w, v in cands], "spelled": spelled})
                    e["sw"] = ids[key]
                live.append(e)
            if not live:
                continue
            t0 = time.perf_counter()
            arcs = dec.prune(dec._lattice_for(live, False, f"s{k}", bool(r.get("final"))))
            ms = 1000 * (time.perf_counter() - t0)
            h, n = digest(arcs)
            reqs.append({"events": live, "final": bool(r.get("final")), "hash": h, "n": n, "ms": ms})
        out.append({"requests": reqs, "swipes": swipes})
    a.out.write_text(json.dumps(out))
    print(f"{a.out}: {len(out)} messages, {sum(len(m['requests']) for m in out)} requests, {a.out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
