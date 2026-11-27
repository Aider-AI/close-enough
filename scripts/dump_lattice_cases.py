"""Parity cases for the Swift lattice (ios/Decoder, Lattice.swift): the phone's logged messages, with what
kb/decoder.py gives for each: the lattice with the default tap model, the fitted tap model, its lattice, and the
pruned lattice. The reader's candidates for each swipe are in the case, so the Swift side needs no reader yet.

  uv run python scripts/dump_lattice_cases.py data/phone/lattice-cases-sends.json [--cases 150]
  uv run python scripts/dump_lattice_cases.py --case-forms data/phone/case_forms.tsv

The first --cases messages are drawn at random; then up to --spell-cases more that hold a "spell" arc (kb/decoder.py
`spell`), so that the check covers them. An arc is [end, kind, texts, evidence, src, log frequency, costs, prior]. The cases are the user's typing, so the
name must contain "sends". --case-forms writes kb/case_forms.tsv.gz as plain text for the Swift side.
"""

import argparse
import gzip
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from replay_typing import messages  # noqa: E402

from kb.decoder import DEFAULTS, Decoder  # noqa: E402
from kb.layout import get_layer  # noqa: E402
from kb.reader import SwipeReader  # noqa: E402
from kb.taps import TapMatcher, TapModel  # noqa: E402


def arcs_json(arcs):
    return [[[a.end, a.kind, list(a.texts), float(a.ev), a.src, float(a.logf), [float(c) for c in a.costs],
              float(a.prior)] for a in row] for row in arcs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path, nargs="?")
    ap.add_argument("--cases", type=int, default=150)
    ap.add_argument("--spell-cases", type=int, default=10)
    ap.add_argument("--case-forms", type=Path)
    a = ap.parse_args()
    if a.case_forms:
        a.case_forms.write_bytes(gzip.open(ROOT / "kb" / "case_forms.tsv.gz").read())
        print(a.case_forms)
        return
    if "sends" not in a.out.name:
        sys.exit("the cases come from the user's typing: the name must contain 'sends'")
    dec = object.__new__(Decoder)  # the lattice needs no judge
    dec.cfg = dict(DEFAULTS)
    dec.reader = SwipeReader(None)
    dec.lex = dec.reader.lex
    dec.matcher = TapMatcher(dec.lex)
    dec._spell_matcher = None
    dec.taps = TapModel()
    dec.abc = get_layer("abc")
    msgs = [m[-1]["events"] for m in messages([])]
    random.Random(0).shuffle(msgs)
    cases, spell_msgs = [], 0
    for n, events in enumerate(msgs):
        if n >= a.cases and spell_msgs >= a.spell_cases:
            break
        live = [e for e in events if not e.get("deleted")]
        if not live:
            continue
        if n >= a.cases:  # only the messages with a spell arc
            if not any(x.src == "spell" for row in dec.fit_taps(live)[1] for x in row):
                continue
            spell_msgs += 1
        swipes = {}
        for i, e in enumerate(live):
            if e["type"] == "swipe":
                cands, spelled = dec.reader.candidates(e["pts"], top=dec.cfg["top_swipe"])
                swipes[str(i)] = {"cands": [[w, float(v)] for w, v in cands], "spelled": spelled}
        plain = dec.lattice(live)
        tm, fitted = dec.fit_taps(live)
        drift = getattr(tm, "drift", None) or {}
        cases.append({"events": live, "swipes": swipes, "lattice": arcs_json(plain),
                      "fit": {"sx": tm.sx, "sy": tm.sy, "dx": tm.dx, "dy": list(tm.dy),
                              "drift": [[k, v[0], v[1]] for k, v in sorted(drift.items())]},
                      "fit_lattice": arcs_json(fitted), "pruned": arcs_json(dec.prune(fitted))})
    a.out.write_text(json.dumps(cases))
    n = sum(len(c["events"]) for c in cases)
    spell = sum(x[4] == "spell" for c in cases for row in c["fit_lattice"] for x in row)
    print(f"{a.out}: {len(cases)} messages, {n} touches, {sum(len(c['swipes']) for c in cases)} swipes, "
          f"{spell} spell arcs in the fitted lattices")


if __name__ == "__main__":
    main()
