"""Parity cases for the Swift tap model (ios/Decoder, TapModel.swift): taps from the phone's logged messages, read by
kb/taps.py's TapModel with a typist's offsets and spread.

  uv run python scripts/dump_tapmodel_cases.py data/phone/tapmodel-cases-sends.json [--cases 2000]

One model per file ("model"), and per case the tap's place and layer, and what Python gives: read() for a tap on the
letters, keys() and the nearest key for any layer. The taps are the user's, so the name must contain "sends".
"""

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from replay_typing import messages  # noqa: E402

from kb.layout import get_layer  # noqa: E402
from kb.taps import TapModel  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--cases", type=int, default=2000)
    a = ap.parse_args()
    if "sends" not in a.out.name:
        sys.exit("the cases come from the user's typing: the name must contain 'sends'")
    model = dict(sx=0.29, sy=0.34, wild=0.04, wide=3.0, dx=0.07, dy=[0.11, 0.16, 0.2, 0.05])
    tm = TapModel(**model)
    taps = [(e["pts"][0][0], e["pts"][0][1], e.get("layer", "abc")) for m in messages([]) for e in m[-1]["events"]
            if e["type"] == "tap"]
    random.Random(0).shuffle(taps)
    cases = []
    for x, y, la in taps[: a.cases]:
        layer = get_layer(la)
        c = {"x": x, "y": y, "layer": la, "nearest": layer.nearest(x, y), "keys": [[k, v] for k, v in tm.keys(layer, x, y)]}
        if la == "abc":
            r = tm.read(x, y)
            c["read"] = {"L": [float(v) for v in r["L"]], "space": r[" "], "comma": r[","], "period": r["."],
                         "key": r["key"], "key_lp": r["key_lp"]}
        cases.append(c)
    a.out.write_text(json.dumps({"model": model, "cases": cases}))
    print(f"{a.out}: {len(cases)} of {len(taps)} taps; layers {sorted({c['layer'] for c in cases})}")


if __name__ == "__main__":
    main()
