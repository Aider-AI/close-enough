"""Time live typing with the reader + judge decoder (kb/decoder.py).

Each of the user's sends is decoded touch by touch with a session (a rough decode after each touch), then once
exactly at the end. It prints the time per touch, by touch type, and the judge passes per touch.

  uv run python scripts/time_live.py [--n 20] [--cpu] [--threads 8] [--judge data/models/NAME] [--set KEY=VALUE]
--cpu runs the reader and the judge on the CPU, as a stand-in for a machine with no GPU.
"""

import argparse
import functools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

import kb.decoder  # noqa: E402
from kb import judge, reader, yardstick  # noqa: E402


def q(xs: list, p: float):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="sends to type")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--judge", type=Path, default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="a decoder setting to override")
    a = ap.parse_args()
    if a.cpu:
        torch.set_num_threads(a.threads)
        cpu = torch.device("cpu")
        kb.decoder.Judge = functools.partial(judge.Judge, device=cpu)
        kb.decoder.SwipeReader = functools.partial(reader.SwipeReader, device=cpu)
    dec = kb.decoder.Decoder(judge=a.judge, **{k: json.loads(v) for k, v in (kv.split("=", 1) for kv in a.set)})
    cases = yardstick.sends()[: a.n]
    dec.decode(cases[0]["events"], [], True)  # warm up
    rows, exact = [], []
    for i, c in enumerate(cases):
        live = [e for e in c["events"] if not e.get("deleted")]
        for k in range(1, len(live) + 1):
            out = dec.decode(live[:k], c["context"], c["shorthand"], session=f"s{i}", final=False)
            rows.append((out["ms"], out["passes"], live[k - 1]["type"]))
        exact.append(dec.decode(live, c["context"], c["shorthand"], session=f"s{i}", final=True)["ms"])
    ms = [r[0] for r in rows]
    where = f"the CPU ({a.threads} threads)" if a.cpu else "the GPU"
    print(f"{dec.name} on {where}, {len(cases)} sends, {len(rows)} touches")
    print(f"  per touch: p50 {q(ms, .5)} ms, p90 {q(ms, .9)} ms, max {max(ms)} ms; "
          f"{sum(r[1] for r in rows) / len(rows):.1f} judge passes per touch")
    for kind in ("tap", "swipe"):
        t = [r[0] for r in rows if r[2] == kind]
        if t:
            print(f"  {kind}s: {len(t)}, p50 {q(t, .5)} ms, p90 {q(t, .9)} ms, over 150 ms: {sum(x > 150 for x in t)}")
    print(f"  exact decode at the end of a message: p50 {q(exact, .5)} ms, max {max(exact)} ms")


if __name__ == "__main__":
    main()
