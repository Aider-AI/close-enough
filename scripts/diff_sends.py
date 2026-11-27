"""Compare two runs of scripts/eval_real.py case by case: what did a change do?

  uv run python scripts/diff_sends.py results/STAGE/A-sends.json results/STAGE/B-sends.json [--show 30]

A is the run before the change, B the run after. Both must hold the same cases in the same order. With --common,
only the cases that both hold are compared: the user's new phone sends can land between the two runs.
- Scored sets (the scored sends, FUTO): the word errors of A and B, the cases that got better and worse, and the
  change in errors with its standard error, from a resampling over messages.
- The phone's sends with no label (kb/yardstick.PHONE): how many decodes changed in words, and how many moved to
  or away from the text that the user sent. That text is an earlier decode, so this is not an error count.
Words only (yardstick.norm). The count of cases whose text changed in any way is given too.
--score-phone scores the phone sends against the sent text, as if it were what the user meant. This assumes that the
typist fixes almost every mistake before the send. A typo that was sent unfixed then counts a fix of it as an error.
--since DAY and --until DAY (Pacific, YYYY-MM-DD, both included) keep only the sends of those days, and all of FUTO:
a model trained on some days' sends is judged on the others (scripts/finetune_judge.py).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kb import yardstick  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--show", type=int, default=30, help="list this many changed cases per group")
    ap.add_argument("--common", action="store_true", help="compare only the cases that both runs hold")
    ap.add_argument("--since", default=None, help="the first day of sends to keep (Pacific)")
    ap.add_argument("--until", default=None, help="the last day of sends to keep (Pacific)")
    ap.add_argument("--score-phone", action="store_true", help="score the phone sends against the text that was "
                    "sent, as if it were what the user meant")
    args = ap.parse_args()
    A, B = json.loads(args.a.read_text()), json.loads(args.b.read_text())
    def key(x):  # a case is one send: two sends can have the same text
        return x["set"], x.get("ts"), x["ref"]

    if args.common:
        ka, kb = {key(x) for x in A}, {key(x) for x in B}
        n = len(A), len(B)
        A, B = [x for x in A if key(x) in kb], [x for x in B if key(x) in ka]
        print(f"--common: {len(A)} cases kept, of {n[0]} in A and {n[1]} in B")
    if args.since or args.until:
        import datetime
        import zoneinfo

        pt, lo, hi = zoneinfo.ZoneInfo("America/Los_Angeles"), args.since or "0", args.until or "9"

        def keep(x):
            return not x.get("ts") or lo <= datetime.datetime.fromtimestamp(float(x["ts"]), pt).strftime("%Y-%m-%d") <= hi

        A, B = [x for x in A if keep(x)], [x for x in B if keep(x)]
        print(f"--since {lo} --until {hi}: {len(A)} cases kept")
    if len(A) != len(B) or any(key(x) != key(y) for x, y in zip(A, B)):
        sys.exit("the two runs do not hold the same cases (the sends or the labels changed between them)")
    groups: dict[str, list] = {}
    for x, y in zip(A, B):
        name = x["set"] if x["set"] == yardstick.PHONE or not x["set"].startswith("sends") else "sends, scored"
        if args.score_phone and name == yardstick.PHONE:
            name = "phone, scored by the sent text"
        groups.setdefault(name, []).append((x["ref"], x["hyp"], y["hyp"]))
    n = yardstick.norm
    for name, cases in groups.items():
        err = np.array([[yardstick.word_errors(n(h), n(ref))[0] for h in (ha, hb)] for ref, ha, hb in cases])
        words = sum(len(n(ref).split()) for ref, _, _ in cases)
        changed = [k for k, (_, ha, hb) in enumerate(cases) if n(ha) != n(hb)]
        any_change = sum(ha != hb for _, ha, hb in cases)
        better, worse = int((err[:, 1] < err[:, 0]).sum()), int((err[:, 1] > err[:, 0]).sum())
        print(f"\n{name}: {len(cases)} cases, {words} words")
        if name == yardstick.PHONE:
            print(f"  {len(changed)} decodes change in words ({any_change} in any way): {better} move to the sent text, "
                  f"{worse} move away from it")
        else:
            d = err[:, 1] - err[:, 0]
            pick = np.random.default_rng(0).integers(0, len(d), (2000, len(d)))
            print(f"  word errors {err[:, 0].sum()} -> {err[:, 1].sum()} ({err[:, 0].sum() / words:.1%} -> "
                  f"{err[:, 1].sum() / words:.1%}); change {d.sum():+d} ± {d[pick].sum(1).std():.1f}")
            print(f"  {better} cases better, {worse} worse; {len(changed)} change in words ({any_change} in any way)")
        for k in changed[: args.show]:
            ref, ha, hb = cases[k]
            print(f"  [{err[k, 0]} -> {err[k, 1]}]\n    ref {ref!r}\n    A   {ha!r}\n    B   {hb!r}")


if __name__ == "__main__":
    main()
