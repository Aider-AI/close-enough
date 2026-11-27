"""Replay the phone's typing: every logged decode request of each phone message, in order, through the decoder with
a session, as the keyboard sent them (`final` as logged). It counts how often a new decode changes a word before the
last one, and how often that change is undone later. With --set it compares settings, run one after the other.

  uv run python scripts/replay_typing.py --set hold_words=False --set hold_words=True \
      --out results/hold-words/<UTC timestamp>-sends-replay.json [--limit N] [--days 2026-11-15,...]

The keyboard shows the newest decode in the field. So each pair of decodes in a row is one change of the field.
- A change "reaches back" when it changes a word before the old decode's last word. Words are matched by position,
  so a split or a merge of words counts as a change from there on.
- A change is "undone" when the old word is the word at that position in the message's last decode.
- Pairs where the user deleted touches are left out: those changes are the user's.
- "The sent text": the message's last decode in each setting, if it was an exact decode.
The output holds the user's text, so its name must contain "sends" (git-ignored).
"""
import argparse
import collections
import glob
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def messages(days: list[str]):
    """The logged decodes of each phone message, oldest first. A message ends at a send or an end record, or when
    the touch count falls (a new message in the same session)."""
    cur: dict[str, list] = {}
    files = [f for f in sorted(glob.glob(str(ROOT / "data" / "log" / "*.jsonl"))) if not days or Path(f).stem in days]
    # The Simulator's session: its decodes are tests. Only its sends and ends say "ios-sim".
    sim = {r.get("session") for f in files for r in map(json.loads, open(f)) if r.get("source") == "ios-sim"}
    for f in files:
        for line in open(f):
            r = json.loads(line)
            s = r.get("session") or ""
            if not s.startswith("ios") or s in sim:
                continue
            if r["kind"] in ("send", "end"):
                if cur.get(s):
                    yield cur[s]
                cur[s] = []
                continue
            if r["kind"] != "decode" or "text" not in r:
                continue
            m = cur.setdefault(s, [])
            if m and len(r["events"]) < len(m[-1]["events"]):
                yield m
                m = cur[s] = []
            m.append(r)
    for m in cur.values():
        if m:
            yield m


def live_ids(events):
    return [e["t"] for e in events if not e.get("deleted")]


def norm(w: str) -> str:
    return w.lower().strip(".,!?;:\"'")


def touch_kind(abc, prev_events, events, final) -> str:
    old = set(live_ids(prev_events))
    new = [e for e in events if not e.get("deleted") and e["t"] not in old]
    if not new:
        return "exact decode, no new touch" if final else "no new touch"
    e = new[-1]
    if e["type"] == "swipe":
        return "swipe"
    if e.get("layer", "abc") != "abc":
        return "symbol tap"
    k = abc.nearest(*e["pts"][0][:2])
    return "space tap" if k == " " else "letter tap" if k.isalpha() else "symbol tap"


def changes(msgs, texts, abc):
    """Count the changes of the field, per kind of new touch: [pairs, reach back, undone]."""
    by = collections.defaultdict(lambda: [0, 0, 0])
    examples = []
    for m, ts in zip(msgs, texts):
        last = [norm(w) for w in ts[-1].split()]
        for k in range(1, len(m)):
            a, b = m[k - 1], m[k]
            la, lb = live_ids(a["events"]), live_ids(b["events"])
            if lb[: len(la)] != la:
                continue
            wa, wb = ts[k - 1].split(), ts[k].split()
            if not wa:
                continue
            kind = touch_kind(abc, a["events"], b["events"], b.get("final"))
            by[kind][0] += 1
            i = 0
            while i < len(wa) and i < len(wb) and norm(wa[i]) == norm(wb[i]):
                i += 1
            if i >= len(wa) - 1:
                continue
            by[kind][1] += 1
            undone = i < len(last) and norm(wa[i]) == last[i]
            by[kind][2] += undone
            if len(examples) < 40:
                examples.append((kind, undone, ts[k - 1], ts[k]))
    return dict(by), examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="a decoder setting; each --set is one run (default: one run as served)")
    ap.add_argument("--days", default="", help="log days to replay, comma-separated (default: all)")
    ap.add_argument("--limit", type=int, default=0, help="replay only the first N messages")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists: a result file is never overwritten")
    if "sends" not in a.out.name:
        sys.exit("the output holds the user's text: its name must contain 'sends' (git-ignored)")

    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout.strip()

    commit, dirty = git("rev-parse", "HEAD"), len(git("status", "--porcelain", "-uno").splitlines())
    started = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    import torch
    import transformers

    from kb.decoder import Decoder
    from kb.layout import get_layer

    msgs = list(messages([d for d in a.days.split(",") if d]))
    if a.limit:
        msgs = msgs[: a.limit]
    total = sum(len(m) for m in msgs)
    runs, dec = [], Decoder()
    served = dict(dec.cfg)
    for n_run, setting in enumerate(a.set or [""]):
        key, _, val = setting.partition("=")
        dec.cfg = dict(served)
        dec._forget()
        dec.fits, dec.shown = {}, {}
        if key:
            if key not in dec.cfg:
                sys.exit(f"unknown setting {key}")
            words = {"True": True, "False": False, "None": None}
            dec.cfg[key] = words[val] if val in words else json.loads(val)
        texts, ms, passes, t0, done, said = [], [], [], time.time(), 0, time.time()
        holds = collections.Counter()
        for m in msgs:
            ts = []
            for r in m:
                out = dec.decode(r["events"], r.get("context") or [], bool(r.get("shorthand")),
                                 session=f"replay{n_run}-{r['session']}", final=bool(r.get("final")), before=r.get("before", ""))
                ts.append(out["text"])
                holds[str(out.get("held"))] += 1
                ms.append(out["ms"])
                passes.append(out["passes"])
                done += 1
                if time.time() - said > 120:
                    said = time.time()
                    eta = time.strftime("%H:%M", time.localtime(t0 + (said - t0) * total / done))
                    print(f"  [{setting or 'as served'}] {done}/{total} decodes, ETA {eta} (this run)", flush=True)
            texts.append(ts)
        by, examples = changes(msgs, texts, get_layer("abc"))
        ms.sort()
        runs.append({"setting": setting, "by_touch": by, "examples": examples, "texts": texts,
                     "ms_p50": ms[len(ms) // 2], "ms_p90": ms[int(len(ms) * 0.9)], "ms_p99": ms[int(len(ms) * 0.99)],
                     "ms_max": ms[-1], "passes": sum(passes), "passes_max": max(passes), "holds": dict(holds)})

    lines = [f"{len(msgs)} phone messages, {total} decodes replayed"]
    for run in runs:
        by = run["by_touch"]
        tot = [sum(v[j] for v in by.values()) for j in range(3)]
        lines.append(f"\n{run['setting'] or 'as served'}: decode p50 {run['ms_p50']} ms, p90 {run['ms_p90']} ms, "
                     f"p99 {run['ms_p99']} ms, max {run['ms_max']} ms; judge passes {run['passes']}, "
                     f"at most {run['passes_max']} in one decode; "
                     f"holds: {run['holds']}")
        lines.append(f"  {'new touch':28s} {'changes':>8s} {'reach back':>10s} {'undone':>7s}")
        for kind in sorted(by, key=lambda k: -by[k][0]):
            lines.append(f"  {kind:28s} {by[kind][0]:8d} {by[kind][1]:10d} {by[kind][2]:7d}")
        lines.append(f"  {'all':28s} {tot[0]:8d} {tot[1]:10d} {tot[2]:7d}")
    if len(runs) == 2:
        same = diff = 0
        shown = []
        for m, ta, tb in zip(msgs, runs[0]["texts"], runs[1]["texts"]):
            if not m[-1].get("final"):
                continue
            if ta[-1] == tb[-1]:
                same += 1
            else:
                diff += 1
                shown.append((ta[-1], tb[-1]))
        lines.append(f"\nThe sent text (the last decode, if exact): {same} the same, {diff} different")
        for x, y in shown[:10]:
            lines.append(f"  {x!r}\n  {y!r}")
    report = "\n".join(lines)
    print(report)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"runs": runs}, ensure_ascii=False))
    a.out.with_suffix(".txt").write_text(report + "\n")
    a.out.with_suffix(".env").write_text(
        f"commit {commit}\ntracked files changed at the start: {dirty}\nstart {started}\n"
        f"end {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}\ncommand (in {Path.cwd()}) {' '.join(sys.argv)}\n"
        f"python {sys.version.split()[0]} torch {torch.__version__} transformers {transformers.__version__}\n")


if __name__ == "__main__":
    main()
