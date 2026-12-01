"""Score a decoder on the yardstick (kb/yardstick.py): the user's sends and FUTO's real swiped sentences.

  uv run python scripts/eval_real.py live [--model models/touch-style-s10000] [--futo 300] [--show 20]
  uv run python scripts/eval_real.py new [--judge data/models/NAME] [--futo 300] [--show 20]
`live` is the one-network model (kb/local.py); `new` is the reader + judge decoder (kb/decoder.py).
--out FILE keeps every decode, to compare two runs case by case (scripts/diff_sends.py). It also writes FILE's
.txt (the report) and .env (the commit, the command, the times, the labels and the versions). Name FILE
results/STAGE/<UTC timestamp>-NAME-sends.json or ...-futo.json: decodes of the sends are git-ignored.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kb import yardstick  # noqa: E402


def main():
    # The tree as the run starts: kb/ was imported just before. Edits made during the run do not change what ran.
    import subprocess

    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout.strip()

    commit, dirty = git("rev-parse", "HEAD"), len(git("status", "--porcelain", "-uno").splitlines())
    ap = argparse.ArgumentParser()
    ap.add_argument("decoder", choices=["live", "new"])
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "touch-style-s10000", help="live: the checkpoint")
    ap.add_argument("--beams", type=int, default=None, help="live: beam search width (default: as served)")
    ap.add_argument("--judge", type=Path, default=None, help="new: the judge model (default: kb/decoder.py's)")
    ap.add_argument("--reader", type=Path, default=None, help="new: the reader checkpoint (default: kb/reader.py's)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="new: a decoder setting to override")
    ap.add_argument("--futo", type=int, default=300, help="FUTO sentences to score (0 to skip)")
    ap.add_argument("--no-sends", action="store_true")
    ap.add_argument("--futo-start", type=int, default=0, help="the first FUTO sentence: 300 or more for a set held "
                    "out from the yardstick, to tune settings on")
    ap.add_argument("--prefix", type=int, default=0, help="new: a personal prefix of this many tokens (kb/prefix.py). "
                    "A send's prefix holds only sends from before it; FUTO's holds the newest sends")
    ap.add_argument("--since", default=None, help="keep only the sends from this day on (Pacific, YYYY-MM-DD)")
    ap.add_argument("--until", default=None, help="keep only the sends up to this day (Pacific, included)")
    ap.add_argument("--show", type=int, default=0, help="list this many wrong decodes")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    sends = [] if a.no_sends else yardstick.sends()
    if a.since or a.until:
        import datetime
        import zoneinfo

        pt = zoneinfo.ZoneInfo("America/Los_Angeles")
        sends = [c for c in sends if (a.since or "0") <= datetime.datetime.fromtimestamp(float(c["ts"]), pt)
                 .strftime("%Y-%m-%d") <= (a.until or "9")]
    cases = sends + (yardstick.futo(a.futo, a.futo_start) if a.futo else [])
    if a.decoder == "live":
        from kb.local import BEAMS, LocalDecoder

        dec = LocalDecoder(a.model, beams=a.beams or BEAMS)
    else:
        from kb.decoder import Decoder

        settings = {}
        for kv in a.set:
            k, v = kv.split("=", 1)
            settings[k] = json.loads(v)
        dec = Decoder(judge=a.judge, reader=a.reader, **settings)
    dec.decode(cases[0]["events"], [], True)  # warm up
    if a.prefix:
        from kb import prefix

        stamps, texts = prefix.history()
        ntoks = {}
        base = dec.cfg["header"]  # the header the prefix follows: today's, or the one in --set

        def ntok(x):
            if x not in ntoks:
                ntoks[x] = len(dec.judge.tok(x, add_special_tokens=False).input_ids)
            return ntoks[x]

    pre_tokens = []
    rows, t0, started = [], time.time(), time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    shown, skipped = t0, []
    for i, c in enumerate(cases):
        if a.prefix:
            k = prefix.before(stamps, c.get("ts"))
            dec.cfg["header"] = prefix.header(prefix.recent(texts[:k], a.prefix, ntok), base)
            pre_tokens.append(ntok(dec.cfg["header"]))
        if a.decoder == "new":
            try:
                out = dec.decode(c["events"], c["context"], c["shorthand"], before=c.get("before", ""))
            except RuntimeError as e:  # a wide search (--set beam=...) can need more judge rows than the pool has
                if "pool is full" not in str(e):
                    raise
                skipped.append(c)
                continue
        else:
            out = dec.decode(c["events"], c["context"], c["shorthand"])
        # The score lets two runs of the same decoder be compared case by case: a wider search that finds a text
        # with a higher score shows that the narrower one missed it.
        rows.append({"set": c["set"], "ts": c.get("ts"), "ref": c["ref"], "hyp": out["text"], "ms": out["ms"],
                     "passes": out.get("passes", 0), "score": out.get("score")})
        if (i + 1) % 100 == 0 or time.time() - shown > 120:
            shown, spent = time.time(), time.time() - t0
            eta = time.strftime("%H:%M UTC", time.gmtime(t0 + spent * len(cases) / (i + 1)))
            print(f"{i + 1}/{len(cases)} cases, {spent:.0f} s, done about {eta}", file=sys.stderr, flush=True)
    ms = sorted(r["ms"] for r in rows)
    text = (yardstick.report(rows) + f"\ndecode time per message: p50 {ms[len(ms) // 2]} ms, p90 "
            f"{ms[int(len(ms) * 0.9)]} ms, max {ms[-1]} ms; judge passes per message: "
            f"{sum(r['passes'] for r in rows) / len(rows):.1f}")
    j = getattr(dec, "judge", None)
    if getattr(j, "live_max", None) is not None:  # the judge on llama.cpp (kb/judge_llama.py)
        text += (f"\njudge on llama.cpp, {j.weights} weights: at most {j.live_max} live rows of {j.rows - 1}, "
                 f"{j.cells_max} cache cells")
    if skipped:
        text += (f"\nskipped {len(skipped)} cases, left out of every number above: the judge pool was full "
                 f"({', '.join(sorted(set(c['set'] for c in skipped)))})")
    if pre_tokens:
        text += f"\npersonal prefix: {a.prefix} tokens at most; header tokens, mean {sum(pre_tokens) / len(pre_tokens):.0f}"
    print(text)
    if a.out:
        import hashlib

        import torch
        import transformers

        if a.out.exists():
            sys.exit(f"{a.out} exists: a result file is never overwritten")
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rows))
        a.out.with_suffix(".txt").write_text(text + "\n")
        labels = hashlib.sha256(yardstick.LABELS.read_bytes()).hexdigest()[:16] if yardstick.LABELS.exists() else "none"
        a.out.with_suffix(".env").write_text(
            f"commit {commit}\ntracked files changed at the start: {dirty}\n"
            f"start {started}\nend {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}\n"
            f"command (in {Path.cwd()}) {' '.join(sys.argv)}\nlabels.json sha256 {labels}\n"
            f"python {sys.version.split()[0]} torch {torch.__version__} transformers {transformers.__version__}\n")
    wrong = [r for r in rows if yardstick.norm(r["hyp"]) != yardstick.norm(r["ref"])]
    for r in wrong[: a.show]:
        print(f"  [{r['set']}]\n    ref {r['ref']!r}\n    hyp {r['hyp']!r}")


if __name__ == "__main__":
    main()
