"""Write kb/case_forms.tsv.gz: how English text writes each lexicon word ("usa" -> USA, "canada" -> Canada).

The lexicon (wordfreq) is lower case. The decoder offers a word in the forms that this table gives, and the judge
picks among them (kb/rules.forms). A word that the table lacks has its lower-case form and a capitalized one.

The counts come from the cased corpus in data/corpus/ (the train splits of SODA, FineWeb and FineWeb-Edu):
- a token is a run of letters with inner apostrophes ("don't"); curly apostrophes count as straight;
- a token at a sentence start is skipped: there, every word has a capital;
- a line is skipped if most of its letters are capitals (shouting), or most of its words after the first start
  with a capital (a title);
- a word of one letter is not in the table. Its case marks a role (an initial, a grade, "2k"), not a spelling;
- a word is in the table if it was seen at least MIN_COUNT times. With fewer, a few sightings decide too much: "spad"
  was seen 8 times, all "SPAD". The acronym list before this table had the same bar;
- a form is kept if it was seen at least RATIO times as often as the word's commonest form. Its cost is
  log(commonest count / its count): 0 for the commonest form.

  uv run python scripts/make_case_forms.py
"""
import gzip
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kb.lexicon import get_lexicon  # noqa: E402

SOURCES = ["train.jsonl.gz", "casual_train.jsonl.gz", "web_train.jsonl.gz"]
MIN_COUNT = 50
RATIO = 0.01
TOKEN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")
QUOTES = " \t\"'()[]{}“”‘’"  # stripped from the gap before a token, to find the mark that ends a sentence


def main():
    lex = get_lexicon().index
    seen: dict[str, Counter] = defaultdict(Counter)
    lines = kept = 0
    t0 = time.time()
    for name in SOURCES:
        with gzip.open(ROOT / "data" / "corpus" / name, "rt") as f:
            for line in f:
                t = json.loads(line)["t"].replace("’", "'")
                lines += 1
                if sum(c.isupper() for c in t) * 2 > sum(c.isalpha() for c in t):
                    continue
                toks = list(TOKEN.finditer(t))
                if len(toks) >= 4 and sum(m.group()[0].isupper() for m in toks[1:]) * 2 > len(toks) - 1:
                    continue
                kept += 1
                end = 0
                for m in toks:
                    gap = t[end:m.start()].rstrip(QUOTES)
                    end = m.end()
                    if not gap and m.start() == 0 or gap[-1:] in (".", "!", "?", ":") or m is toks[0]:
                        continue  # a sentence start
                    w = m.group()
                    k = w.lower()
                    if k in lex:
                        seen[k][w] += 1
                if lines % 1_000_000 == 0:
                    print(f"{lines} lines, {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
    rows = []
    for k, forms in seen.items():
        if sum(forms.values()) < MIN_COUNT or len(k) == 1:
            continue
        top = forms.most_common()
        best = top[0][1]
        keep = [(w, math.log(best / n)) for w, n in top if n >= RATIO * best]
        rows.append((k, keep))
    rows.sort()
    path = ROOT / "kb" / "case_forms.tsv.gz"
    head = (f"# Written by scripts/make_case_forms.py from {', '.join(SOURCES)}: {lines} lines, {kept} used.\n"
            f"# word, then each form=cost, commonest first. Cost = log(commonest count / count); forms seen at least"
            f" {RATIO} times as often as the commonest; words seen at least {MIN_COUNT} times. {len(rows)} words.\n")
    body = head + "".join(f"{k}\t" + " ".join(f"{w}={c:.2f}" for w, c in keep) + "\n" for k, keep in rows)
    path.write_bytes(gzip.compress(body.encode(), mtime=0))
    print(f"{len(rows)} words -> {path.relative_to(ROOT)} ({path.stat().st_size // 1024} KB), {time.time() - t0:.0f} s")
    for k in ["usa", "pdf", "vm", "ok", "la", "lax", "pawn", "to", "be", "the", "comma", "space", "canada", "zoom",
              "iphone", "barbara", "us", "i", "i'm", "will", "mark", "macos", "hwp", "nasa", "spas"]:
        f = seen.get(k)
        line = next((" ".join(f"{w}={c:.2f}" for w, c in keep) for kk, keep in rows if kk == k),
                    "(not in the table: its own form and a capital)")
        print(f"  {k:8s} n={sum(f.values()) if f else 0:8d}  {line}")


if __name__ == "__main__":
    main()
