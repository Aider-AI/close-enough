"""The judge's cached, batched steps must give the same scores as a plain pass over the whole text.

  uv run python tests/test_judge.py [data/models/NAME] [f32|f16]
The judge is the phone's model in f32 (kb/judge.py, PHONE_JUDGE_F32) unless a folder is given. A folder with a
llama.json is the judge on llama.cpp (kb/judge_llama.py); f32 or f16 does not apply to it.

The tolerance. f32 weights must give the plain pass's scores to rounding (0.02). Weights in 16 or 8 bits also
round the input of each matmul, and a last-bit change from the makeup of a batch can move one of those roundings.
With 8-bit weights (llama.cpp quantizes the input to 8 bits too) the moves cascade through the layers. Cached and
plain scores then differ by about the 8-bit error itself: 0.0 to 0.54 nats per text on these texts, against 0.03
to 0.42 between the 8-bit and the f32 files of SmolLM2 135M. An error in the cache logic shows on the
f32 file, at any size.
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kb.judge import PHONE_JUDGE_F32, ROOT_ROW, Judge, make_judge  # noqa: E402

path = ROOT / sys.argv[1] if len(sys.argv) > 1 else PHONE_JUDGE_F32
dtype = {"f32": torch.float32, "f16": torch.float16}[sys.argv[2] if len(sys.argv) > 2 else "f32"]
if not path.exists():
    print(f"skip: no judge in {path} (scripts/fetch_judge.py downloads one)")
    sys.exit(0)
llama = (path / "llama.json").exists()
j = make_judge(path) if llama else Judge(path, dtype=dtype)
j.set_prompt("A text message conversation.\nthem: are you coming over later\nme:")
TEXTS = [" How was the game last night", " ok", " I wonder how long the drive will take from the airport to the hotel",
         " The quick brown fox jumps over the lazy dog", " yes", " Can you pick up some bread on the way home"]
ids = [j.tokens(t) for t in TEXTS]
rows, total = [ROOT_ROW] * len(ids), [0.0] * len(ids)
for k in range(max(len(x) for x in ids)):  # all texts advance together: rows of different lengths in one pass
    live = [i for i, x in enumerate(ids) if k < len(x)]
    lp = j.next_logp([rows[i] for i in live], [ids[i][k] for i in live])
    new = j.step([rows[i] for i in live], [ids[i][k] for i in live])
    for i, a, r in zip(live, lp, new):
        total[i] += float(a)
        rows[i] = r
worst = 0.0
for t, x, s in zip(TEXTS, ids, total):
    ref = j.score_text(x)
    worst = max(worst, abs(ref - s))
    print(f"{s:9.3f} cached   {ref:9.3f} plain   {len(x):2d} tokens  {t!r}")
exact = j.weights == "all F32" if llama else dtype == torch.float32
tol = 0.02 if exact else 1.0 if llama else 0.5
print(f"{j.name} {j.weights if llama else dtype}: worst difference {worst:.4f} (tolerance {tol}), {j.passes} passes")
assert worst < tol
# Rows that share a parent, and a parent used after its children were made.
a, b = j.step([rows[0], rows[0]], [j.tokens(" today")[0], j.tokens(" yesterday")[0]])
ref = j.score_text(ids[0] + j.tokens(" today") + j.tokens(" was"))
got = total[0] + float(j.next_logp([rows[0]], [j.tokens(" today")[0]])[0]) + float(j.next_logp([a], [j.tokens(" was")[0]])[0])
print(f"fork: {got:.3f} cached, {ref:.3f} plain")
assert abs(got - ref) < tol
# Several tokens per row in one pass, rows of different lengths.
seqs = [j.tokens(x) for x in (" today was fine", " yesterday", " and then some more words")]
rows2, sc = j.feed([rows[0], rows[3], ROOT_ROW], seqs)
for base, base_ids, x, r, s_ in zip((total[0], total[3], 0.0), (ids[0], ids[3], []), seqs, rows2, sc):
    first = float(j.next_logp([rows[0] if base_ids is ids[0] else rows[3] if base_ids is ids[3] else ROOT_ROW], [x[0]])[0])
    got = base + first + sum(s_)
    ref = j.score_text(base_ids + x)
    print(f"feed {len(x)} tokens: {got:.3f} cached, {ref:.3f} plain")
    assert abs(got - ref) < tol
    more = j.tokens(" again")
    got2 = got + float(j.next_logp([r], [more[0]])[0])
    assert abs(got2 - j.score_text(base_ids + x + more[:1])) < tol
print("ok")
