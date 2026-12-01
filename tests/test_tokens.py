"""The search must score each text in the judge's own tokens: the tokens that its tokenizer gives the whole text.

The lattice gives text in pieces, and a piece can be glued to the text before it ("don", "'", "t"). The tokenizer
can write such text with other tokens than the pieces have: SmolLM2 writes " don't" as " don", "'t". A judge fed the
pieces' tokens scores the text lower than its own (kb/decoder.py, Decoder._extend).

1. The rule that the search rests on: in the judge's tokenizer, a space before a word starts new tokens. The tokens
   of "a" + " b..." are the tokens of "a" and then those of " b...", whatever follows.
2. For lattices of made-up messages with glued text, the search's score of its best text equals the judge's plain
   pass over that text's own tokens. This holds without a session, and with one, at each touch as the message grows.
3. The search gives every judge row back to the pool.

The judge is the phone's model in f32 (kb/judge.py, PHONE_JUDGE_F32): it gives the plain pass's scores to rounding,
so the check is tight. With an 8-bit file, the check allows the 8-bit error (tests/test_judge.py).

  uv run python tests/test_tokens.py [data/models/NAME]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kb.decoder import Arc, Decoder  # noqa: E402
from kb.judge import PHONE_JUDGE_F32  # noqa: E402

path = ROOT / sys.argv[1] if len(sys.argv) > 1 else PHONE_JUDGE_F32
if not path.exists():
    print(f"skip: no judge in {path}")
    sys.exit(0)
dec = Decoder(judge=path)
J = dec.judge
TOL = 0.02 if J.weights == "all F32" else 1.0  # nats, as tests/test_judge.py allows

# 1. A space before a word starts new tokens.
heads = ["word", "x", "x=", "up-", "(s", "ok!!", "5:2", "don'", "e.g.", "@me", "#tag", "a/b", "\"hi\"", "50%", "$3"]
tails = ["then", "Then", "x=y", "(s)", "'s", "-left", "5", "!!", "?", "...", "=y", "@home", "I'm", "a.m."]
bad = [(h, t) for h in heads for t in tails if J.tokens(h + " " + t) != J.tokens(h) + J.tokens(" " + t)]
print(f"{J.name}: a space before a word starts new tokens in {len(heads) * len(tails) - len(bad)} of "
      f"{len(heads) * len(tails)} joins")
assert not bad, f"the tokens change across the space: {bad[:5]}"

# 2. Made-up messages, one arc per piece; a slot with more than one arc is a choice for the search.
W = "word"
CASES = [
    [[(W, "If")], [("space", "")], [(W, "x"), ("space", "")], [("char", "=")], [(W, "y")], [("space", "")], [(W, "then")]],
    [[(W, "see")], [("space", "")], [(W, "the")], [("space", "")], [(W, "word")], [("char", "(")], [(W, "s")],
     [("punct", ")")], [("space", "")], [(W, "here")]],
    [[(W, "go")], [("space", "")], [(W, "up")], [("char", "-")], [(W, "left"), (W, "lef")], [("space", "")], [(W, "now")]],
    [[(W, "I")], [("space", "")], [(W, "don")], [("glue", "'")], [(W, "t")], [("space", "")], [(W, "know")]],
    [[(W, "wow")], [("punct", "!")], [("punct", "!"), ("punct", "?")], [("punct", "?")], [("space", "")], [(W, "really")]],
    [[(W, "at")], [("space", "")], [("char", "5")], [("char", ":")], [("char", "2")], [("char", "5")], [("space", "")],
     [(W, "ok")]],
    [[(W, "a")], [("char", "+")], [(W, "b")], [("char", "=")], [(W, "c")], [("punct", ".")]],
]


def lattice(case: list) -> list[list[Arc]]:
    return [[Arc(i + 1, kind, (text,) if text else (), -1.0 * k, "tap") for k, (kind, text) in enumerate(slot)]
            for i, slot in enumerate(case)]


def check(arcs: list[list[Arc]], sess: dict | None) -> tuple[str, float]:
    best = dec.search(arcs, sess)
    plain = J.score_text(J.tokens(best.text))
    assert abs(best.lm - plain) < TOL, f"{best.text!r}: the search scored {best.lm:.3f}, the plain pass {plain:.3f}"
    return best.text, best.lm


dec.fresh_line = False
J.set_prompt(Decoder.prompt([{"who": "them", "text": "where should it go?"}]))
free = len(J.free_rows)
for k, case in enumerate(CASES):
    arcs = lattice(case)
    text, lm = check(arcs, None)
    sess = dec._session(f"t{k}")
    for m in range(1, len(arcs) + 1):  # the message as it grows, with the session's memory
        check(arcs[:m], sess)
    check(arcs, sess)  # once more: every score from the memory
    dec._forget()
    print(f"  {lm:8.3f}  {text!r}: {[J.tok.decode([t]) for t in J.tokens(text)]}")
    assert len(J.free_rows) == free, f"{free - len(J.free_rows)} judge rows not given back"
print(f"ok: {len(CASES)} messages scored in the judge's own tokens, with and without a session; no row kept")
