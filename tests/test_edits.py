"""Edits: a message typed with text after the cursor, or after the user deleted text there (kb/edits.py).

- The window: the end of the field before the cursor that an edit may write again, and its variants.
- `fix_case`: the first word after the cursor in the case that its place calls for.
- The decoder: an edit's reply replaces the end of `before` (`back`), the judge reads the text after the cursor,
  and a word that the user just deleted costs more to give back. A message that is not an edit decodes as before.

It decodes synthetic taps at the key centres, with made-up text.

  uv run python tests/test_edits.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kb.decoder import DEFAULTS, Decoder  # noqa: E402
from kb.edits import fix_case, right_piece, variants, window  # noqa: E402
from kb.judge import PHONE_JUDGE  # noqa: E402
from kb.layout import get_layer  # noqa: E402

bad = 0


class Hand:
    """Taps at the key centres, 150 ms apart."""

    def __init__(self):
        self.t, self.events = 0, []

    def tap(self, keys: str) -> "Hand":
        for k in keys:
            self.t += 150
            x, y = get_layer("abc").center[k]
            self.events.append({"type": "tap", "layer": "abc", "pts": [[x, y, self.t]]})
        return self


def check(what: str, got, want) -> None:
    global bad
    ok = got == want
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} {what}: {got!r}" + ("" if ok else f" (want {want!r})"))


# The window and its variants.
check("window, not an edit", window("we saw the cat", "", ""), "cat")
check("window, mark and space", window("we saw it. ", " later", ""), "it. ")
check("window, word", window("we saw i", "", "ts"), "i")
check("window, new line", window("first\n", " x", ""), "")
check("window, none", window("(", "x", ""), "")
cfg = dict(DEFAULTS)
check("variants, mark", variants("it.", " x", "", False, cfg), [("it.", 0.0), ("it", cfg["soft_mark"])])
check("variants, mark and space", variants("are. ", "", " Then", False, cfg),
      [("are. ", 0.0), ("are ", cfg["soft_mark"])])
check("variants, comma stays", variants("it,", " x", "", False, cfg), [("it,", 0.0)])
check("variants, cut word typed again", variants("ca", "", "t", True, cfg), [("ca", 0.0), ("", 0.0)])
check("variants, cut word", variants("ca", "", "t", False, cfg), [("ca", 0.0)])
check("variants, not an edit", variants("it.", "", "", False, cfg), [("it.", 0.0)])
check("right piece", right_piece("  went out to\nnext", 2), " went out")
check("right piece, glued", right_piece("ing home", 6), "ing home")

# The case of the word after the cursor.
check("fix_case, mid-sentence", fix_case("we went", " Home today"), "home")
check("fix_case, a name stays", fix_case("we saw", " Sierra"), None)
check("fix_case, sentence start", fix_case("we went. ", "home"), "Home")
check("fix_case, I stays", fix_case("so", " I said"), None)
check("fix_case, a period made an apostrophe", fix_case("we think it's", " Not bad", was="we think it."), "not")
check("fix_case, a deleted period", fix_case("we think it", " Not bad", was="we think it."), "not")
check("fix_case, a word put in mid-sentence", fix_case("I love big ", "New York", was="I love "), None)
check("fix_case, a period put in", fix_case("we are.", " back now", was="we are"), "Back")

# The decoder.
dec = Decoder(judge=PHONE_JUDGE)


def decode(h: Hand, before: str, after: str = "", deleted: str = "", **kw) -> dict:
    return dec.decode(h.events, [], False, before=before, after=after, deleted=deleted, **kw)


got = decode(Hand().tap("s"), "we fed the cat", " every day")
check("edit: letters end the word", (got["back"], got["text"]), (0, "s"))
got = decode(Hand().tap("s"), "we fed the cat.", " every day", deleted=" Then")
check("edit: a decoder's period goes", (got["back"], got["text"]), (1, "s"))
got = decode(Hand().tap("f"), "the advantages ", "raming gives")
check("edit: the text after the cursor ends the word", (got["back"], got["text"]), (0, "f"))
got = decode(Hand().tap("back"), "we are. ", " in town", deleted="Back")
check("edit: the deleted word is not given back", (got["back"], got["text"]), (2, " back"))
got = decode(Hand().tap("car"), "we sold the old ", " today")
check("edit: a new word after a space", (got["back"], got["text"]), (0, "car"))
got = decode(Hand().tap("k"), "we paid $70", " in all")
check("edit: letters after a digit", (got["back"], got["text"]), (0, "k"))
got = decode(Hand().tap("lb"), "it weighs 70", " in all")
check("edit: letters after a digit keep their case", (got["back"], got["text"]), (0, "lb"))
got = decode(Hand().tap("s"), "we fed the cat", "")
check("not an edit: no back", "back" in got, False)
check("not an edit: as before", got["text"], "s")

print("ok" if not bad else f"{bad} failed")
sys.exit(1 if bad else 0)
