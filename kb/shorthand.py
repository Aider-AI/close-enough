"""Shorthand: the words a deliberately shortened string may stand for.

In shorthand mode the typist may abbreviate: drop the vowels ("tmrw"), cut a word short ("prob"), or use a texting
abbreviation ("u", "idk"). `Shorthand` lists, for the abbreviations of the common words, what each may expand to
and how likely that way of shortening is. The decoder matches taps against the abbreviations as it does against
words (kb/taps.py). Each expansion becomes a candidate, and the judge picks by context.
"""

import math
import re
from functools import lru_cache

from .lexicon import Lexicon, get_lexicon
from .textsim import PHRASES, WORDS

COMMON = 30_000  # words that may be abbreviated
REAL = 10_000  # a string that is itself one of the most frequent words is not an abbreviation
LOG_SKELETON = math.log(0.25)  # the vowels dropped: "tomorrow" -> "tmrrw"
LOG_COLLAPSED = math.log(0.2)  # and doubled letters merged: "tmrw"
LOG_CUT = math.log(0.06)  # cut short after 3 or 4 letters: "prob"
LOG_KNOWN = math.log(0.5)  # a texting abbreviation: "u", "thx", "idk"
KEEP = 8  # expansions kept per abbreviation


def skeleton(w: str) -> str:
    return w[0] + "".join(c for c in w[1:] if c not in "aeiou")


class Shorthand:
    def __init__(self, lexicon: Lexicon | None = None):
        lex = lexicon or get_lexicon()
        common = lex.words[:COMMON]
        real = set(lex.words[:REAL])
        table: dict[str, dict[str, float]] = {}

        def add(abbr: str, text: str, cost: float) -> None:
            slot = table.setdefault(abbr, {})
            slot[text] = max(slot.get(text, -1e9), cost)

        for w in common:
            if len(w) < 4 or not w.isalpha():
                continue
            sk = skeleton(w)
            forms = [(sk, LOG_SKELETON), (re.sub(r"(.)\1", r"\1", sk), LOG_COLLAPSED)]
            if len(w) >= 6:
                forms += [(w[:3], LOG_CUT), (w[:4], LOG_CUT)]
            for abbr, cost in forms:
                if len(abbr) >= 2 and abbr != w and abbr not in real:
                    add(abbr, w, cost)
        for text, abbrs in list(WORDS.items()) + list(PHRASES.items()):
            for abbr in abbrs:
                if abbr.isalpha():  # "l8r" and the like need the digit layer: not handled
                    add(abbr, text, LOG_KNOWN)
        logf = lambda text: min(lex.logf[lex.index[w]] if w in lex.index else -14.0 for w in text.split())  # noqa: E731
        # abbreviation -> [(expansion, cost, log frequency)], the likeliest first
        self.expand = {a: sorted(((t, c, logf(t)) for t, c in slot.items()), key=lambda r: -(r[1] + 0.5 * r[2]))[:KEEP]
                       for a, slot in table.items()}
        abbrs = sorted(self.expand, key=lambda a: -(self.expand[a][0][1] + self.expand[a][0][2]))
        self.lexicon = Lexicon(words=abbrs, logf=[self.expand[a][0][1] + self.expand[a][0][2] for a in abbrs])


@lru_cache(maxsize=1)
def get_shorthand() -> Shorthand:
    return Shorthand()
