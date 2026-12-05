"""The keyboard's text rules, as iOS has them. They do not depend on the search (kb/decoder.py).

- The forms of a word that the judge chooses from: how English text writes it, and what the shift key does.
- The capitals of the finished text: sentence starts, "I", and the first word of a message that continues a text.
"""

import gzip
import re
from functools import lru_cache
from pathlib import Path

ATTACH = set(".,?!;:)]}")  # punctuation that joins the word before it
GLUE = set("'")  # joins both sides


@lru_cache(maxsize=1)
def case_table() -> dict[str, tuple[tuple, tuple]]:
    """word -> (its forms, the cost of each), commonest first (kb/case_forms.tsv.gz, scripts/make_case_forms.py)."""
    out = {}
    with gzip.open(Path(__file__).with_name("case_forms.tsv.gz"), "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            word, rest = line.rstrip("\n").split("\t")
            pairs = [p.rsplit("=", 1) for p in rest.split(" ")]
            out[word] = (tuple(w for w, _ in pairs), tuple(float(c) for _, c in pairs))
    return out


def forms(word: str) -> tuple[tuple, tuple]:
    """The forms of a word that the judge chooses from, and the cost of each: how much rarer English text writes the
    word that way than its commonest way, away from a sentence start (log of the ratio). "usa" is USA (and, at a
    cost, usa); "canada" is Canada; "pawn" is pawn, with Pawn and PAWN at a cost; "to" is only to. A word that the
    table lacks (seen fewer than 50 times, or not in the lexicon) has its own form and a capitalized one, at no
    cost, as every word had before the table. A sentence start is in `sentence_forms`."""
    got = case_table().get(word)
    if got:
        return got
    texts = tuple(dict.fromkeys((word, word[:1].upper() + word[1:])))
    return texts, (0.0,) * len(texts)


def shifted(texts: tuple, costs: tuple, shift) -> tuple[tuple, tuple]:
    """A word's forms and costs after the shift key (the event's "shift"): "once" upper-cases the first letter, "lock"
    (caps lock) every letter. Forms that become the same keep the lowest cost, and the cheapest costs 0: the user
    chose the case, so the word pays nothing for it."""
    if shift == "lock":
        return (texts[0].upper(),), (0.0,)
    if not shift:
        return texts, costs
    best: dict[str, float] = {}
    for w, c in zip(texts, costs):
        w = w[:1].upper() + w[1:]
        best[w] = min(best.get(w, c), c)
    lo = min(best.values())
    items = sorted(best.items(), key=lambda kv: kv[1])
    return tuple(w for w, _ in items), tuple(c - lo for _, c in items)


@lru_cache(maxsize=1 << 16)
def sentence_forms(texts: tuple, costs: tuple) -> tuple[tuple, tuple]:
    """A word's forms at the start of a sentence: its own forms, and each lower-case form with a capital first letter,
    as `capitalize` gives it in the field ("to" -> "to", "To"). The case table counts no sentence starts, so it has no
    "To". The judge reads each message as the start of a text, and it picks: "a/b/c" reads better than "A/b/c". A
    form that two forms give keeps the lower cost."""
    best: dict[str, float] = {}
    for w, c in zip(texts, costs or (0.0,) * len(texts)):
        for v in (w, w[:1].upper() + w[1:]) if w.islower() else (w,):
            best[v] = min(best.get(v, c), c)
    return tuple(best), tuple(best.values())


def capitalize(text: str, start: bool = True) -> str:
    """Upper-case the first letter of each sentence, and of the message when `start` is true, as iOS does. The judge
    often picks a lower-case first word for a text message. A word with a capital inside (such as "iPhone") stays
    as it is, and so does a word glued to a digit ("e4", "mp3"): its letters are as typed. "i" and its contractions
    become "I", as on iOS: the judge often keeps "i" ("So do i")."""
    def up(m):
        w = m.group(2)
        return m.group(1) + (w[0].upper() + w[1:] if w.islower() else w)
    word = r"([A-Za-z][A-Za-z']*)(?![A-Za-z'0-9])"
    text = re.sub(r"(^|[.?!]\s+)" + word if start else r"([.?!]\s+)" + word, up, text)
    return I_WORD.sub("I", text)


I_FORMS = {"i", "i'm", "i'll", "i've", "i'd"}  # forms of "I", which keep their capital everywhere
# A lone "i", or the "i" of i'm, i'll, i've, i'd. Not part of a word ("wi-fi"), an abbreviation ("i.e."), a quoted
# letter ('i') or a path ("x.com/i/").
I_WORD = re.compile(r"(?<![\w'’./@#:-])i(?=(?:['’](?:m|ll|ve|d))?(?![\w'’/@-]|\.\w))")


def starts_sentence(before: str) -> bool:
    """Whether a message typed after `before`, the text before it in the field, starts a sentence: the field is
    empty, or the text ends with . ? ! or a new line (closing quotes and brackets aside)."""
    b = before.rstrip(" \t").rstrip("\"')]”’")
    return not b.strip(" \t") or b[-1] in ".?!\n"


def finish(text: str, first: tuple | None, before: str) -> str:
    """The decoded text as the field shows it. `first` is the message's first word: (its own form, the form the
    judge chose). `before` is the text before the message in the field."""
    text = re.sub(r"\s+", " ", text).strip()
    sentence = starts_sentence(before)
    if not sentence and first:
        # The judge reads the message as a whole text, so it often picks "And" for a first word that follows
        # "Hi, ", or "BE:" for "be:". Keep the word's own form, unless it is "I" or the user shifted it (then the
        # form is the word's own).
        word, form = first
        if (form != word and form in (word[:1].upper() + word[1:], word.upper()) and word.lower() not in I_FORMS
                and text.startswith(form)):
            text = word + text[len(form):]
    return capitalize(text, sentence)
