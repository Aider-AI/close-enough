"""Edits: a message typed where the field already has text around the cursor.

The keyboard sends four pieces of the field with the touches (kb/decoder.py, Decoder.decode):
- `before`: the text before the window, which the judge reads first;
- `window`: the end of the text before the cursor, which the decode may write again;
- `after`: the text after the cursor, which the judge reads after the decode;
- `deleted`: what the keyboard deleted at the cursor since the last message or cursor move.

A message is an edit when `after` holds more than white space or `deleted` is not empty. Only then does the window get
variants. Without them, a period that the decoder put after a word stays a sentence end for every message after it,
and a word that the user cut short cannot be typed again from its start.
"""

import re

from .rules import forms, starts_sentence
from .taps import MAX_TAPS

SOFT = "."  # the mark right after a word that an edit may take out: the decoder makes it from two quick spaces
MARKS = ".,!?;:"  # the marks that the window takes in after its word
WORD = re.compile(r"[\w'’]+")
I_FORMS = {"i", "i'm", "i'll", "i've", "i'd"}


def fragment(before: str) -> str:
    """The word that the field's text ends in, when the text ends in a letter: its letters and apostrophes, from
    the last other character. "" if the text ends in no letter, if a digit comes right before the word ("2p" is
    a unit after a number), or if the word is longer than a word's taps can be."""
    k = len(before)
    while k and (before[k - 1].isalpha() or before[k - 1] == "'"):
        k -= 1
    w = before[k:].lstrip("'")
    if not w or not w[-1].isalpha() or (k and before[k - 1].isdigit()) or len(w) > MAX_TAPS:
        return ""
    return w


def is_edit(after: str, deleted: str) -> bool:
    return bool(after.strip()) or bool(deleted)


def window(before: str, after: str = "", deleted: str = "") -> str:
    """The end of `before` that a message there may write again. For an edit: the last word on the cursor's line, and
    the marks and spaces after it ("it.", "are. ", "advantages "); "" if no word comes right before them. For any
    other message: the word that the text ends in (`fragment`), which the taps may end."""
    if not is_edit(after, deleted):
        return fragment(before)
    start = before.rfind("\n") + 1
    j = len(before)
    while j > start and (before[j - 1] in " \t" or before[j - 1] in MARKS):
        j -= 1
    i = j
    while i > start and (before[i - 1].isalnum() or before[i - 1] in "'’"):
        i -= 1
    w = before[i:]
    if i == j or not before[i].isalnum() or len(w) > MAX_TAPS:
        return ""
    return w


def variants(window: str, after: str, deleted: str, again: bool, cfg: dict) -> list[tuple[str, float]]:
    """The texts that an edit may start from in place of `window`, each with its cost (nats against the evidence).

    - the window as it is, at no cost;
    - with the "." right after its word taken out, at `soft_mark`: "it." -> "it", "are. " -> "are ";
    - with its word dropped, at no cost, when the user cut that word (`deleted` starts with a letter and the window
      ends in one) and the taps spell its letters again (`again`): "i" and the taps "its" give "its".
    Only for an edit; any other message keeps its window."""
    out = [(window, 0.0)]
    if not window or not is_edit(after, deleted):
        return out
    m = re.fullmatch(r"(.*[\w'’])([" + SOFT + r"])(\s*)", window)
    if m:
        out.append((m.group(1) + m.group(3), cfg["soft_mark"]))
    if again and deleted[:1].isalpha() and window[-1:].isalpha():
        out.append(("", 0.0))
    return out


def right_piece(after: str, words: int) -> str:
    """The start of `after` that the judge reads after a decode: up to `words` words on the cursor's line, with
    the white space before them as one space. "" if the line ends at the cursor."""
    line = after.split("\n", 1)[0]
    lead = " " if line[:1].isspace() else ""
    body = line.lstrip()
    got = re.match(r"\S+(?:\s+\S+){0,%d}" % max(words - 1, 0), body)
    return lead + got.group(0) if got else ""


def deleted_word(deleted: str) -> str | None:
    """The word that the user took away, when `deleted` holds exactly one: a later decode that gives it back at that
    place pays for it. None when the user deleted several words: they may type some of them again."""
    found = WORD.findall(deleted)
    return found[0] if len(found) == 1 else None


def fix_case(before: str, after: str, was: str | None = None) -> str | None:
    """The first word of `after` in the case that its place calls for, or None if it needs no change.

    After a sentence end, a lower-case word gets a capital. In mid-sentence, a word with a capital first letter, and no
    other capital, gets its lower case when English text writes it so most often (`forms`): "Framing" -> "framing",
    but "Sierra" stays. "I" and its forms stay. The keyboard calls it after an edit and after a deleted period, with
    `was`, the text before the cursor before them. It changes the word only if they changed whether the cursor is at a
    sentence's start: a word put in before "New York" leaves "New" as it is."""
    m = re.match(r"\s*([A-Za-z][a-z'’]*)(?![\w])", after)
    if not m or not before.strip():
        return None
    if was is not None and starts_sentence(was) == starts_sentence(before):
        return None
    w = m.group(1)
    if w.lower().replace("’", "'") in I_FORMS:
        return None
    if starts_sentence(before):
        return w[:1].upper() + w[1:] if w[:1].islower() else None
    if w[:1].isupper() and len(w) > 1:
        texts, _ = forms(w.lower())
        if texts and texts[0] == w.lower():
            return w.lower()
    return None
