"""A personal prefix for the judge: the user's newest earlier sends, as `me:` lines after the header.

The phone would build it from its own sends and rebuild it from time to time, so that the judge's cells for it are
kept between messages. In a measurement of the judge's loss, 256 tokens of earlier sends cut the loss on the
user's later sends by 3.6%, and raise it by 4-9% on other kinds of text.
"""

import bisect
import re

from kb import yardstick


def has_digits(s: str) -> bool:
    """A run of 6 digits or more (a code, a card or phone number). Such a send is kept out of a prefix."""
    return re.search(r"\d{6,}", re.sub(r"[ -]", "", s)) is not None


def history() -> tuple[list[float], list[str]]:
    """The user's sends that a prefix draws on, oldest first, as (stamps, texts). Simulator sends and "test" are left
    out. A stamp is the send's time rounded as a yardstick case's "ts" is ("%.3f"). Without that rounding, a case
    whose time rounds up has its own send before it, and so in its own prefix."""
    hist = sorted((float(f"{r['ts']:.3f}"), ref) for r, ref in yardstick.labelled_sends()
                  if ref.strip() and ref.strip().lower() != "test"
                  and not str(r.get("session", "")).startswith("ios-sim"))
    return [t for t, _ in hist], [x for _, x in hist]


def before(stamps: list[float], ts) -> int:
    """How many sends come before a case with this "ts": all of them for a case with none (FUTO)."""
    return bisect.bisect_left(stamps, float(ts)) if ts else len(stamps)


def recent(history: list[str], budget: int, ntok) -> list[str]:
    """The newest distinct sends that fit in `budget` tokens (with 3 for each line's "me: " and new line), oldest
    first. `ntok` counts a text's tokens."""
    out, seen, used = [], set(), 0
    for s in reversed(history):
        if s in seen or has_digits(s):
            continue
        n = ntok(s) + 3
        if used + n > budget:
            break
        out.append(s)
        seen.add(s)
        used += n
    return out[::-1]


def header(items: list[str], base: str) -> str:
    """The judge's header with the prefix: `base`, then one `me:` line per earlier send."""
    return base + "".join(f"me: {s}\n" for s in items)
