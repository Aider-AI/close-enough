"""The reader + judge decoder: touches -> a lattice of candidates -> the text the judge likes best.

- A position is a gap between two touches: 0 before the first, n after the last.
- An arc covers some touches and proposes a piece of text for them, with its evidence (a log-probability):
    a swipe       -> one of the reader's candidate words (kb/reader.py), or the reader's own spelling, or
                     only the word that the user kept;
    a run of taps -> a word that fits them (kb/taps.py), or the letters exactly as typed;
    one tap       -> a space, a punctuation mark, a digit.
- A hypothesis is a path of arcs from position 0. Its score is its evidence plus LAM times the judge's
  log-probability of its text (kb/judge.py).
- The search goes position by position and keeps the best BEAM hypotheses at each one.

Before the judge runs, arcs that can't be on a good path by evidence and word frequency alone are dropped.
"""

import json
import math
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .judge import ROOT_ROW, make_judge
from .layout import get_layer
from .reader import SwipeReader
from .rules import (ATTACH, GLUE, capitalize, finish, forms, sentence_forms, shifted,  # noqa: F401 (tests: capitalize)
                    starts_sentence)
from .shorthand import get_shorthand
from .edits import deleted_word, fragment, is_edit, right_piece, variants, window  # noqa: F401 (scripts: fragment)
from .lexicon import Lexicon, skeleton
from .taps import DEAD, MAX_TAPS, SpellMatcher, TapMatcher, TapModel

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JUDGE = ROOT / "models" / "judge"

DIGITS = frozenset("0123456789")

DEFAULTS = dict(
    beam=8,  # hypotheses kept per position
    # The beam while the user types (not `final`); None: `beam`. The exact decode at a pause and before a send keeps
    # `beam`, so the text that is sent comes from the full search. A beam of 4 halves the judge's tokens, and the
    # judge's time is the phone's cost.
    beam_typing=None,
    lam=1.0,  # weight of the judge against the evidence
    rounds=4,  # judge passes per position at most
    rough_token=-3.0,  # the guessed score of each later token of a word that is still being tapped
    top_swipe=50,  # reader candidates per swipe
    swipe_scale=1.0,  # the reader's evidence is multiplied by this: below 1, the judge counts for more on swipes
    top_tap=16,  # words per run of taps and end position
    margin=10.0,  # arcs this far below the best path (evidence + word frequency) are dropped
    unigram=0.5,  # weight of log word frequency in that pruning (the judge replaces it in the search)
    lit_penalty=2.0,  # a swipe's own spelling scores this much below its best lexicon word
    nospace=math.log(0.002),  # two tapped words with no space between them
    space_min=-6.5,  # a tap counts as a possible space or punctuation mark from this log-probability
    # and a lone letter tap (no letter-layer tap next to it) only from this one. The z row (z x c v b n m) sits
    # just above the space bar, so each of its letters is a space at about -5: "x=y" lost its "x".
    letter_space_min=-4.0,
    split_min=-6.0,  # a tapped word may end inside a run (a missing space) if it fits this well; None: never
    oov_logf=-20.0,  # the log frequency given to text that is no lexicon word, in the pruning
    # A word spelled as it sounds ("beurocracy" for "bureaucracy") is out of the tap matcher's reach. Where a run of
    # taps fits some word's skeleton (kb/lexicon.skeleton, kb/taps.SpellMatcher) `spell_gap` better than it fits any
    # word's letters, the `spell_top` best words by skeleton, of `spell_min` letters or more, become arcs `spell_cost`
    # below their skeleton fit, and `spell_new` lower if the letters did not find them. A word that the letters found
    # keeps the better fit: "descripters" gave "disruptors" before.
    spell=True,
    spell_gap=8.0,
    spell_cost=math.log(0.01),
    spell_new=math.log(0.1),
    spell_top=3,
    spell_min=5,
    fit_rounds=2,  # times the tap offset and spread are measured from the message and the lattice rebuilt
    # The user's own tap prior (a JSON file from scripts/tap_prior.py, or its dict), or None. "keys": its per-key
    # offsets only. "full": also its overall offsets and spread. The message's own fit starts from the prior and
    # shrinks toward it. A per-user setting: it is measured on the device from the user's clean sends.
    tap_prior=None,
    tap_prior_mode="keys",
    fit_min=8,  # clear letter taps needed to measure them
    drift_tau=6.0,  # touches over which the hand's drift is smoothed (0: no drift)
    drift_shrink=2.0,  # pulls the drift to zero where few taps are clear
    fit_every=12,  # in a session, taps between two fits of the tap model while typing
    slide_max=1.3,  # a swipe shorter than this (key pitches) may be a tap that slid
    slide=math.log(0.3),  # and how likely that is
    dot_ms=1000,  # two clear space taps after a word, this close (touch-down to touch-down), type ". " as on iOS
    # The judge reads the text before the message in the field, as the start of the message. A word fixed in
    # mid-sentence is then read in its sentence. On 165 phone messages with text before them, it fixed about 9 and
    # made 5 worse.
    use_before=True,
    # The first line the judge reads, before the conversation and the field's text. It scores as well as "Text
    # messages between two people." and fits every kind of field.
    header="Text typed on a phone.\n\n",
    # A word with a caps-lock tap in it is taken as typed: no lexicon word, no shorthand.
    caps_typed=True,
    # Letters tapped right before a digit with no break ("c4", "Nf3", "exd5", "mp3") are taken as typed: the keys
    # that the keyboard showed, in the case typed (Touches.glued).
    digit_typed=True,
    # The message's first letter taps may end the word that the field holds just before the cursor: the keyboard
    # writes them onto that word with no space, as iOS does. The search then starts from that word's letters
    # (`Decoder.frag`), which leave the judge's prompt. A lexicon word that starts with them and fits the taps may
    # end it ("wor" in the field, then "ld"); a new word after it pays `nospace`, and the decode then starts with
    # the space. Before, the taps were judged as a new word after a space but written onto the old word.
    word_end=True,
    # A case form's cost (kb/rules.forms, log(commonest / this form) in the corpus) counts this much against the
    # form's evidence. At 0 the judge alone picks the case, and it likes caps next to caps: "HI THERE" for "hi" next
    # to a caps-lock "THERE".
    case_weight=1.0,
    # In a session, a rough decode after a letter tap in the middle of a word keeps the words before that word as the
    # session's last decode had them. Earlier words change only at a space, a swipe, a symbol or the exact decode.
    # On the phone, 80% of the changes to earlier words came on such taps, and half of those flipped back.
    hold_words=True,
    # The pruning also keeps the arcs near the best path with the words kept as typed made this much costlier (None:
    # no such pass). A word kept as typed has a flat frequency (`oov_logf`), so a long garbled one looked cheap, and
    # it pushed the right word out before the judge could read it: "haooenknt" for "happening".
    lit_prune=-1000.0,
    # The reader's evidence for a swipe is a posterior: CTC training on FUTO's swipes gave it a word prior, and the
    # judge adds its own. The search subtracts this much of each word's log frequency from a swipe's evidence, so
    # that a common word does not win twice. The pruning does not see it. Taps need none: the tap model is a
    # likelihood.
    swipe_prior=0.0,
    # An edit is a message typed with text after the cursor, or after the user deleted text there (kb/edits.py). With
    # `edits`, the window before the cursor ("it.", "are. ", the rest of a cut word) may be written again: a period
    # right after its word may go at `soft_mark`, and a cut word may be typed again from its start. The judge reads up
    # to `after_words` words of the text after the cursor after each text of the exact decode's final beam. A word
    # that the user just deleted costs `deleted_cost` if it comes back.
    edits=True,
    soft_mark=3.0,
    deleted_cost=8.0,
    after_words=6,
)


@dataclass
class Root:
    """A text that the search starts from: the window, or one of its variants (kb/edits.py, variants)."""
    text: str  # as the field will show it, with no space at its end
    piece: str  # as the judge reads it after the prompt: with a space before it if the field has one there
    cost: float  # against the evidence
    space: bool  # the window ends in a space: the next word needs none of its own
    frag: str  # the word it ends in, which the first taps may end (`word_end`); "" if it ends in no letter


@dataclass
class Arc:
    end: int
    kind: str  # "word", "space", "punct", "glue", "char"
    texts: tuple  # the forms the judge chooses from (case forms, kb/rules.forms), the word's commonest first
    ev: float
    src: str = ""  # "swipe", "tap", "lit" (tapped letters taken as typed), "short" (an abbreviation expanded)
    #                or "dot" (two quick space taps, read as ". ")
    logf: float = 0.0  # log word frequency, for pruning
    costs: tuple = ()  # the cost of each form in `texts` (none: all 0)
    prior: float = 0.0  # added to `ev` in the search only, not in the pruning (`swipe_prior`)
    typed: bool = False  # letters glued to a digit (Touches.glued): no capital at a sentence start
    cont: bool = False  # the rest of the word that a root ends in (Root.frag): no space
    root: str = ""  # for `cont`: the text of that root


@dataclass
class Hyp:
    text: str
    space: bool  # a space is due before the next word
    last: str  # kind of the last piece
    ev: float
    lm: float
    score: float
    row: int = -1  # the judge row of the whole text, once made
    par: int = ROOT_ROW  # else: a row of an earlier part of the text, and the tokens that follow it
    rest: tuple = ()
    back: tuple = ()  # (previous Hyp, start position, arc, text form): the path
    node: int = 0  # the id of this text in the session's memory (0: the empty message)
    over: bool = False  # the text is too long for the judge's rows: from here on it is only scored roughly
    # The run: the text since the last space before a word. Text glued to it can change its tokens, so the judge
    # reads it as a whole (Decoder._extend). `base` is the judge row of the text before the run, `base_lm` its score.
    run: str = ""
    base: int = ROOT_ROW
    base_lm: float = 0.0
    right: float = 0.0  # in an edit's exact decode: the judge's log-probability of the text after the cursor


def _length(pts) -> float:
    p = np.asarray(pts, dtype=float)[:, :2]
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def _ids(live: list[dict]) -> list[tuple]:
    """Each touch's id (its time at touch-down) and what the user kept of it, for `hold_words`."""
    return [(e.get("t"), e.get("typed")) for e in live]


class Touches:
    """What the lattice needs to know about each touch of a message, worked out once.

    A touch is one of three kinds:
    - a swipe on the letters. A very short one (`slid`) may be a tap that slid, and is read both ways. A swipe
      whose word the user kept (the event's "typed", `kept_word`) is that word only, and never a tap;
    - a letter tap (`is_tap`): a tap on the letters layer, or a slid swipe. `reads[i]` is its reading by the typist's
      tap model, with the hand's drift taken out;
    - a symbol tap (`sym`): a tap on the 123 or #+= layer. `skeys[i]` holds the one key it landed on, as the
      keyboard shows it (TapModel.keys). The offsets measured on fast letter taps are not used: they pushed "/"
      toward ":" ("1/2/3" read as "1:2:3").
    """

    def __init__(self, events: list[dict], tm: TapModel, cfg: dict, after_word: bool = False):
        c = self.cfg = cfg
        self.events, self.n = events, len(events)
        layer = [e.get("layer", "abc") for e in events]
        # The word that the keyboard's strip showed for a swipe that the user kept (the event's "typed"), or None.
        self.kept_word = [(str(e.get("typed") or "") or None) if e["type"] == "swipe" else None for e in events]
        self.slid = [e["type"] == "swipe" and la == "abc" and _length(e["pts"]) < c["slide_max"] and not k
                     for e, la, k in zip(events, layer, self.kept_word)]
        self.is_tap = [(e["type"] != "swipe" and la == "abc") or s for e, la, s in zip(events, layer, self.slid)]
        drift = getattr(tm, "drift", None) or {}  # per touch: how far the hand has wandered there (fit_taps)
        tail = drift[max(drift)] if drift else (0.0, 0.0)  # touches made since the fit: as the last one fitted
        self.reads = [tm.read(e["pts"][0][0] - drift.get(i, tail)[0], e["pts"][0][1] - drift.get(i, tail)[1])
                      if t else None for i, (e, t) in enumerate(zip(events, self.is_tap))]
        self.plain = TapModel(tm.sx, tm.sy, tm.wild, tm.wide)  # the typist's spread, with no offsets
        self.sym = [e["type"] == "tap" and la != "abc" for e, la in zip(events, layer)]
        self.skeys = [self.plain.keys(get_layer(la), *e["pts"][0][:2]) if s else []
                      for e, la, s in zip(events, layer, self.sym)]
        for r, s in zip(self.reads, self.slid):
            if s:  # less likely a tap than a swipe
                r["L"] = r["L"] + np.float32(c["slide"])
                for k in (" ", ",", ".", "key_lp"):
                    r[k] += c["slide"]
        self.shift = [e.get("shift") for e in events]  # the shift key's state when the touch began: None, "once", "lock"
        # The letter that the keyboard showed for a tap whose word the user kept as typed (the event's "typed"), or
        # None. Such a tap is that letter: never a space or a mark, and never part of a lexicon word.
        self.as_typed = [(str(e.get("typed") or "")[:1].lower() or None) if t and e["type"] != "swipe" else None
                         for e, t in zip(events, self.is_tap)]
        # glued[i]: tap i is a letter tapped right before a digit, or before such a letter, with no break between
        # ("c4", "Nf3", "exd5", "mp3"). It is the key that the keyboard showed for it, in the case typed, as a letter
        # that the user kept: a chess square or a model number is no word. The lexicon and the judge made "Nf3" "F3"
        # and "c4" "X4", and the sentence start made "d3" "D3". A tap that may be a space, comma or period by
        # `letter_space_min` is not glued: a space tapped low on the "b" key before "24" stays a space.
        # Letters after a digit stay free: the lexicon fixes a sloppy "1sr" to "1st", and the judge writes "2D".
        self.glued = [False] * self.n
        if c["digit_typed"]:
            abc = get_layer("abc")
            for d in range(self.n):
                if not (self.sym[d] and self.skeys[d] and self.skeys[d][0][0] in DIGITS):
                    continue
                j = d - 1
                while j >= 0 and self.is_tap[j] and events[j]["type"] == "tap" and not self.glued[j]:
                    key, r = abc.nearest(*events[j]["pts"][0][:2]), self.reads[j]
                    if not key.isalpha() or max(self.space_lp(j), r[","], r["."]) >= c["letter_space_min"]:
                        break
                    self.glued[j] = True
                    self.as_typed[j] = self.as_typed[j] or key
                    j -= 1
        # dot[i]: touches i and i + 1 are two quick space taps after a word. They type ". " (one arc covers both),
        # as on iOS.
        # A tap is in one dot at most. With three quick space taps, both pairs passed (the fitted offsets can read
        # the first space as a letter, which ends a word). The pairs share a tap, so no path reached the message's
        # end: the search ran with no pruning, on 5,600 judge tokens, and gave an empty text.
        # The word can be in the field before the message (`after_word`): a cursor move or an edit ends a message,
        # and two spaces after "word" then typed one space.
        self.dot = []
        for i in range(self.n):
            after = (not self.dot[i - 1] and self.word_end(i - 1)) if i > 0 else after_word
            self.dot.append(after and self.clear_space(i) and self.clear_space(i + 1)
                            and events[i + 1]["pts"][0][2] - events[i]["pts"][0][2] <= c["dot_ms"])
        # A dot whose two taps landed on the space bar is the dot's alone (`taken`). Where a tap landed on a letter
        # key and only the hand's fitted offsets read it as a space, the dot is one reading among the others: the
        # tap may be that letter. The "n", "b" and "v" keys sit just above the bar: a word that ended in one lost it.
        self.sure_dot = [d and self.on_space(i) and self.on_space(i + 1) for i, d in enumerate(self.dot)]
        self.taken = {i + d for i in range(self.n) if self.sure_dot[i] for d in (0, 1)}
        # A tap of such a dot that landed off the bar is its letter or half of the period, never a plain space. The
        # judge scores a period but not a space, so "space, space" would beat the period that a missed space meant.
        self.dot_letters = {i + d for i in range(self.n) if self.dot[i] and not self.sure_dot[i] for d in (0, 1)
                            if not self.on_space(i + d)}

    def lone(self, j: int) -> bool:
        """Tap j is a letter tap alone among symbols: no letter tap next to it, and a symbol tap. A clear space tap
        next to it is no letter: in "if x=y then", the "x" read as a space and vanished."""
        t, n = self.is_tap, self.n

        def letter(k: int) -> bool:
            return 0 <= k < n and t[k] and not self.clear_space(k)

        return (t[j] and not letter(j - 1) and not letter(j + 1)
                and ((j > 0 and self.sym[j - 1]) or (j < n - 1 and self.sym[j + 1])))

    def gap_min(self, j: int) -> float:
        """How likely tap j must be a space, comma or period to be read as one. A lone letter among symbols
        was tapped on purpose: read as a space, it would vanish ("x=y" gave "=y")."""
        c = self.cfg
        return c["letter_space_min"] if self.lone(j) and self.reads[j]["key"] not in " ,." else c["space_min"]

    def boundary(self, j: int) -> bool:
        """A word can end before touch j without a missing space."""
        r = self.reads
        return (j >= self.n or not self.is_tap[j] or self.events[j]["type"] == "swipe"
                or (not self.as_typed[j] and max(r[j][" "], r[j][","], r[j]["."]) >= self.gap_min(j)))

    def space_lp(self, j: int) -> float:
        """How likely touch j is a space tap, in any layer (a space in 123 returns to the letters). A letter-layer
        tap also counts where it landed. The offsets measured on letter taps can move a tap at the space bar's
        right end onto ".": "1234" and two quick spaces lost the period."""
        if self.is_tap[j] and self.events[j]["type"] == "tap":
            return max(self.reads[j][" "], self.plain.read(*self.events[j]["pts"][0][:2])[" "])
        return dict(self.skeys[j]).get(" ", -math.inf)

    def clear_space(self, j: int) -> bool:
        return 0 <= j < self.n and self.space_lp(j) > math.log(0.5)

    def on_space(self, j: int) -> bool:
        """Touch j landed on the space bar: the key that the keyboard showed under it."""
        e = self.events[j]
        return get_layer(e.get("layer", "abc")).nearest(*e["pts"][0][:2]) == " "

    def word_end(self, j: int) -> bool:
        """Touch j can end a word: a swipe, or a tap on a letter or a digit."""
        e = self.events[j]
        if e["type"] == "swipe":
            return True
        key = self.reads[j]["key"] if self.is_tap[j] else get_layer(e.get("layer", "abc")).nearest(*e["pts"][0][:2])
        return key.isalnum()


class Decoder:
    def __init__(self, judge: Path | None = None, reader: Path | None = None, device=None, **settings):
        unknown = set(settings) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown settings: {sorted(unknown)}")
        self.cfg = {**DEFAULTS, **settings}
        self.reader = SwipeReader(reader, device=device)  # device: the reader's torch device (default: the best)
        self.lex = self.reader.lex
        self.matcher = TapMatcher(self.lex)
        self.short = get_shorthand()
        self.short_matcher = TapMatcher(self.short.lexicon)
        self._spell_matcher: SpellMatcher | None = None  # made on first use (`spell`)
        self.taps = TapModel()
        if self.cfg["tap_prior"] is not None:
            pr = self.cfg["tap_prior"]
            pr = json.loads(Path(pr).read_text()) if isinstance(pr, (str, Path)) else pr
            if self.cfg["tap_prior_mode"] == "full":
                self.taps = TapModel(pr["sx_keys"], pr["sy_keys"], dx=pr["dx"], dy=pr["dy"], kx=pr["kx"], ky=pr["ky"])
            else:
                self.taps = TapModel(kx=pr["kx"], ky=pr["ky"])
        self.judge = make_judge(judge or DEFAULT_JUDGE)
        self.name = f"reader+{self.judge.name}"
        self.lock = threading.Lock()
        self.abc = get_layer("abc")
        self.fresh_line = False
        self.after_word = False  # the field's text before the message ends in a letter or a digit (Touches)
        self.roots: list[Root] = []  # the texts that the search starts from: the window and its variants
        self.frag_any = False  # a root ends in a word that the first taps may end
        self.cut = ""  # the field's text before the window
        self.keep = False  # the reply's text takes the window's place (a request with a window); else it follows it
        self.right = ""  # an edit's text after the cursor, as the judge reads it after the exact decode's texts
        self.gone: str | None = None  # the word that the user deleted at the cursor (`deleted_cost`)
        self.cut_start = False  # a message right after `cut` starts a sentence
        self.sess: dict | None = None  # the memory of the current typing session
        self.fits: dict[str, tuple[TapModel, int]] = {}  # per session: the typist's tap model, and the taps it saw
        # per session: the last decode's touch ids, and the (position, text, space due) at each start of a word on
        # its best path, then at its end (`hold_words`)
        self.shown: dict[str, tuple[list, list[tuple[int, str, bool]]]] = {}

    # ------------------------------------------------------------------ the lattice
    def lattice(self, events: list[dict], taps: TapModel | None = None, shorthand: bool = False) -> list[list[Arc]]:
        """arcs[i]: the arcs that start at position i, for every position some path can reach.
        With `shorthand`, a run of taps may also be an abbreviation: its expansions become candidates."""
        t = Touches(events, taps or self.taps, self.cfg, self.after_word)
        arcs: list[list[Arc]] = [[] for _ in range(t.n)]
        reach = [False] * (t.n + 1)
        reach[0] = True
        for i, e in enumerate(events):
            if not reach[i]:
                continue
            out = arcs[i]
            if e["type"] == "swipe":
                self._swipe_arcs(t, i, out)
            if t.is_tap[i]:  # a letter tap, or a swipe so short that it may be one
                self._tap_arcs(t, i, out, shorthand)
                if i == 0:
                    for r in self.roots:
                        if r.frag:
                            self._cont_arcs(t, out, r)
            elif e["type"] != "swipe":
                self._symbol_arcs(t, i, out)
            if t.taken:  # a sure dot's two taps are the dot's alone: no word may take one as an extra tap
                out[:] = [a for a in out if a.src == "dot" or not any(i <= j < a.end for j in t.taken)]
            for a in out:
                reach[a.end] = True
        return arcs

    def _swipe_arcs(self, t: Touches, i: int, out: list[Arc]) -> None:
        """A swipe: the reader's candidate words, and the reader's own spelling if it is no lexicon word. A swipe
        that the user kept is its kept word only, in its case forms. It is the one arc over the swipe, so its
        evidence is 0."""
        c = self.cfg
        if t.kept_word[i]:
            w = t.kept_word[i]
            texts, costs = shifted(*forms(w), t.shift[i])
            j = self.lex.index.get(w)
            out.append(Arc(i + 1, "word", texts, 0.0, "swipe", c["oov_logf"] if j is None else self.lex.logf[j], costs))
            return
        cands, spelled = self.reader.candidates(t.events[i]["pts"], top=c["top_swipe"])
        k, b = c["swipe_scale"], c["swipe_prior"]
        for w, ev in cands:
            texts, costs = shifted(*forms(w), t.shift[i])
            lf = self.lex.logf[self.lex.index[w]]
            out.append(Arc(i + 1, "word", texts, k * ev, "swipe", lf, costs, -b * lf))
        if len(spelled) >= 2 and spelled not in self.lex.index and cands:
            # The reader's own spelling stays lit_penalty below its best word, after that word's correction.
            texts, costs = shifted(*forms(spelled), t.shift[i])
            top = -b * self.lex.logf[self.lex.index[cands[0][0]]]
            out.append(Arc(i + 1, "word", texts, k * cands[0][1] - c["lit_penalty"], "swipe", c["oov_logf"], costs,
                           top))

    def _symbol_arcs(self, t: Touches, i: int, out: list[Arc]) -> None:
        """A tap on the 123 or #+= layer: the key it landed on (TapModel.keys), or ". " with the next tap."""
        if t.dot[i]:  # "1234", a space in 123, and a second space: ". ", as on iOS
            out.append(Arc(i + 2, "punct", (".",), t.space_lp(i) + t.space_lp(i + 1), "dot"))
        for rank, (key, lp) in enumerate(t.skeys[i]):
            if key == " ":
                # A space arc, as on the letters. As a character, it gave the judge "1", " ", "and": a token
                # split it rarely sees, where "1", ".", " And" is common. So "1 and" came out "1. And".
                # Only for a tap whose likeliest key is the space bar: the judge does not score a space,
                # so a symbol read as one would vanish at no cost ("So do that!" lost its "!").
                if rank == 0:
                    out.append(Arc(i + 1, "space", ("",), lp, "tap"))
                continue
            kind = "punct" if key in ATTACH else "glue" if key in GLUE else "char"
            out.append(Arc(i + 1, kind, (key,), lp, "tap"))

    def _tap_arcs(self, t: Touches, i: int, out: list[Arc], shorthand: bool) -> None:
        """A letter tap: a space, a comma or a period; and each word that the run of taps from here can start."""
        c, n, reads, shift, is_tap = self.cfg, t.n, t.reads, t.shift, t.is_tap
        r = reads[i]
        if t.as_typed[i]:
            pass  # a letter kept as typed: no space or mark
        else:
            if t.dot[i]:
                out.append(Arc(i + 2, "punct", (".",), r[" "] + t.space_lp(i + 1), "dot"))
            if not t.sure_dot[i] and i not in t.dot_letters and r[" "] >= t.gap_min(i):
                out.append(Arc(i + 1, "space", ("",), r[" "], "tap"))
        for p in "" if t.as_typed[i] else ",.":
            if r[p] >= t.gap_min(i):
                out.append(Arc(i + 1, "punct", (p,), r[p], "tap"))
        T = 1
        while i + T < n and is_tap[i + T] and T < MAX_TAPS:
            T += 1
        L = np.stack([reads[i + k]["L"] for k in range(T)])
        clear = np.array([reads[i + k][" "] > math.log(0.5) for k in range(T)])
        found = self.matcher.words(L, top=c["top_tap"], spaces=clear)
        # A lone letter among symbols is a name ("x=y"), not an abbreviation ("y" for "why").
        short = self.short_matcher.words(L, top=c["top_tap"], spaces=clear) if shorthand and not t.lone(i) else {}
        spelled = self.spell_matcher().words(L, top=c["top_tap"], spaces=clear) if c["spell"] else {}
        lit, lit_ev, joined = "", 0.0, False
        asis = False
        for k in range(1, T + 1):
            j = i + k - 1
            key = t.as_typed[j] or reads[j]["key"]
            lit, lit_ev = (lit + key, lit_ev + reads[j]["key_lp"]) if lit is not None and key.isalpha() else (None, 0.0)
            # A word with a caps-lock tap in it is taken as typed: each tap's likeliest key. It is most often an
            # acronym ("PDFs" too), and the lexicon and the judge pull an acronym to a common word ("HWP" became
            # "HOW", "IBM" "IM"). A lexicon word from a lower-case tap must not run on into caps-lock taps either:
            # "The" over all of "the HWO" beat "The HWO". A word that the user kept as typed is its kept letters.
            asis = asis or bool(t.as_typed[j]) or (c["caps_typed"] and shift[j] == "lock")
            ends_clean = t.boundary(i + k)
            words = [] if asis else found.get(k, [])
            if not ends_clean:  # a missing space: only words that fit well, if allowed at all
                ok = c["split_min"]
                words = [(w, ev) for w, ev in words if ev >= ok and len(w) >= 2][:3] if ok is not None else []
            sp = self._spelled(found.get(k, []), spelled[k]) if ends_clean and not asis and spelled.get(k) else {}
            for w, ev in words:
                texts, costs = shifted(*forms(w), shift[i])
                if sp.get(w, -math.inf) > ev:  # its skeleton fits better than its letters
                    out.append(Arc(i + k, "word", texts, sp.pop(w), "spell", self.lex.logf[self.lex.index[w]], costs))
                else:
                    sp.pop(w, None)
                    out.append(Arc(i + k, "word", texts, ev, "tap", self.lex.logf[self.lex.index[w]], costs))
            if ends_clean:
                for abbr, ev in [] if asis else short.get(k, []):
                    for text, cost, logf in self.short.expand[abbr]:
                        out.append(Arc(i + k, "word", shifted((text,), (0.0,), shift[i])[0], ev + cost, "short",
                                       logf))
                for w, ev in sp.items():  # the words that only their skeleton reaches
                    texts, costs = shifted(*forms(w), shift[i])
                    out.append(Arc(i + k, "word", texts, ev, "spell", self.lex.logf[self.lex.index[w]], costs))
                if lit and lit not in {w for w, _ in words}:
                    # Letters taken as typed keep the case of each tap (a shift inside the word too).
                    typed = "".join(ch.upper() if shift[i + j] else ch for j, ch in enumerate(lit))
                    texts, costs = ((typed,), ()) if any(shift[i:i + k]) or any(t.as_typed[i:i + k]) else forms(lit)
                    out.append(Arc(i + k, "word", texts, lit_ev, "lit", c["oov_logf"], costs,
                                   typed=any(t.glued[i:i + k])))
                joined = joined or bool(lit) or bool(words)
        if not joined and not out:  # nothing leads on from here: take the nearest keys up to the next break
            k, text, ev = 0, "", 0.0
            while i + k < n and is_tap[i + k] and (k == 0 or not t.boundary(i + k)):
                key = reads[i + k]["key"]
                text, ev, k = text + (key.upper() if shift[i + k] else key), ev + reads[i + k]["key_lp"], k + 1
            out.append(Arc(i + k, "word", (text.strip() or ".",), ev, "lit", c["oov_logf"]))

    def _cont_arcs(self, t: Touches, out: list[Arc], root: Root) -> None:
        """The message's first taps may end the word that a root ends in (`Root.frag`). Each lexicon word that starts
        with that word and fits the taps gives an arc of its rest, and so do the tapped letters as typed. Such an arc
        joins the word with no space (`cont`), and only after that root."""
        c, n, reads, shift, F = self.cfg, t.n, t.reads, t.shift, root.frag
        T = 1
        while T < n and t.is_tap[T] and T < MAX_TAPS:
            T += 1
        L = np.stack([reads[k]["L"] for k in range(T)])
        clear = np.array([reads[k][" "] > math.log(0.5) for k in range(T)])
        found = self.matcher.words(L, top=c["top_tap"], spaces=clear, start=F)
        lit, lit_ev, asis = "", 0.0, False
        for k in range(1, T + 1):
            j = k - 1
            key = t.as_typed[j] or reads[j]["key"]
            lit, lit_ev = (lit + key, lit_ev + reads[j]["key_lp"]) if lit is not None and key.isalpha() else (None, 0.0)
            asis = asis or bool(t.as_typed[j]) or (c["caps_typed"] and shift[j] == "lock")
            ends_clean = t.boundary(k)
            words = [] if asis else found.get(k, [])
            if not ends_clean:  # a missing space: only words that fit well, if allowed at all
                ok = c["split_min"]
                words = [(w, ev) for w, ev in words if ev >= ok][:3] if ok is not None else []
            for w, ev in words:
                texts, costs = self._rest_forms(w, shift[0], F)
                if texts:
                    out.append(Arc(k, "word", texts, ev, "tap", self.lex.logf[self.lex.index[w]], costs, cont=True,
                                   root=root.text))
            if ends_clean and lit and (F + lit).lower() not in {w for w, _ in words}:
                typed = "".join(ch.upper() if shift[j] else ch for j, ch in enumerate(lit))
                out.append(Arc(k, "word", (typed,), lit_ev, "lit", c["oov_logf"], typed=any(t.glued[:k]), cont=True,
                               root=root.text))

    def _rest_forms(self, w: str, shift, F: str) -> tuple[tuple, tuple]:
        """The forms of lexicon word `w` after the fragment `F`, and their costs: the rests of the forms that write
        the fragment as the field has it, else the rest of the commonest form. The fragment is in the field, so its
        case costs nothing. A shift on the first tap works on the rest."""
        if len(w) <= len(F) or not w.startswith(F.lower()):
            return (), ()
        texts, costs = forms(w)
        best: dict[str, float] = {}
        for x, cost in zip(texts, costs):
            if x[:len(F)] == F:
                best[x[len(F):]] = min(best.get(x[len(F):], cost), cost)
        if not best:
            best = {texts[0][len(F):]: 0.0}
        lo = min(best.values())
        items = sorted(best.items(), key=lambda kv: kv[1])  # the cheapest first, as `shifted` orders them
        return shifted(tuple(w for w, _ in items), tuple(v - lo for _, v in items), shift)

    def spell_matcher(self) -> SpellMatcher:
        if self._spell_matcher is None:
            self._spell_matcher = SpellMatcher(Lexicon(words=self.lex.words, logf=self.lex.logf, spell=skeleton))
        return self._spell_matcher

    def _spelled(self, found: list, spelled: list) -> dict[str, float]:
        """{word: evidence} for the spelling arcs of a run of taps (`spell`): none unless some word's skeleton fits
        `spell_gap` better than any word's letters; else the `spell_top` best words of `spell_min` letters or more by
        skeleton, at `spell_cost` below their skeleton fit, and `spell_new` lower if the letters did not find them.
        A word that the letters found keeps the better of its two fits (_tap_arcs)."""
        c = self.cfg
        if max(ev for _, ev in spelled) < max((ev for _, ev in found), default=DEAD) + c["spell_gap"]:
            return {}
        have = {w for w, _ in found}
        out: dict[str, float] = {}
        for w, ev in spelled:
            if len(w) >= c["spell_min"]:
                out[w] = ev + c["spell_cost"] + (0.0 if w in have else c["spell_new"])
                if len(out) == c["spell_top"]:
                    break
        return out

    def _cost(self, a: Arc, s: int, i: int, lit: float = 0.0) -> tuple[float, int]:
        """An arc's score by evidence and word frequency alone, from state `s` (is a space due), and the state after.
        `lit` is added to a word kept as typed."""
        c = self.cfg
        if a.kind == "space" or a.src == "dot":  # the dot's second tap is the space after the period
            return a.ev, 1
        if a.kind == "word":
            gap = c["nospace"] if (a.src != "swipe" and not a.cont and not s and (i > 0 or self.frag_any)) else 0.0
            return a.ev + gap + c["unigram"] * a.logf + (lit if a.src == "lit" else 0.0), 1 if a.src == "swipe" else 0
        return a.ev, 0

    def _forward(self, arcs: list[list[Arc]], lit: float = 0.0):
        """Best score to reach each (position, space due), and the arc that got there."""
        n, NEG = len(arcs), -1e18
        fwd = [[NEG, NEG] for _ in range(n + 1)]
        back = [[None, None] for _ in range(n + 1)]
        fwd[0][1] = 0.0
        for i in range(n):
            for s in (0, 1):
                if fwd[i][s] <= NEG:
                    continue
                for a in arcs[i]:
                    v, s2 = self._cost(a, s, i, lit)
                    if fwd[i][s] + v > fwd[a.end][s2]:
                        fwd[a.end][s2] = fwd[i][s] + v
                        back[a.end][s2] = (i, s, a)
        return fwd, back

    def best_path(self, arcs: list[list[Arc]]) -> list[tuple[int, Arc]]:
        """The best path by evidence and word frequency alone (no judge): [(start position, arc)]."""
        fwd, back = self._forward(arcs)
        n = len(arcs)
        s = 0 if fwd[n][0] >= fwd[n][1] else 1
        path, pos = [], n
        while pos > 0 and back[pos][s] is not None:
            i, s0, a = back[pos][s]
            path.append((i, a))
            pos, s = i, s0
        return path[::-1]

    def prune(self, arcs: list[list[Arc]]) -> list[list[Arc]]:
        """Drop the arcs that are not on any path within `margin` of the best one, by evidence and word frequency.
        States are (position, space due); a tapped word that follows with no space due pays `nospace`. A second pass
        with the words kept as typed made costlier (`lit_prune`) keeps more arcs; it drops none. If no path reaches
        the end, all arcs stay."""
        kept = self._prune_path(arcs)
        return arcs if kept is None else kept

    def _prune_path(self, arcs: list[list[Arc]]) -> list[list[Arc]] | None:
        """`prune`, or None if no path reaches the end."""
        keep = self._near_best(arcs, 0.0)
        if keep is None:
            return None
        if self.cfg["lit_prune"] is not None:
            more = self._near_best(arcs, self.cfg["lit_prune"])
            if more is not None:
                keep = [k | m for k, m in zip(keep, more)]
        return [[a for j, a in enumerate(row) if j in keep[i]] for i, row in enumerate(arcs)]

    def _near_best(self, arcs: list[list[Arc]], lit: float) -> list[set[int]] | None:
        """For each position, the arcs on a path within `margin` of the best one, by index; None if no path."""
        c = self.cfg
        n, NEG = len(arcs), -1e18
        fwd, _ = self._forward(arcs, lit)
        bwd = [[NEG, NEG] for _ in range(n + 1)]
        bwd[n] = [0.0, 0.0]
        for i in range(n - 1, -1, -1):
            for s in (0, 1):
                for a in arcs[i]:
                    v, s2 = self._cost(a, s, i, lit)
                    if v + bwd[a.end][s2] > bwd[i][s]:
                        bwd[i][s] = v + bwd[a.end][s2]
        best = max(fwd[n])
        if best <= NEG:
            return None
        kept: list[set[int]] = [set() for _ in range(n)]
        for i in range(n):
            for j, a in enumerate(arcs[i]):
                for s in (0, 1):
                    v, s2 = self._cost(a, s, i, lit)
                    if fwd[i][s] + v + bwd[a.end][s2] >= best - c["margin"]:
                        kept[i].add(j)
                        break
        return kept

    # ------------------------------------------------------------------ the typist's tap offset and spread
    def _measure(self, events: list[dict], path: list[tuple[int, Arc]]) -> TapModel | None:
        """Where this typist's taps land, measured against the words of `path`: the usual offset from the key
        centres (sideways, and down per row), the spread, and the drift: how the offset wanders along the message
        (a hand typing fast from memory shifts as it goes). None if the path has too few clear taps."""
        c, abc = self.cfg, self.abc
        rows = []  # (sideways miss or nan, downward miss, key row, touch index)
        for i, a in path:
            if a.kind == "word" and a.src == "tap":
                ls = [ch.lower() for ch in a.texts[0] if ch.isalpha()]  # a shifted word starts with a capital
                if len(ls) == a.end - i:  # one tap per letter: no left-out or extra taps
                    for j, ch in enumerate(ls):
                        x, y = events[i + j]["pts"][0][:2]
                        cx, cy = abc.center[ch]
                        cx, cy = cx + self.taps.koff[ch][0], cy + self.taps.koff[ch][1]  # the prior's key centre
                        rows.append((x - cx, y - cy, int(cy), i + j))
            elif a.kind == "space" or a.src == "dot":
                for j in range(i, a.end):  # a dot arc covers two space taps
                    rows.append((np.nan, events[j]["pts"][0][1] - 3.5, 3, j))
        r = np.array(rows) if rows else np.zeros((0, 4))
        letters = ~np.isnan(r[:, 0])
        side = r[letters, 0]
        if len(side) < c["fit_min"]:
            return None
        n = len(side)
        shrink = n / (n + 4.0)  # few taps: stay near no offset
        base = self.taps  # the prior: no offsets, unless the user's own tap prior is set
        dx = base.dx + (float(np.median(side)) - base.dx) * shrink
        down = float(np.median(r[:, 1]))
        dy = []
        for row in range(4):
            v = r[r[:, 2] == row, 1]
            m = (len(v) * float(np.median(v)) + 3 * down) / (len(v) + 3) if len(v) else down
            dy.append(base.dy[row] + (m - base.dy[row]) * shrink)
        rest_x = side - dx
        rest_y = r[:, 1] - np.array(dy)[r[:, 2].astype(int)]
        tm_drift = {}
        if c["drift_tau"]:  # a smooth curve through what the offsets leave over, along the message
            at = r[:, 3]
            for j in range(len(events)):
                w = np.exp(-0.5 * ((at - j) / c["drift_tau"]) ** 2)
                wx = w[letters]
                ex = float((wx * rest_x).sum() / (wx.sum() + c["drift_shrink"]))
                ey = float((w * rest_y).sum() / (w.sum() + c["drift_shrink"]))
                tm_drift[j] = (ex, ey)
            rest_x = rest_x - np.array([tm_drift[int(k)][0] for k in at[letters]])
            rest_y = rest_y - np.array([tm_drift[int(k)][1] for k in at])
        mad = lambda v: 1.4826 * float(np.median(np.abs(v)))  # noqa: E731
        sx = (n * min(0.45, max(0.2, mad(rest_x))) + 10 * base.sx) / (n + 10)
        sy = (n * min(0.42, max(0.18, mad(rest_y))) + 10 * base.sy) / (n + 10)
        tm = TapModel(sx, sy, base.wild, base.wide, dx, dy, base.kx, base.ky)
        tm.drift = tm_drift
        return tm

    def fit_taps(self, events: list[dict], shorthand: bool = False, start: TapModel | None = None) -> tuple[TapModel, list[list[Arc]]]:
        """The tap model for this typist, and the lattice built with it. It starts from `start` (or no offset),
        reads the message, measures where the taps landed against that reading, and reads again."""
        tm = start or self.taps
        for rnd in range(self.cfg["fit_rounds"] + 1):
            arcs = self.lattice(events, tm, shorthand)
            if rnd == self.cfg["fit_rounds"]:
                break
            new = self._measure(events, self.best_path(arcs))
            if new is None:
                break
            old_drift, new_drift = getattr(tm, "drift", None) or {}, new.drift
            moved = max([abs(a - b) for k, v in new_drift.items() for a, b in zip(v, old_drift.get(k, (0.0, 0.0)))] or [0.0])
            if (abs(new.dx - tm.dx) < 0.04 and max(abs(a - b) for a, b in zip(new.dy, tm.dy)) < 0.04
                    and abs(new.sx - tm.sx) < 0.03 and abs(new.sy - tm.sy) < 0.03 and moved < 0.06):
                break
            tm = new
        return tm, arcs

    # ------------------------------------------------------------------ the search
    @staticmethod
    def prompt(context: list[dict], before: str = "", header: str = DEFAULTS["header"]) -> str:
        """What the judge reads before the message: the conversation, then `before`, the text already in the field.
        The keyboard sends only the end of that text, so a cut first word is dropped."""
        lines = [f"{'me' if m['who'] == 'me' else 'them'}: {m['text']}" for m in context[-6:]]
        if len(before) >= 60 and " " in before:
            before = before.split(" ", 1)[1]
        before = before.strip(" \t")
        before = before.rstrip() + "\n" if before.endswith("\n") else before  # a new line stays a new line
        return header + "\n".join(lines + ["me:" + (" " + before if before.strip() else "")])

    def _join(self, h: Hyp, a: Arc) -> tuple[str, float, bool]:
        """How arc `a` joins hypothesis `h`: (the separator, the extra penalty, is a space due after it)."""
        if a.kind == "word":
            if a.cont:  # the rest of the field's word
                return ("", 0.0, False)
            if a.src == "swipe" or not h.text:
                return (" " if h.text or not self.fresh_line else "", 0.0, a.src == "swipe")
            if h.space or h.last in ("punct",):
                return (" ", 0.0, False)
            if h.last == "word":  # two tapped words with no space typed between them
                return (" ", self.cfg["nospace"], False)
            return ("", 0.0, False)  # after a digit or an apostrophe: as typed
        if a.kind in ("punct", "glue"):
            return ("", 0.0, False)
        return (" " if (h.space or (not h.text and not self.fresh_line)) else "", 0.0, False)  # a digit or symbol

    def _extend(self, h: Hyp, piece: str) -> tuple[list[int], int, float, tuple[str, int, float]]:
        """The judge's tokens for `piece` after hypothesis `h`: (the tokens, the row they follow, that row's score,
        the new text's (run, base, base_lm)).

        The judge must read a text in its tokenizer's own tokens. Tokens that the tokenizer never writes for a text
        score low: SmolLM2 writes " don't" as " don", "'t", and fed " don", "'", "t" it scored "I don't know" 10 nats
        lower. In a byte-level BPE tokenizer, a space before a word starts a new piece of text that no later text
        joins (tests/test_tokens.py checks this for the judge). So a piece that starts that way starts a new run. Any other
        piece is glued to the run, and the run is tokenized as a whole. Most often the run's tokens stay and the
        piece's tokens follow them ("word" then "."). Where the tokenizer merges across the join, the whole run is
        fed again from the row before it."""
        J = self.judge
        if piece[:1] == " " and not piece[1:2].isspace():
            return J.tokens(piece), h.row, h.lm, (piece, h.row, h.lm)
        run = h.run + piece
        whole, had = J.tokens(run), J.tokens(h.run)
        if whole[: len(had)] == had:
            return whole[len(had):], h.row, h.lm, (run, h.base, h.base_lm)
        return whole, h.base, h.base_lm, (run, h.base, h.base_lm)

    def _read_right(self, beam: list[Hyp], ref, unref) -> list[Hyp]:
        """The beam at the end of an edit, each text scored again with the text after the cursor (`right`) read after
        it, best first. One batched judge pass; the rows it makes are released."""
        J, lam = self.judge, self.cfg["lam"]
        todo = [h for h in beam if h.row < 0 and not h.over]
        if todo:
            for h, r in zip(todo, J.feed([h.par for h in todo], [list(h.rest) for h in todo])[0]):
                unref(h.par)
                h.row = r
                ref(r)
        jobs, out = [], []
        for h in beam:
            piece = self.right
            if h.space and not piece[:1].isspace():
                piece = " " + piece
            if h.over:
                out.append((h, self.cfg["rough_token"] * len(J.tokens(piece))))
                continue
            toks, row, lm, _ = self._extend(h, piece)
            if not toks or len(toks) > J.room(row):
                out.append((h, self.cfg["rough_token"] * len(J.tokens(piece))))
                continue
            jobs.append((h, toks, row, lm))
        if jobs:
            rows, later = J.feed([j[2] for j in jobs], [j[1] for j in jobs])
            first = J.next_logp([j[2] for j in jobs], [j[1][0] for j in jobs])
            J.release(rows)
            for (h, toks, row, lm), v, lps in zip(jobs, first, later):
                out.append((h, lm + float(v) + sum(lps) - h.lm))
        got = [replace(h, score=h.score + lam * gain, right=gain) for h, gain in out]
        return sorted(got, key=lambda h: -h.score)

    def search(self, arcs: list[list[Arc]], sess: dict | None = None, final: bool = True,
               held: tuple[int, str, bool] | None = None) -> Hyp | None:
        """Beam search over the lattice. At each position, each (hypothesis, arc, form) is a candidate. Its first
        token's score is free (the hypothesis's row has it); each later token costs a judge step. A candidate
        gets more steps only while it can still reach the best BEAM of its target position. The leaders get their
        own judge row in the same batched steps. A hypothesis that makes a beam with no row yet gets one when the
        search reaches its position, so a row is made only for a hypothesis that survives. The judge reads each text
        in its tokenizer's own tokens (`_extend`). A hypothesis holds the row before its run too, for text glued on.

        With a session (`sess`), the work is remembered between decodes of a growing message: the judge's score of
        each piece of text after each hypothesis, and the judge rows of the hypotheses that made a beam. A decode
        after one more touch then only pays for what that touch changed.

        Unless `final`, a word that is still being tapped (it ends at the end of the message) is scored roughly:
        its first token exactly, a flat guess for the rest. The next tap would throw exact work away.

        `held` = (position q, text, space due): the search keeps at q only the hypothesis with that text
        (`hold_words`). No arc may cross q. If no hypothesis at q has the text, the search gives None."""
        c, J = self.cfg, self.judge
        n, B, lam = len(arcs), (c["beam"] if final or not c["beam_typing"] else c["beam_typing"]), c["lam"]
        pending: list[dict] = [{} for _ in range(n + 1)]  # per position: (text, space due) -> Hyp
        refs: dict[int, int] = sess["refs"] if sess else {}  # judge row -> its holders (hypotheses, the session)
        intern, lp_memo, row_memo = (sess["intern"], sess["lp"], sess["rows"]) if sess else ({}, {}, {})
        touched: set[int] = set()

        def ref(r: int) -> None:
            if r != ROOT_ROW:
                refs[r] = refs.get(r, 0) + 1

        def hold(h: Hyp) -> Hyp:
            ref(h.row if h.row >= 0 else h.par)
            ref(h.base)
            return h

        def unref(r: int) -> None:
            if r != ROOT_ROW:
                refs[r] -= 1
                if not refs[r]:
                    del refs[r]
                    J.release([r])

        def drop(h: Hyp) -> None:
            unref(h.row if h.row >= 0 else h.par)
            unref(h.base)

        def remember(h: Hyp) -> None:
            """The session keeps the judge row of a hypothesis that made a beam."""
            if sess is not None and h.row > ROOT_ROW and h.node not in row_memo:
                row_memo[h.node] = h.row
                refs[h.row] = refs.get(h.row, 0) + 1

        def add(pos: int, h: Hyp) -> None:
            """Keep the best BEAM distinct texts per position."""
            slot, key = pending[pos], (h.text, h.space)
            old = slot.get(key)
            if old is not None:
                if old.score >= h.score:
                    return drop(hold(h))
                drop(old)
            slot[key] = hold(h)
            if len(slot) > B:
                worst = min(slot, key=lambda k: slot[k].score)
                drop(slot.pop(worst))

        for r in self.roots or [Root("", "", 0.0, False, "")]:
            if not r.text:
                add(0, Hyp("", False, "", -r.cost, 0.0, -r.cost, row=ROOT_ROW))
                continue
            # Every text starts with the root: the end of the field before the cursor, as it is or changed.
            key = ("root", r.piece)
            node = intern.get(key)
            if node is None:
                node = intern[key] = len(intern) + 1
            row, lm = row_memo.get(node), lp_memo.get(key)
            if row is None or lm is None:
                toks = J.tokens(r.piece)
                rows, later = J.feed([ROOT_ROW], [toks])
                row, lm = rows[0], float(J.next_logp([ROOT_ROW], [toks[0]])[0]) + sum(later[0])
                refs[row] = refs.get(row, 0)  # the root holds it from `add` on
                lp_memo[key] = lm
            # After a digit, a tapped word joins as typed ("70" and "k" give "70k"), as the keyboard writes it.
            last = "digit" if r.text[-1].isdigit() else "word" if r.text[-1].isalnum() else "punct"
            add(0, Hyp(r.text, r.space, last, -r.cost, lm, -r.cost + lam * lm, row=row, node=node, run=r.piece))
        for i in range(n + 1):
            beam = sorted(pending[i].values(), key=lambda h: -h.score)
            pending[i] = {}
            if held is not None and i == held[0]:  # no arc crosses q, so the positions after q are still empty
                keep = next((h for h in beam if h.text == held[1] and h.space == held[2]), None)
                for h in beam:
                    if h is not keep:
                        drop(h)
                if keep is None:
                    return None
                beam = [keep]
            if i == n:
                if final and self.right and beam:
                    beam = self._read_right(beam, ref, unref)
                for h in beam:
                    drop(h)
                if sess is not None:  # forget the rows this decode did not use
                    for node in [k for k in row_memo if k not in touched]:
                        unref(row_memo.pop(node))
                    if len(lp_memo) > 200_000:
                        lp_memo.clear()
                return beam[0] if beam else Hyp("", False, "", 0.0, 0.0, -1e18)
            if not beam or not arcs[i]:
                for h in beam:
                    drop(h)
                continue
            if any(a.kind != "space" for a in arcs[i]):
                todo = [h for h in beam if h.row < 0 and not h.over]
                if todo:  # rows for the beam's hypotheses that have none yet (one batched pass)
                    for h, r in zip(todo, J.feed([h.par for h in todo], [list(h.rest) for h in todo])[0]):
                        unref(h.par)
                        h.row = r
                        ref(r)
            for h in beam:
                touched.add(h.node)
                remember(h)
            # Candidates: [0 hyp, 1 arc, 2 form, 3 tokens, 4 separator, 5 evidence, 6 space due, 7 lm, 8 row,
            #              9 tokens fed, 10 tokens scored, 11 the row is the candidate's own, 12 node id, 13 rough,
            #              14 (run, base, base_lm)]. The tokens follow row 8, whose score starts lm 7.
            by_end: dict[int, list] = {}
            fresh = []
            for h in beam:
                for a in arcs[i]:
                    if a.kind == "space":
                        add(a.end, Hyp(h.text, True, h.last, h.ev + a.ev, h.lm, h.ev + a.ev + lam * h.lm,
                                       row=h.row, par=h.par, rest=h.rest, back=h.back, node=h.node, over=h.over,
                                       run=h.run, base=h.base, base_lm=h.base_lm))
                        continue
                    if a.cont and h.text != a.root:  # the rest of another root's word
                        continue
                    sep, pen, due = self._join(h, a)
                    texts, costs = a.texts, a.costs
                    if a.kind == "word" and not a.typed:
                        s = h.text + sep  # the judge reads each message as the start of a text
                        if not s.strip() or (s[-1:].isspace() and starts_sentence(s)):
                            texts, costs = sentence_forms(texts, costs)
                    gone = self.gone if a.kind == "word" and not a.typed else None
                    start = bool(gone) and not a.cont and (starts_sentence(h.text + sep) if h.text.strip()
                                                           else self.cut_start)
                    for f, form in enumerate(texts):
                        ev = h.ev + a.ev + a.prior + pen - (c["case_weight"] * costs[f] if costs else 0.0)
                        if gone:  # the user just deleted this word here: giving it back costs `deleted_cost`
                            shown = (fragment(h.text) + form) if a.cont else (form[:1].upper() + form[1:] if start else form)
                            if shown == gone:
                                ev -= c["deleted_cost"]
                        piece = sep + form
                        if not J.tokens(piece):
                            continue
                        if not h.over:
                            toks, row, lm, run = self._extend(h, piece)
                        if h.over or len(toks) > J.room(row):  # past the judge's reach: a flat guess per token
                            lm = h.lm + c["rough_token"] * len(J.tokens(piece))
                            add(a.end, Hyp(h.text + piece, due, a.kind, ev, lm,
                                           ev + lam * lm, row=h.row, par=h.par, rest=h.rest,
                                           back=(h, i, a, form), node=h.node, over=True,
                                           run=h.run, base=h.base, base_lm=h.base_lm))
                            continue
                        key = (h.node, piece)
                        node = intern.get(key)
                        if node is None:
                            node = intern[key] = len(intern) + 1
                        x = [h, a, form, toks, sep, ev, due, lm, row, 0, 1, False, node, False, run]
                        known = lp_memo.get(key)
                        if known is None:
                            fresh.append(x)
                            if not final and a.end == n and a.src != "swipe" and a.kind == "word":
                                x[13] = True  # a word still being tapped: a rough score will do
                        else:  # scored in an earlier decode of this session
                            x[7], x[10] = h.lm + known, len(toks)
                            row = row_memo.get(node)
                            if row is not None:
                                x[8], x[9] = row, len(toks)
                        by_end.setdefault(a.end, []).append(x)
            if fresh:
                lp = J.next_logp([x[8] for x in fresh], [x[3][0] for x in fresh])
                for x, v in zip(fresh, lp):
                    x[7] += float(v)
                    if x[13]:
                        x[7] += c["rough_token"] * (len(x[3]) - 1)
                        x[10] = len(x[3])
            for rnd in range(c["rounds"]):
                feed, ride = [], []
                for end, xs in by_end.items():
                    xs.sort(key=lambda x: -(x[5] + lam * x[7]))  # an upper bound until every token is scored
                    for x in xs[6 * B:]:  # too far down to matter
                        if x[11]:
                            J.release([x[8]])
                    del xs[6 * B:]
                    lead = xs[:B]
                    if any(x[10] < len(x[3]) for x in lead):  # the best B are not settled: finish the front runners
                        feed += [x for x in xs[: 3 * B] if x[10] < len(x[3])]
                    if end < n:  # a leader's own row (at the end of the message nothing follows yet)
                        ride += [x for x in lead if x[9] < len(x[3]) and x[10] == len(x[3])]
                if not feed:
                    break
                # Rows ride along with a race, never in a pass of their own. Many leaders lose their place in the
                # beam to words from other start positions; a leader that survives without a row gets one when
                # the search reaches its end (`todo` above). Else the same rows were made again at every touch.
                feed += ride
                rows, later = J.feed([x[8] for x in feed], [x[3][x[9]:] for x in feed])
                for x, r, lps in zip(feed, rows, later):
                    if x[11]:
                        J.release([x[8]])  # the candidate's earlier row
                    if x[10] < len(x[3]):  # its later tokens are now scored
                        x[7] += sum(lps[x[10] - x[9] - 1:])
                        x[10] = len(x[3])
                    x[8], x[9], x[11] = r, len(x[3]), True
            for end, xs in by_end.items():
                xs.sort(key=lambda x: (x[10] < len(x[3]), -(x[5] + lam * x[7])))  # fully scored ones first
                for k, x in enumerate(xs):
                    h, a, form, toks, sep, ev, due, lm, row, fed, scored, own, node, rough, (run, base, base_lm) = x
                    if scored == len(toks) and sess is not None and not rough:
                        lp_memo[(h.node, sep + form)] = lm - h.lm
                    if k < B and scored == len(toks):
                        made = fed == len(toks)
                        nh = Hyp(h.text + sep + form, due, a.kind, ev, lm, ev + lam * lm, row=row if made else -1,
                                 par=row, rest=tuple(toks[fed:]), back=(h, i, a, form), node=node,
                                 run=run, base=base, base_lm=base_lm)
                        if own:  # the candidate's own row becomes the hypothesis's
                            refs[row] = refs.get(row, 0)
                        add(end, nh)
                    elif own:
                        J.release([row])
            for h in beam:
                drop(h)
        raise AssertionError("unreachable")

    # ------------------------------------------------------------------ the public call
    def _lattice_for(self, live: list[dict], shorthand: bool, session: str | None, final: bool) -> list[list[Arc]]:
        """The lattice, built with this typist's tap model. With no session, the model is fitted to the message.
        A session keeps its fit: while typing it is refitted only every `fit_every` taps, and a new message
        starts from the last one's offsets and spread."""
        c = self.cfg
        taps = sum(e["type"] != "swipe" for e in live)
        kept = self.fits.get(session) if session else None
        if kept is not None and not final and 0 <= taps - kept[1] < c["fit_every"]:
            return self.lattice(live, kept[0], shorthand)
        start = None
        if kept is not None:
            start = kept[0]
            if taps < kept[1]:  # a new message: keep the typist's offsets and spread, not the old drift
                start = TapModel(start.sx, start.sy, start.wild, start.wide, start.dx, start.dy, start.kx, start.ky)
        tm, arcs = self.fit_taps(live, shorthand, start)
        if session:
            self.fits.pop(session, None)
            self.fits[session] = (tm, taps)
            while len(self.fits) > 8:
                self.fits.pop(next(iter(self.fits)))
        return arcs

    def swipe_words(self, events: list[dict]) -> list[str]:
        """Each swipe's best word on its own, in order, for the swipes that are not deleted."""
        out = []
        for e in events:
            if e["type"] == "swipe" and not e.get("deleted"):
                with self.lock:
                    cands, spelled = self.reader.candidates(e["pts"], top=self.cfg["top_swipe"])
                out.append(cands[0][0] if cands else spelled)
        return out

    def literal(self, events: list[dict], swipes: list[str] | None = None) -> str:
        """The plain reading, shown under the decode: each tap's nearest key, each swipe's best word on its own
        (`swipes`, from swipe_words, if the caller has them)."""
        out = ""
        words = iter(swipes if swipes is not None else self.swipe_words(events))
        for e in events:
            if e.get("deleted"):
                continue
            if e["type"] == "swipe":
                out += ("" if not out or out.endswith(" ") else " ") + next(words) + " "
            else:
                key = get_layer(e.get("layer", "abc")).nearest(*e["pts"][0][:2])
                if not (key == " " and out.endswith(" ")):  # a space right after a swipe is already there
                    out += key.upper() if e.get("shift") else key
        return out

    def _hold(self, live: list[dict], session: str) -> tuple[int, str, bool] | None:
        """Where a rough decode keeps the session's last decode (`hold_words`): (position, text, space due), or None.
        It holds only after a letter tap, at the last start of a word on the last decode's path that is not after the
        first of the message's trailing letter taps. The touches before it must be the same touches, each kept or
        not as before: a word that the user just kept or gave back is decoded again."""
        kept = self.shown.get(session)
        ids = _ids(live)
        if kept is None or any(e.get("t") is None for e in live):
            return None
        p = self._run_start(live)
        old, nodes = kept
        at = [nd for nd in nodes if 0 < nd[0] <= min(p, len(old))]
        if p == len(live) or not at:
            return None
        q, text, space = max(at, key=lambda nd: nd[0])
        return (q, text, space) if old[:q] == ids[:q] else None

    def _remember_shown(self, session: str, live: list[dict], best: Hyp) -> None:
        nodes, h = [(len(live), best.text, best.space)], best
        while h.back:
            prev, start, _, _ = h.back
            nodes.append((start, prev.text, prev.space))
            h = prev
        self.shown.pop(session, None)
        self.shown[session] = (_ids(live), nodes[::-1])
        while len(self.shown) > 8:
            self.shown.pop(next(iter(self.shown)))

    def _session(self, session: str | None) -> dict | None:
        """The memory of one typing session. A new session, a new prompt or a new `frag` starts it afresh."""
        J = self.judge
        if session is None:
            return None
        if (self.sess is None or self.sess["id"] != session or self.sess["epoch"] != J.epoch
                or self.sess["frag"] != self.root_key  # the texts start from other text of the field
                or len(self.sess["intern"]) > 300_000):  # a very long session: start its memory over
            self._forget()
            self.sess = {"id": session, "epoch": J.epoch, "frag": self.root_key, "refs": {}, "intern": {}, "lp": {},
                         "rows": {}}
        return self.sess

    def _empty_pool(self, context: list[dict], before: str) -> None:
        self.sess = None
        self.judge.prompt_text = None
        self.judge.set_prompt(self.prompt(context, before if self.cfg["use_before"] else "", self.cfg["header"]))

    def _forget(self) -> None:
        if self.sess is not None and self.sess["epoch"] == self.judge.epoch:
            self.judge.release(list(self.sess["rows"].values()))  # a new prompt has already emptied the pool
        self.sess = None

    def decode(self, events: list[dict], context: list[dict], shorthand: bool, session: str | None = None,
               final: bool = True, before: str = "", after: str = "", deleted: str = "") -> dict:
        """Decode the whole message. `session` names a typing session whose work is remembered between calls.
        `final` false means the user is still typing: the word in progress is then only scored roughly. `before` is
        the text before the message in the field (the iOS keyboard sends it): the message's first word gets a
        capital only when it starts a sentence.

        An edit (kb/edits.py) also sends `after`, the text after the cursor, and `deleted`, what the user deleted at
        the cursor. Its reply's `back` is the number of characters at the end of `before` that `text` takes the
        place of, and `text` is exact: the keyboard puts no space of its own before it. Any other reply's text
        follows `before` (and the field's last word, which the first taps may end), and has no `back`."""
        t0 = time.perf_counter()
        live = [e for e in events if not e.get("deleted")]
        c = self.cfg
        edit = bool(c["edits"] and live and is_edit(after, deleted))
        win = window(before, after, deleted) if edit else (fragment(before) if c["word_end"] and live else "")
        cut = before[:len(before) - len(win)]  # the text before the message, without the window
        with self.lock:
            use = cut if c["use_before"] else ""
            # The message starts a line of the field: the judge then reads its first word with no space before it.
            self.fresh_line = c["use_before"] and use.rstrip(" \t").endswith("\n")
            self.after_word = before[-1:].isalnum()
            glued = self.fresh_line or (use.strip(" \t") != "" and not use[-1:].isspace())  # "(word" has no space
            self.roots = []
            # The cut variant comes after the lattice, which tells whether the taps spell the cut word again.
            for text, cost in variants(win, after, deleted, False, c) if edit else [(win, 0.0)]:
                body = text.rstrip(" \t")
                space = body != text
                self.roots.append(Root(body, body if glued or not body else " " + body, cost, space,
                                       fragment(body) if c["word_end"] and not space else ""))
            self.frag_any = any(r.frag for r in self.roots)
            self.root_key = tuple(r.piece for r in self.roots)
            self.cut, self.cut_start = cut, starts_sentence(cut)
            self.right = right_piece(after, c["after_words"]) if edit else ""
            self.gone = deleted_word(deleted) if edit else None
            self.judge.set_prompt(self.prompt(context, use, c["header"]))
            passes = self.judge.passes
            lat = self._lattice_for(live, shorthand, session, final)
            if edit and win[-1:].isalpha():  # a cut word typed again from its start (kb/edits.py, variants)
                word = win.lower()
                again = any(a.kind == "word" and not a.cont and a.texts[0].lower().startswith(word) for a in lat[0])
                if again and len(variants(win, after, deleted, True, c)) > len(self.roots):
                    self.roots.append(Root("", "", 0.0, False, ""))
                    self.root_key = tuple(r.piece for r in self.roots)
            t1 = time.perf_counter()
            hold = self._hold(live, session) if session and not final and self.cfg["hold_words"] else None

            def run(sess: dict | None) -> tuple[Hyp, list[list[Arc]], str | None]:
                if hold is not None:  # no word crosses the hold point, so the pruning keeps paths through it
                    q = hold[0]
                    cut = self._prune_path([[a for a in lat[i] if a.end <= q] if i < q else lat[i] for i in range(len(lat))])
                    # No path, if a word must cross q (". " over two quick spaces). Unpruned, the held search ran
                    # over every dead-end arc before it failed: 182 judge passes on the phone.
                    if cut is not None:
                        h = self.search(cut, sess, final, hold)
                        if h is not None and h.score > -1e17:
                            return h, cut, "kept"
                arcs = self.prune(lat)  # no path through the hold, the held text fell out of the beam, or no hold
                return self.search(arcs, sess, final), arcs, None if hold is None else "lost"

            try:
                best, arcs, held = run(self._session(session))
            except RuntimeError:
                # The judge pool is full. Start the session's memory over, and keep the session: a plain decode
                # here left the next touch to fill the pool again, so each touch of a long message took 10 s.
                self._empty_pool(context, cut)
                try:
                    best, arcs, held = run(self._session(session))
                except RuntimeError:  # one decode alone fills the pool: decode with no memory
                    self._empty_pool(context, cut)
                    try:
                        best, arcs, held = run(None)
                    except RuntimeError:  # too big even alone: leave an empty pool for the next decode
                        self._empty_pool(context, cut)
                        raise
            passes = self.judge.passes - passes
            if session:
                self._remember_shown(session, live, best)
            roots = self.roots
        words, first, h = [], None, best
        while h.back:
            prev, start, arc, form = h.back
            if arc.kind == "word":
                others = [a.texts[0] for a in arcs[start] if a.end == arc.end and a.kind == "word" and a.cont == arc.cont
                          and a.texts[0] != arc.texts[0]]
                words.append({"text": form, "alts": others[:5]})
                first = (arc.texts[0], form)
            h = prev
        root = next((r for r in roots if r.text == h.text), None) or Root("", "", 0.0, False, "")
        text = self._finish(best.text, first, cut, root)
        out = {"text": text, "score": best.score, "model": self.name, "ms": round(1000 * (time.perf_counter() - t0)),
               "lattice_ms": round(1000 * (t1 - t0)), "passes": passes, "words": words[::-1], "held": held,
               "head": self._head(live, best, cut, root)}
        if edit:
            # The field as the decode leaves it, against the field now: the end of `before` that changes, and the
            # text that takes its place. The head is the field up to the word in progress, from the same place.
            pad = ""
            if not root.text and text[:1] not in ("", " ", ".") and cut and not cut[-1].isspace():
                # No window: the space that the keyboard puts after the field's text (`sep`) for a swipe or a space
                # tap, or after a mark. An edit's text is exact, so the keyboard puts none of its own.
                e = live[0]
                tap = e["type"] == "tap" and get_layer(e.get("layer", "abc")).nearest(*e["pts"][0][:2]) == " "
                if e["type"] == "swipe" or tap or cut[-1] in ".,!?;:":
                    pad = " "
            full = cut + root.text + pad + text
            k = 0
            while k < min(len(full), len(before)) and full[k] == before[k]:
                k += 1
            out["text"], out["back"], out["right"] = full[k:], len(before) - k, round(best.right, 3)
            if out["head"] is not None:
                head = out["head"]
                if head == "" and root.text:  # the first word: after the root's space, or a mark's
                    head = " " if root.space or root.text[-1] in ".,!?;:" else ""
                hfull = cut + root.text + pad + head
                out["head"] = hfull[k:] if len(hfull) >= k and hfull[:k] == before[:k] else None
        return out

    def _run_start(self, live: list[dict]) -> int:
        """The first of the message's trailing letter taps: the word in progress. len(live) if there is none."""
        p = len(live)
        while (p > 0 and live[p - 1]["type"] == "tap" and live[p - 1].get("layer", "abc") == "abc"
               and self.abc.nearest(*live[p - 1]["pts"][0][:2]).isalpha()):
            p -= 1
        return p

    def _head(self, live: list[dict], best: Hyp, cut: str, root: Root) -> str | None:
        """The text before the word in progress, as the field shows it after the root, with the space due before that
        word. The keyboard shows the word's own taps after it until the word ends, so that a word does not change
        under the finger. None if the message ends in no letter tap, or if a word on the best path crosses the word's
        start. For the first word, "": as typed, also when it may end the root's last word."""
        p = self._run_start(live)
        if p == len(live):
            return None
        h, pos = best, len(live)
        while h.back and pos > p:
            h, pos = h.back[0], h.back[1]
        if pos != p:
            return None
        if not h.back or not h.text.strip():
            return ""
        first, g = None, h
        while g.back:
            prev, _, arc, form = g.back
            if arc.kind == "word":
                first = (arc.texts[0], form)
            g = prev
        gap = " " if h.space or h.last in ("punct", "word") else ""  # as _join puts a tapped word after it
        text = self._finish(h.text, first, cut, root)
        return text + gap if text.strip() else gap

    def _finish(self, text: str, first: tuple | None, cut: str, root: "Root") -> str:
        """`finish` for the text after the root (the end of the field that the decode starts from; `cut` is the field
        before it). A new word after the root keeps its space: the keyboard writes letter taps onto the field's text
        with none of its own. Letters that end the root's last word are finished with that word, so that they are
        not read as a word of their own: "th" and "i" stay "thi", not "thI"."""
        if not root.text:
            return finish(text, first, cut)
        rest = text[len(root.text):]
        if not rest.strip():
            return ""
        lead = cut + root.text
        if rest[:1].isspace():
            return " " + finish(rest, first, lead + (" " if root.space else ""))
        w = fragment(root.text)  # `rest` ends the root's last word
        if not w:  # glued to a digit or a mark: a word of its own, with no space
            return finish(rest, first, lead)
        joined = finish(w + rest, None, lead[:len(lead) - len(w)])
        return joined[len(w):]
