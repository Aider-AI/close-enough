"""Simulate someone typing a message on the keyboard: sloppy taps, swipes, shorthand and slips.

`simulate(text, rng, shorthand)` returns (events, target): the touch events the keyboard would log, and the text the
decoder should output. The target keeps the message's capitals and apostrophes (the decoder adds those) but only
the sentence punctuation the simulated user actually typed.
"""

import re
from pathlib import Path

import numpy as np

from .layout import get_layer
from .sim import sim_swipe

ABC = get_layer("abc")
NUM = get_layer("123")
TYPABLE = set(ABC.center) | set(NUM.center) | {"'"}
SENTENCE_PUNCT = set(".,?!")
VOWELS = set("aeiou")
P_CAREFUL = 0.25  # share of simulated typists who type carefully
P_CAREFUL_WORD = 0.2  # share of words a sloppy typist types deliberately
P_RARE = 0.1  # share of messages with one rare real word typed carefully
P_REAL_SWIPE = 0.85  # share of swiped words that use a real FUTO swipe when one exists
P_PARTIAL = 0.35  # share of messages cut short, as live decoding sees them mid-typing
# Swiping style: how much a typist rounds the corners of their swipes, in key pitches along the path
# (round_corners). FUTO's swipers, recorded swiping prompted sentences, hardly do: 95% of them have a median
# under 0.25, rounding grows with speed, and size and rotation barely vary between people. Everyday swiping can
# round far more (a real user measured ~0.75 at FUTO's typical speed). So half of typists add none, keeping
# FUTO's style common, and the rest add up to CORNER_MAX.
CORNER_MAX = 1.0


def swipe_style(rng, most: float = CORNER_MAX) -> float:
    return 0.0 if rng.random() < 0.5 else rng.uniform(0.0, most)

PHRASES = {  # deliberate shorthand for whole phrases
    "i don't know": ["idk"], "by the way": ["btw"], "on my way": ["omw"], "let me know": ["lmk"],
    "to be honest": ["tbh"], "as soon as possible": ["asap"], "in my opinion": ["imo"], "be right back": ["brb"],
    "thank you": ["ty", "thx"], "talk to you later": ["ttyl"], "never mind": ["nvm"], "oh my god": ["omg"],
}
WORDS = {  # deliberate shorthand for single words
    "you": ["u"], "your": ["ur"], "you're": ["ur"], "are": ["r"], "be": ["b"], "see": ["c"], "why": ["y"],
    "because": ["bc", "cuz"], "tomorrow": ["tmrw", "tmr"], "tonight": ["tn", "tonite"], "people": ["ppl"],
    "please": ["pls", "plz"], "thanks": ["thx", "thnx"], "okay": ["ok", "k"], "with": ["w"], "about": ["abt"],
    "probably": ["prob", "prolly"], "really": ["rly"], "something": ["smth"], "message": ["msg"],
    "minutes": ["mins"], "minute": ["min"], "though": ["tho"], "through": ["thru"], "should": ["shd"],
    "would": ["wd"], "could": ["cd"], "have": ["hv"], "just": ["jst"], "know": ["kno", "knw"],
    "what": ["wht", "wut"], "that": ["tht"], "don't": ["dont", "dnt"], "good": ["gd"], "later": ["l8r"],
    "before": ["b4"], "great": ["gr8"], "tomorrow's": ["tmrws"], "definitely": ["def"], "whatever": ["wtv"],
}


def clean(text: str) -> str:
    text = (text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
            .replace("—", " - ").replace("–", "-").replace("…", "..."))
    text = "".join(c for c in text if c.lower() in TYPABLE or c.isalpha() and c.isascii())
    return re.sub(r"\s+", " ", text).strip()


def disemvowel(w: str, rng) -> str:
    if len(w) < 4 or not w.isalpha():
        return w
    out = w[0] + "".join(c for c in w[1:] if c not in VOWELS)
    if rng.random() < 0.5:  # often doubled consonants collapse too
        out = re.sub(r"(.)\1", r"\1", out)
    return out if len(out) >= 2 else w


def shorthand_words(words: list[str], rng, rate: float) -> list[tuple[str, bool]]:
    """Abbreviate lowercase words. Returns (typed word, was it abbreviated) pairs."""
    text = " ".join(words)
    for phrase, abbrs in PHRASES.items():
        if phrase in text and rng.random() < rate + 0.3:
            text = re.sub(rf"\b{re.escape(phrase)}\b", abbrs[rng.integers(len(abbrs))], text)
    abbrevs = {a for v in PHRASES.values() for a in v}
    out = []
    for w in text.split(" "):
        core = w.strip(".,?!")
        tail = w[len(core):]
        new = core
        if core in WORDS and rng.random() < rate + 0.2:
            new = WORDS[core][rng.integers(len(WORDS[core]))]
        elif len(core) >= 4 and core not in abbrevs and rng.random() < rate:
            new = disemvowel(core, rng) if rng.random() < 0.8 else core[: rng.integers(3, 5)]
        out.append((new + tail, new != core or core in abbrevs))
    return out


class Typist:
    """One simulated person: how precisely and how carefully they type."""

    def __init__(self, rng):
        if rng.random() < P_CAREFUL:
            self._careful(rng)
            return
        # Spread up to ~0.4 key: much beyond that, messages stop being recoverable and only teach guessing.
        self.sx = rng.uniform(0.15, 0.4)
        self.sy = rng.uniform(0.15, 0.35)
        # Systematic offsets. Real thumbs land low, by different amounts per row (one user measured +0.38,
        # +0.27, -0.11 rows on rows 1-3 and -0.16 keys sideways), so cover that range and beyond.
        self.dx = rng.normal(0, 0.15)
        self.dy = rng.uniform(-0.15, 0.45)
        self.row_dy = rng.normal(0, 0.12, size=4)
        # Typing fast from muscle memory, absolute position drifts while relative moves stay accurate.
        self.drift_step = rng.choice([0.0, 0.03, 0.07])
        self.drift = np.zeros(2)
        self.swipe_sigma = rng.uniform(0.12, 0.3)
        self.corner = swipe_style(rng)
        self.p_omit = rng.uniform(0.0, 0.03)
        self.p_swap = rng.uniform(0.0, 0.015)
        self.p_double = rng.uniform(0.0, 0.01)
        self.p_space_miss = rng.uniform(0.0, 0.04)
        self.p_punct = rng.choice([0.05, 0.5, 0.95])
        self.p_apos = rng.choice([0.0, 0.3, 0.9])
        r = rng.random()
        self.p_swipe = 0.0 if r < 0.65 else (0.9 if r < 0.8 else 0.4)

    def _careful(self, rng):
        """Someone typing deliberately: taps near the key centres (a real careful user: spread ~0.1, offset ~0)."""
        self.sx = self.sy = rng.uniform(0.05, 0.15)
        self.dx, self.dy = rng.normal(0, 0.05), rng.normal(0.02, 0.05)
        self.row_dy = np.zeros(4)
        self.drift_step, self.drift = 0.0, np.zeros(2)
        self.swipe_sigma = rng.uniform(0.08, 0.15)
        self.corner = swipe_style(rng, 0.4)
        self.p_omit, self.p_swap, self.p_double, self.p_space_miss = 0.0, 0.0, 0.0, 0.0
        self.p_punct = rng.choice([0.5, 0.95])
        self.p_apos = rng.choice([0.3, 0.9])
        self.p_swipe = 0.0 if rng.random() < 0.7 else 0.9

    def tap(self, c: str, rng, care: float = 1.0) -> dict:
        """One tap aimed at key c; `care` scales the scatter (small = this word typed deliberately)."""
        layer = "abc" if c in ABC.center else "123"
        x, y = (ABC if layer == "abc" else NUM).center[c]
        if c == " ":
            x += rng.uniform(-1.8, 1.8)
        self.drift = np.clip(self.drift + rng.normal(0, self.drift_step, size=2), -0.5, 0.5)
        ox = self.dx + self.drift[0]
        oy = self.dy + self.row_dy[min(3, int(y))] + self.drift[1]
        if care < 0.5:  # deliberate: aimed at the key itself, offsets mostly gone
            ox, oy = 0.3 * ox, 0.3 * oy
        x0, y0 = x + ox + rng.normal(0, care * self.sx), y + oy + rng.normal(0, care * self.sy)
        pts = [[x0, y0, 0.0]]
        if rng.random() < 0.6:  # the finger-up point: usually where it went down, sometimes a small slide
            slide = rng.normal(0, 0.04 if rng.random() < 0.85 else 0.2, size=2)
            pts.append([x0 + slide[0], y0 + slide[1], float(rng.uniform(40, 160))])
        return {"type": "tap", "layer": layer, "pts": pts}


def simulate(text: str, rng, shorthand: bool, typist: Typist | None = None) -> tuple[list[dict], str]:
    t = typist or Typist(rng)
    text = clean(text)
    # Sentence punctuation the person doesn't bother to type is dropped from the target too.
    target = "".join(c for c in text if c not in SENTENCE_PUNCT or rng.random() < t.p_punct)
    target = re.sub(r"\s+", " ", target).strip()
    words = [(w, False) for w in target.lower().split(" ")]
    if shorthand:
        words = shorthand_words([w for w, _ in words], rng, rate=rng.uniform(0.1, 0.7))
    partial, trailing_space = False, False
    tw = target.split(" ")
    careful_at = -1
    if len(words) == len(tw) and len(tw) >= 2 and rng.random() < P_RARE:
        # A rare word typed carefully (a name, place, brand, slang or a coinage): it must come through as typed,
        # even when a common word is one slip away ("socal", not "social").
        careful_at = int(rng.integers(len(tw)))
        rare = rare_word(rng)
        tail = tw[careful_at][len(tw[careful_at].rstrip(".,?!")):]
        tw[careful_at], words[careful_at] = rare + tail, (rare + tail, True)
        target = " ".join(tw)
    if len(words) == len(tw) and rng.random() < P_PARTIAL:
        # A message still being typed (live decoding sees these all the time): cut it at a word boundary or
        # inside a word. The target then ends with just the letters typed so far, never a guessed ending.
        i = int(rng.integers(1, len(words) + 1))
        core = words[i - 1][0].replace("'", "").strip(".,?!")
        if rng.random() < 0.5 and not words[i - 1][1] and len(core) >= 2 and core.isalnum():
            k = int(rng.integers(1, len(core)))
            words[i - 1] = (core[:k], False)
            tw[i - 1] = typed_prefix(tw[i - 1], k)
            partial = True
        else:
            trailing_space = rng.random() < 0.5
        words, target = words[:i], " ".join(tw[:i])
    events: list[dict] = []
    prev_swipe = False
    for wi, (w, abbreviated) in enumerate(words):
        typed = w if rng.random() < t.p_apos else w.replace("'", "")
        core = typed.strip(".,?!")
        last_partial = partial and wi == len(words) - 1
        swipe = core.isalpha() and len(core) >= 2 and not abbreviated and not last_partial and rng.random() < t.p_swipe
        if wi:
            # A space between words, unless a swipe sits on either side (the space is implied) or it's missed.
            if not (swipe or prev_swipe) or rng.random() < 0.3:
                if rng.random() >= t.p_space_miss:
                    events.append(t.tap(" ", rng))
        if swipe:
            real = real_swipes()
            pts = real.sample(core, rng, t.dx + t.drift[0], t.dy + t.drift[1]) if real and rng.random() < P_REAL_SWIPE else None
            if pts is None:
                pts = sim_swipe(core, rng, sigma=t.swipe_sigma, dx=t.dx + t.drift[0], dy=t.dy + t.drift[1])
            events.append({"type": "swipe", "layer": "abc", "pts": round_corners(pts, t.corner)})
            for c in typed[len(core):]:
                events.append(t.tap(c, rng))
        else:
            # Precision varies word by word: people slow down for a word they care about (a name, a rare
            # word, a retry after a bad decode). Those words must come through as typed.
            deliberate = wi == careful_at or rng.random() < P_CAREFUL_WORD
            care = rng.uniform(0.15, 0.35) if deliberate else rng.uniform(0.7, 1.3)
            slips = care >= 0.5
            chars = list(typed)
            i = 0
            while i < len(chars):
                if slips and rng.random() < t.p_swap and i + 1 < len(chars):
                    chars[i], chars[i + 1] = chars[i + 1], chars[i]
                if not slips or rng.random() >= t.p_omit:
                    events.append(t.tap(chars[i], rng, care))
                if slips and rng.random() < t.p_double:
                    events.append(t.tap(chars[i], rng, care))
                i += 1
        prev_swipe = swipe and typed == core  # punctuation after a swipe uses up its implied space
    if trailing_space and not prev_swipe:
        events.append(t.tap(" ", rng))
    return events, target


_TAIL: list[str] = []


def rare_word(rng) -> str:
    """A lowercase rare real word (wordfreq ranks 15k-300k: names, places, brands, slang)."""
    if not _TAIL:
        import wordfreq

        _TAIL.extend(w for w in wordfreq.top_n_list("en", 300_000)[15_000:] if w.isascii() and w.isalpha() and len(w) >= 3)
    return _TAIL[rng.integers(len(_TAIL))]


class RealSwipes:
    """Real human swipes from FUTO's corpus (data/futo/swipes.npz, built by scripts/build_futo.py), by word."""

    def __init__(self, path=Path(__file__).resolve().parent.parent / "data" / "futo" / "swipes.npz"):
        z = np.load(path)
        self.offsets, self.points = z["offsets"], z["points"]
        self.by_word: dict[str, np.ndarray] = {}
        words = z["words"]
        order = np.argsort(words, kind="stable")
        uniq, starts = np.unique(words[order], return_index=True)
        for w, a, b in zip(uniq, starts, list(starts[1:]) + [len(order)]):
            self.by_word[str(w)] = order[a:b]

    def sample(self, word: str, rng, dx: float, dy: float) -> list[list[float]] | None:
        idx = self.by_word.get(word)
        if idx is None:
            return None
        i = idx[rng.integers(len(idx))]
        p = self.points[self.offsets[i]:self.offsets[i + 1]].astype(float)
        p = p + [dx, dy] + rng.normal(0, 0.05, size=2)  # this typist's offset, plus a little jitter
        return [[float(x), float(y), 16.0 * k] for k, (x, y) in enumerate(p)]


def round_corners(pts, sigma: float) -> list[list[float]]:
    """Cut a swipe's corners as a fast thumb does: smooth the path along its length (Gaussian, sigma key pitches)
    while both ends stay put. Turns fall short of their keys and the path shrinks, by more for wider sigma."""
    p = np.asarray(pts, dtype=float)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))])
    if sigma <= 0 or len(p) < 3 or s[-1] == 0:
        return p.tolist()
    u = np.linspace(0.0, s[-1], max(len(p), int(s[-1] / 0.1) + 1))  # even spacing: the kernel is in path length
    q = np.stack([np.interp(u, s, p[:, k]) for k in range(p.shape[1])], axis=1)
    w = np.exp(-0.5 * ((u[:, None] - u[None]) / sigma) ** 2)
    r = (w / w.sum(1, keepdims=True)) @ q[:, :2]
    f = (u / s[-1])[:, None]
    r += (q[0, :2] - r[0]) * (1 - f) + (q[-1, :2] - r[-1]) * f  # pin the ends back on their keys
    q[:, :2] = r
    return q.tolist()


_REAL: list = []


def real_swipes() -> "RealSwipes | None":
    """FUTO's real swipes, loaded once (call before forking workers so they share it); None if not built."""
    if not _REAL:
        path = Path(__file__).resolve().parent.parent / "data" / "futo" / "swipes.npz"
        _REAL.append(RealSwipes(path) if path.exists() else None)
    return _REAL[0]


def typed_prefix(word: str, k: int) -> str:
    """The shortest prefix of `word` holding its first k letters (apostrophes don't count)."""
    n = 0
    for j, c in enumerate(word):
        if c != "'":
            n += 1
            if n == k:
                return word[: j + 1]
    return word
