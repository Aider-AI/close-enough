"""Tap candidates: the words that fit a run of taps.

Each tap gives a probability for every key: a Gaussian around the key centres (`TapModel`). A run of taps is then
matched against every word of the lexicon at once, on the letter trie (kb/lexicon.py). The match allows:
- a wrong neighbour key (the Gaussian);
- a tap that meant nothing (SPURIOUS);
- a letter the typist left out (OMIT);
- two letters typed in the wrong order (SWAP).
`TapMatcher.words(L)` gives, for each number of taps used, the best-fitting words and their log-probability.
The match is a best-path search over the trie, one step per tap. Each step only touches the nodes still in the
race (within WIDTH of the best), so it costs a fraction of a millisecond.
"""

import math
from functools import lru_cache

import numpy as np

from .layout import get_layer
from .lexicon import VOWELS, Lexicon, get_lexicon, get_skeleton_lexicon, letters

LOG_SPURIOUS = math.log(0.007)  # a tap that meant nothing
LOG_OMIT = math.log(0.003)  # a letter left out, per place and letter
LOG_SWAP = math.log(0.003)  # two letters swapped
WIDTH = 12.0  # trie nodes this far below the best are dropped from the race
MAX_NODES = 2000  # and at most this many stay in it
MAX_TAPS = 24  # the longest run of taps one word may use
DEAD = -32.0  # stop when no word fits better than this
LOG_STAY = math.log(0.1)  # SpellMatcher: a second tap on one skeleton letter ("eu" for a vowel, "mm" for "m")
NEG = np.float32(-1e9)


class TapModel:
    """Which key a tap meant. Most taps land near their key (a Gaussian, spread in key pitches). A few miss by a
    key or more, so a small share (`wild`) comes from a much wider Gaussian: a wild tap is unlikely, not impossible.
    `dx` and `dy` (per row) are the typist's usual offsets. `kx` and `ky` (per letter-layer key, in `labels` order)
    move each key's centre to where this typist taps it, on top of those (scripts/tap_prior.py)."""

    def __init__(self, sx: float = 0.33, sy: float = 0.30, wild: float = 0.04, wide: float = 3.0, dx: float = 0.0,
                 dy=(0.0, 0.0, 0.0, 0.0), kx=None, ky=None):
        self.sx, self.sy, self.wild, self.wide, self.dx, self.dy = sx, sy, wild, wide, dx, tuple(dy)
        abc = get_layer("abc")
        self.labels = abc.labels
        self.kx = np.zeros(len(abc.labels)) if kx is None else np.asarray(kx, dtype=float)
        self.ky = np.zeros(len(abc.labels)) if ky is None else np.asarray(ky, dtype=float)
        self.cx, self.cy, self.half = abc.cx + self.kx, abc.cy + self.ky, abc.half_core
        self.koff = {c: (float(a), float(b)) for c, a, b in zip(abc.labels, self.kx, self.ky)}
        self.letter_col = np.array([abc.labels.index(chr(96 + i)) for i in range(1, 27)])
        self.col = {c: abc.labels.index(c) for c in (" ", ",", ".")}

    def logp(self, x: float, y: float, layer=None) -> np.ndarray:
        """Log-probability of each key for a tap at (x, y), in the layer's `labels` order (the letter layer if
        none is given)."""
        cx, cy, half = (self.cx, self.cy, self.half) if layer is None else (layer.cx, layer.cy, layer.half_core)
        row = min(3, max(0, int(y)))
        x, y = x - self.dx, y - self.dy[row]
        dx = np.maximum(0.0, np.abs(x - cx) - half) / self.sx
        dy = (y - cy) / self.sy
        d2 = dx * dx + dy * dy
        p = (1 - self.wild) * np.exp(-0.5 * d2) + self.wild / self.wide**2 * np.exp(-0.5 * d2 / self.wide**2)
        return np.log(p / p.sum() + 1e-30)

    def keys(self, layer, x: float, y: float) -> list[tuple[str, float]]:
        """The key of another layer (digits, punctuation, symbols) that a tap lands on: [(key, 0.0)].

        It is exactly the key that the keyboard shows for the tap (`Layer.nearest`), and the judge has no other to
        pick. The judge must not change what the user sees typed. When it could pick among the nearest keys, it moved
        a tap inside one digit's key to the next digit when that made a likelier number, and it made a "/" tapped
        near the ":" into ":". TapModel.keys in ios/Decoder does the same."""
        return [(layer.nearest(x, y), 0.0)]

    def read(self, x: float, y: float) -> dict:
        """One tap: `L` (27,) log-probability of each letter (index 0 unused), and of space, comma and period."""
        lp = self.logp(x, y)
        L = np.full(27, NEG, dtype=np.float32)
        L[1:] = lp[self.letter_col]
        best = int(np.argmax(lp))
        return {"L": L, " ": float(lp[self.col[" "]]), ",": float(lp[self.col[","]]), ".": float(lp[self.col["."]]),
                "key": self.labels[best], "key_lp": float(lp[best])}


class TapMatcher:
    def __init__(self, lexicon: Lexicon | None = None):
        self.lex = lex = lexicon or get_lexicon()
        self.first, self.count, self.letter = lex.first_child, lex.n_child, lex.letter
        self.buf = np.full(len(lex.parent), NEG, dtype=np.float32)  # scratch, for merging by best score
        self.depth_end = np.searchsorted(lex.depth, np.arange(int(lex.depth.max()) + 2), side="left")[1:]
        self.sizes: list[int] = []  # nodes in the race after each step (for tuning)
        self.cache: dict = {}
        self.stay: float | None = None  # a tap may stay on its node at this cost (None: never)

    def _children(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The children of the nodes `ids`: (child ids, the position in `ids` of each child's parent)."""
        cnt = self.count[ids]
        total = int(cnt.sum())
        if not total:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        pos = np.repeat(np.arange(len(ids)), cnt)
        offs = np.arange(total) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        return np.repeat(self.first[ids], cnt) + offs, pos

    def _merge(self, parts: list, limit: int) -> tuple[np.ndarray, np.ndarray]:
        """Union of (ids, scores) parts, best score per node, pruned to the race. Nodes are in breadth-first
        order, so only the first `limit` (those shallow enough to be reached yet) need a look."""
        buf = self.buf
        for ids, v in parts:  # ids are distinct within a part
            buf[ids] = np.maximum(buf[ids], v)
        view = buf[:limit]
        ids = np.flatnonzero(view > NEG / 2)
        val = view[ids]
        view[ids] = NEG
        if not len(ids):  # no node left: a word that the field holds may have no longer word
            return ids, val
        keep = val >= val.max() - WIDTH
        ids, val = ids[keep], val[keep]
        if len(ids) > MAX_NODES:
            top = np.argpartition(-val, MAX_NODES)[:MAX_NODES]
            top.sort()
            ids, val = ids[top], val[top]
        return ids, val

    def _omit(self, ids: np.ndarray, val: np.ndarray, limit: int) -> tuple[np.ndarray, np.ndarray]:
        """A letter left out: each node's children, with no tap used."""
        kids, pos = self._children(ids)
        if not len(kids):
            return ids, val
        return self._merge([(ids, val), (kids, val[pos] + np.float32(LOG_OMIT))], limit)

    def node(self, prefix: str) -> int | None:
        """The trie node that spells the letters of `prefix`, or None if no word starts with them."""
        n = 0
        for c in letters(prefix):
            first, count = int(self.first[n]), int(self.count[n])
            kids = self.letter[first:first + count]
            k = int(np.searchsorted(kids, c))  # a node's children are in letter order
            if k == count or kids[k] != c:
                return None
            n = first + k
        return n

    def words(self, L: np.ndarray, top: int = 20, freq_weight: float = 0.3, spaces=None,
              start: str = "") -> dict[int, list[tuple[str, float]]]:
        """L: (T, 27) letter log-probabilities of the taps of a run, from the place a word may start.
        Returns {k: [(word, evidence)]}: the words that best fit the first k taps, for each k that has any.
        `spaces` marks the taps that are clearly spaces: a word may hold one by accident, not two.
        With `start`, the words begin with its letters and the taps spell the rest: the end of a word that the
        field already holds. Its letters cost nothing."""
        T = min(len(L), MAX_TAPS)
        if spaces is not None:
            clear = np.flatnonzero(spaces[:T])
            if len(clear) >= 2:
                T = int(clear[1])
        node = self.node(start) if start else 0
        if node is None:
            return {}
        L = L[:T].astype(np.float32)
        key = (L.tobytes(), top, freq_weight, node)  # typing adds taps at the end: earlier words come up again unchanged
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        if len(self.cache) > 5000:
            self.cache.clear()
        out = self.cache[key] = self._words(L, top, freq_weight, node)
        return out

    def _words(self, L: np.ndarray, top: int, freq_weight: float, node: int = 0) -> dict[int, list[tuple[str, float]]]:
        T = len(L)
        root = (np.array([node], dtype=np.int64), np.zeros(1, dtype=np.float32))
        deep = self.depth_end  # deep[d]: the number of nodes of depth <= d
        d0 = int(self.lex.depth[node])
        older, (ids, val) = None, self._omit(*root, int(deep[min(d0 + 1, len(deep) - 1)]))  # one tap back, and now
        out = {}
        for k in range(T):
            limit = int(deep[min(d0 + 2 * k + 3, len(deep) - 1)])  # k+1 taps, each with at most one left-out letter
            kids, pos = self._children(ids)
            parts = [(kids, val[pos] + L[k][self.letter[kids]])]  # tap k is the child's letter
            if k:
                parts.append((ids, val + np.float32(LOG_SPURIOUS)))  # tap k meant nothing
            if k and self.stay is not None:  # tap k is the node's letter again (the root's letter scores NEG)
                parts.append((ids, val + L[k][self.letter[ids]] + np.float32(self.stay)))
            if older is not None:  # taps k-1 and k came in the wrong order: a grandchild's letter, then its parent's
                o_ids, o_val = older
                c1, p1 = self._children(o_ids)
                c2, p2 = self._children(c1)
                if len(c2):
                    parts.append((c2, o_val[p1][p2] + L[k - 1][self.letter[c2]] + L[k][self.letter[c1][p2]] + np.float32(LOG_SWAP)))
            older = (ids, val)
            ids, val = self._omit(*self._merge(parts, limit), limit)
            if not len(val) or float(val.max()) < DEAD:
                break
            found = self._collect(ids, val, top, freq_weight)
            if found:
                out[k + 1] = found
            self.sizes.append(len(ids))
        return out

    def _collect(self, ids: np.ndarray, val: np.ndarray, top: int, fw: float) -> list[tuple[str, float]]:
        """The best words that end at the nodes in the race."""
        e = self.lex.end_index[ids]
        hit = (e >= 0) & (val >= DEAD)
        e, v = e[hit], val[hit]
        if not len(e):
            return []
        rank = v + fw * self.lex.end_logf[e]
        n = min(top, len(e))
        idx = np.argpartition(-rank, n - 1)[:n]
        items = []
        for i in idx:
            for wi in self.lex.end_words[e[i]]:
                items.append((self.lex.words[wi], float(v[i]), float(v[i]) + fw * self.lex.logf[wi]))
        items.sort(key=lambda r: -r[2])
        return [(w, ev) for w, ev, _ in items[:top]]


@lru_cache(maxsize=1)
def get_matcher() -> TapMatcher:
    return TapMatcher()


class SpellMatcher(TapMatcher):
    """The words whose skeleton (kb/lexicon.skeleton) fits a run of taps: each run of vowels is one letter that any
    vowel tap fits, and a second tap may stay on a letter (LOG_STAY). It finds a word that the typist spelled wrong
    but as it sounds: "beurocracy" taps reach "bureaucracy", which TapMatcher cannot.
    Its evidence is not a tap likelihood of the word's own letters: the decoder adds a spelling cost."""

    def __init__(self, lexicon: Lexicon | None = None):
        super().__init__(lexicon or get_skeleton_lexicon())
        self.stay = LOG_STAY

    def words(self, L: np.ndarray, top: int = 20, freq_weight: float = 0.3, spaces=None) -> dict[int, list[tuple[str, float]]]:
        """As TapMatcher.words. L: (T, 27) letter log-probabilities; the vowel letter's is that of any vowel."""
        L = np.asarray(L, dtype=np.float32)
        vowel = np.logaddexp.reduce(L[:, list(VOWELS)], axis=1)
        return super().words(np.concatenate([L, vowel[:, None]], axis=1), top, freq_weight, spaces)


@lru_cache(maxsize=1)
def get_spell_matcher() -> SpellMatcher:
    return SpellMatcher()
