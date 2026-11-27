"""The word list, indexed two ways.

Words are wordfreq's most frequent English words (letters and apostrophes), with their log frequency.
- `keys`: words grouped by their letters with doubled letters collapsed. A swipe can't show a doubled letter, so
  "to" and "too" share a key (kb/reader.py scores keys).
- `trie`: a letter trie as flat arrays, so a run of taps is matched against every word at once (kb/taps.py).
"""

import math
import re
from functools import lru_cache

import numpy as np

SIZE = 150_000
MAX_LETTERS = 24


def letters(word: str) -> list[int]:
    """1-26 for a-z; other characters (apostrophes) are skipped."""
    return [ord(c) - 96 for c in word.lower() if "a" <= c <= "z"]


def collapse(word: str) -> list[int]:
    """The letters with doubled letters merged: what a swipe path can show."""
    k = letters(word)
    return [c for i, c in enumerate(k) if i == 0 or c != k[i - 1]]


VOWEL = 27  # the skeleton's one letter for a run of vowels
VOWELS = (1, 5, 9, 15, 21)  # a e i o u


def skeleton(word: str) -> list[int]:
    """The letters with each run of vowels as one VOWEL and doubled letters merged: roughly how the word sounds to a
    typist who does not know its spelling. "beurocracy" and "bureaucracy" share one."""
    out: list[int] = []
    for c in letters(word):
        s = VOWEL if c in VOWELS else c
        if not out or out[-1] != s:
            out.append(s)
    return out


class Lexicon:
    def __init__(self, size: int = SIZE, words: list[str] | None = None, logf: list[float] | None = None,
                 spell=letters):
        """The `size` most frequent English words, or the given `words` with their log frequencies (best first).
        The trie spells each word with `spell`: its letters, or its `skeleton`."""
        self.spell = spell
        if words is not None:
            self.words, self.logf = list(words), list(logf)
        else:
            import wordfreq

            self.words, self.logf = [], []
            for w in wordfreq.top_n_list("en", size):
                if re.fullmatch(r"[a-z']+", w) and 0 < len(letters(w)) <= MAX_LETTERS:
                    self.words.append(w)
                    self.logf.append(math.log(wordfreq.word_frequency(w, "en") + 1e-12))
        self.index = {w: i for i, w in enumerate(self.words)}
        self._keys()
        self._trie()

    def _keys(self) -> None:
        """keys[k]: a collapsed letter tuple; key_words[k]: the word ids that share it, most frequent first."""
        index: dict[tuple, int] = {}
        self.keys: list[tuple] = []
        self.key_words: list[list[int]] = []
        for i, w in enumerate(self.words):  # words come most frequent first
            k = tuple(collapse(w))
            if k not in index:
                index[k] = len(self.keys)
                self.keys.append(k)
                self.key_words.append([])
            self.key_words[index[k]].append(i)
        self.key_index = index

    def _trie(self) -> None:
        """Flat arrays over trie nodes, in breadth-first order (node 0 is the root), so a node's children sit side
        by side: `first_child`, `n_child`, `letter`, `parent`, `depth`. For the nodes that end a word: `end_index`
        (node -> index into `end_words`, else -1), `end_words` (word ids) and `end_logf` (the best of them)."""
        child: list[dict[int, int]] = [{}]
        node_words: dict[int, list[int]] = {}
        for i, w in enumerate(self.words):
            n = 0
            for c in self.spell(w):
                nxt = child[n].get(c)
                if nxt is None:
                    nxt = len(child)
                    child[n][c] = nxt
                    child.append({})
                n = nxt
            node_words.setdefault(n, []).append(i)
        order, new_id = [0], {0: 0}  # breadth-first renumbering
        parent, letter, depth, first, count = [0], [0], [0], [], []
        k = 0
        while k < len(order):
            old = order[k]
            first.append(len(order))
            count.append(len(child[old]))
            for c in sorted(child[old]):
                new_id[child[old][c]] = len(order)
                order.append(child[old][c])
                parent.append(k)
                letter.append(c)
                depth.append(depth[k] + 1)
            k += 1
        self.parent = np.array(parent, dtype=np.int32)
        self.letter = np.array(letter, dtype=np.int64)
        self.depth = np.array(depth, dtype=np.int32)
        self.first_child = np.array(first, dtype=np.int64)
        self.n_child = np.array(count, dtype=np.int64)
        self.end_index = np.full(len(order), -1, dtype=np.int64)
        self.end_words, logf = [], []
        for old, ws in node_words.items():
            self.end_index[new_id[old]] = len(self.end_words)
            self.end_words.append(ws)
            logf.append(self.logf[ws[0]])
        self.end_logf = np.array(logf, dtype=np.float32)


@lru_cache(maxsize=2)
def get_lexicon(size: int = SIZE) -> Lexicon:
    return Lexicon(size)


@lru_cache(maxsize=1)
def get_skeleton_lexicon(size: int = SIZE) -> Lexicon:
    """The same words, with a trie over their skeletons (kb/taps.SpellMatcher)."""
    lex = get_lexicon(size)
    return Lexicon(words=lex.words, logf=lex.logf, spell=skeleton)
