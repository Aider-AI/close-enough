"""Swipe (gesture) candidates by template matching, SHARK2-style.

Each lexicon word has an ideal path through its letters' key centres. A swipe is resampled to N points and
compared with every template. The model reads swipes from their paths directly (kb/features.py); this
matcher gives the nearest-key reading shown under the decode, optional candidate words for the model, and a
yardstick for comparing swipers.
"""

import re
from functools import lru_cache

import numpy as np
import wordfreq

from .layout import get_layer

N = 32
LEXICON_SIZE = 60000
SIGMA = 0.35  # key pitches; spread of a swipe around its template (tuned on real + simulated swipes)
FREQ_WEIGHT = 0.15  # weight on log word frequency for ranking the shortlist
MIX = 0.5  # share of the point-by-point distance; the rest is DTW


def resample(pts: np.ndarray, n: int = N) -> np.ndarray:
    """n points equally spaced along the polyline pts (k, 2)."""
    if len(pts) == 1:
        return np.repeat(pts, n, axis=0)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] == 0:
        return np.repeat(pts[:1], n, axis=0)
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], axis=1)


class Lexicon:
    def __init__(self, size: int = LEXICON_SIZE):
        layer = get_layer("abc")
        words, letters = [], []
        for w in wordfreq.top_n_list("en", size):
            key = w.replace("'", "")
            if re.fullmatch(r"[a-z]+", key):
                words.append(w)
                letters.append(key)
        self.words = words
        self.logf = np.log(np.array([wordfreq.word_frequency(w, "en") for w in words]) + 1e-12)
        temps = np.empty((len(words), N, 2))
        for i, key in enumerate(letters):
            # Doubled letters ("ll") are one point on a swipe path.
            collapsed = [c for j, c in enumerate(key) if j == 0 or c != key[j - 1]]
            temps[i] = resample(np.array([layer.center[c] for c in collapsed]))
        self.templates = temps.astype(np.float32)
        self.templates_dtw = np.stack([resample(t, M_DTW) for t in temps]).astype(np.float32)
        self.start_x, self.start_y = (np.ascontiguousarray(temps[:, 0, i], dtype=np.float32) for i in (0, 1))
        self.end_x, self.end_y = (np.ascontiguousarray(temps[:, -1, i], dtype=np.float32) for i in (0, 1))

    def candidates(self, pts: list[list[float]], top: int = 8, shortlist: int = 300) -> list[tuple[str, float]]:
        """Best-fitting words for a swipe: a fast point-by-point match picks a shortlist, then DTW re-ranks it.

        DTW (elastic matching) matters for real swipes, which cut corners and stop short of far keys, so the
        n-th point of a swipe needn't line up with the n-th point of its word's ideal path.
        """
        p = resample(np.asarray(pts, dtype=float)[:, :2]).astype(np.float32)
        sx, sy = self.start_x - p[0, 0], self.start_y - p[0, 1]
        near = np.flatnonzero(sx * sx + sy * sy < 1.8**2)
        ex, ey = self.end_x[near] - p[-1, 0], self.end_y[near] - p[-1, 1]
        near = near[ex * ex + ey * ey < 1.8**2]
        if len(near) <= top:
            near = np.arange(len(self.words))
        diff = self.templates[near] - p[None]
        d = np.sqrt((diff * diff).sum(-1))
        loose = (d.sum(axis=1) + d[:, 0] + d[:, -1]) / (N + 2)
        quick = -(loose**2) / (2 * 0.5**2) + 0.3 * self.logf[near]
        if len(near) > shortlist:
            keep = np.argpartition(-quick, shortlist - 1)[:shortlist]
            near, loose = near[keep], loose[keep]
        elastic = dtw(self.templates_dtw[near], resample(p, M_DTW).astype(np.float32))
        dist2 = MIX * loose**2 + (1 - MIX) * elastic**2
        score = -dist2 / (2 * SIGMA**2) + FREQ_WEIGHT * self.logf[near]
        k = min(top, len(near))
        idx = np.argpartition(-score, k - 1)[:k]
        idx = idx[np.argsort(-score[idx])]
        s = score[idx] - score[idx].max()
        prob = np.exp(s) / np.exp(s).sum()
        return [(self.words[near[i]], float(pi)) for i, pi in zip(idx, prob)]


M_DTW = 24


def dtw(templates: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Mean-per-step DTW distance from each template (W, M, 2) to the path q (M, 2), vectorized over W."""
    W, M = templates.shape[0], q.shape[0]
    C = np.sqrt(((templates[:, :, None, :] - q[None, None, :, :]) ** 2).sum(-1))  # (W, M, M)
    prev = np.cumsum(C[:, 0, :], axis=1)
    for i in range(1, M):
        cur = np.empty((W, M), dtype=np.float32)
        cur[:, 0] = prev[:, 0] + C[:, i, 0]
        diag = np.minimum(prev[:, 1:], prev[:, :-1])  # up or diagonal, for columns 1..M-1
        for j in range(1, M):
            cur[:, j] = C[:, i, j] + min_(diag[:, j - 1], cur[:, j - 1])
        prev = cur
    return prev[:, -1] / (2 * M)


def min_(a, b):
    return np.minimum(a, b)


@lru_cache(maxsize=1)
def get_lexicon() -> Lexicon:
    return Lexicon()
