"""Turn touch events (plus mode and conversation) into the small model's encoder input.

Every input row is a weighted mix of up to K token embeddings, a kind (0 text, 1 touch), and touch geometry.
- Text (the mode line, the conversation, optional swipe candidate words) is one token at weight 1.
- Every touch is a trajectory, a tap just a very short one. It becomes rows ROW_SPACING apart along its path (one
  row for a tap). Each row carries the likely keys at its point (tap model), its position and its move from the
  previous row ([x, y, dx, dy]), and the local shape of the path around it. A message too long for MAX_INPUT gets
  its rows spread wider, evenly, rather than losing its end.
  The model (kb/model.py) learns from shape and relative motion, which survive when absolute position drifts.
Training and serving both build inputs here, so they can't drift apart.
"""

from functools import lru_cache

import numpy as np

from .layout import get_layer
from .swipe import get_lexicon

K = 4
SWIPE_TOP = 6
SWIPE_MIN = 0.8  # key pitches of travel: a touch this long also gets lexicon candidates, if enabled
ROW_SPACING = 0.5  # key pitches between rows along a path
MAX_INPUT = 1024
MAX_CONTEXT_TOKENS = 96
SHAPE_OFFSETS = (-1.5, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 1.5)  # key pitches along the path from a row
SHAPE_DIM = 2 * len(SHAPE_OFFSETS) + 4
# Spare Gemma tokens used as markers.
TOUCH_MARK = "<unused0>"
SWIPE_OPEN = "<unused1>"
SWIPE_CLOSE = "<unused2>"


@lru_cache(maxsize=4096)
def swipe_candidates(pts: tuple) -> list[str]:
    """Lexicon candidates for a swipe, cached: live decoding re-reads every swipe of the message each time."""
    return [w for w, _ in get_lexicon().candidates([list(p) for p in pts], top=SWIPE_TOP)]


def arc(pts) -> tuple[np.ndarray, np.ndarray]:
    """A touch's points (n, 2) and the distance along its path to each."""
    p = np.asarray(pts, dtype=float)[:, :2]
    return p, np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])


def touch_points(pts, spacing: float = ROW_SPACING) -> tuple[np.ndarray, np.ndarray, float]:
    """Rows along a touch's path: (row points (n, 2), shape features (n, SHAPE_DIM), path length)."""
    p, s = arc(pts)
    length = float(s[-1])

    def at(a):
        a = np.clip(a, 0.0, length)
        if length == 0:
            return np.broadcast_to(p[0], np.shape(a) + (2,)).copy()
        return np.stack([np.interp(a, s, p[:, 0]), np.interp(a, s, p[:, 1])], axis=-1)

    n = int(round(length / spacing)) + 1
    along = np.linspace(0.0, length, n)
    rows = at(along)
    local = at(along[:, None] + np.array(SHAPE_OFFSETS)[None]) - rows[:, None]  # (n, offsets, 2)
    extra = np.stack([along / length if length else np.zeros(n), np.full(n, length / 10.0),
                      (np.arange(n) == 0).astype(float), (np.arange(n) == n - 1).astype(float)], axis=1)
    return rows, np.concatenate([local.reshape(n, -1), extra], axis=1), length


class Featurizer:
    def __init__(self, tokenizer, candidates: bool = True):
        self.tok = tokenizer
        self.candidates = candidates
        # Each key's single-character token ("▁" is the space).
        chars = set(get_layer("abc").labels) | set(get_layer("123").labels)
        self.char_id = {c: tokenizer.convert_tokens_to_ids("▁" if c == " " else c) for c in chars}
        assert tokenizer.unk_token_id not in self.char_id.values()

    def text_rows(self, text: str) -> list:
        return [([t], [1.0], 0, None, None) for t in self.tok(text, add_special_tokens=False).input_ids]

    def encode(self, events: list[dict], context: list[dict], shorthand: bool):
        """Returns ids (L, K) int64, weights (L, K) float32, kind (L,) int8, geo (L, 4), shape (L, SHAPE_DIM)."""
        head = self.text_rows(f"decode {'shorthand' if shorthand else 'exact'}:")
        rows = []
        if context:
            convo = " ".join(f"{'me' if m['who'] == 'me' else 'them'}: {m['text']}" for m in context[-6:])
            rows += self.text_rows(" context: " + convo)[-MAX_CONTEXT_TOKENS:]
        rows += self.text_rows(" input:")
        touches = []  # (layer, pts, path length, candidate rows)
        for ev in events:
            if ev.get("deleted"):
                continue
            layer = ev.get("layer", "abc")
            length = float(arc(ev["pts"])[1][-1])
            cand = []
            if self.candidates and layer == "abc" and length >= SWIPE_MIN:
                words = swipe_candidates(tuple((q[0], q[1]) for q in ev["pts"]))
                cand = self.text_rows(f"{SWIPE_OPEN} {' '.join(words)} {SWIPE_CLOSE}")
            touches.append((layer, ev["pts"], length, cand))
        # Rows along paths are ROW_SPACING apart unless the whole message would not fit.
        room = MAX_INPUT - 1 - len(head) - len(rows) - sum(len(t[3]) + 1 for t in touches)
        travel = sum(t[2] for t in touches)
        spacing = max(ROW_SPACING, travel / room) if room > 0 else float("inf")
        prev = None
        for layer, pts, _, cand in touches:
            rows += cand
            points, shape, _ = touch_points(pts, spacing)
            for (x, y), sh in zip(points, shape):
                probs = get_layer(layer).tap_probs(x, y, min_p=0.02, top=K)
                total = sum(q for _, q in probs)
                dx, dy = (x - prev[0], y - prev[1]) if prev is not None else (0.0, 0.0)
                rows.append(([self.char_id[c] for c, _ in probs], [q / total for _, q in probs], 1, (x, y, dx, dy), sh))
                prev = (x, y)
        rows = head + rows[-(MAX_INPUT - 1 - len(head)):] + [([self.tok.eos_token_id], [1.0], 0, None, None)]
        n = len(rows)
        ids = np.zeros((n, K), dtype=np.int64)
        w = np.zeros((n, K), dtype=np.float32)
        kind = np.zeros(n, dtype=np.int8)
        geo = np.zeros((n, 4), dtype=np.float32)
        shape = np.zeros((n, SHAPE_DIM), dtype=np.float32)
        for i, (r_ids, r_w, k, g, sh) in enumerate(rows):
            ids[i, : len(r_ids)] = r_ids
            w[i, : len(r_w)] = r_w
            kind[i] = k
            if g is not None:
                geo[i], shape[i] = g, sh
        return ids, w, kind, geo, shape
