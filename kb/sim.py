"""Rough simulator of sloppy taps and swipes, for smoke tests (not a model of real users)."""

import numpy as np

from .layout import get_layer


def sim_tap(c: str, rng, sigma: float = 0.35) -> list[list[float]]:
    layer = get_layer("abc")
    x, y = layer.center[c]
    if c == " ":
        x += rng.uniform(-1.5, 1.5)
    return [[x + rng.normal(0, sigma), y + rng.normal(0, sigma), 0.0]]


def sim_swipe(word: str, rng, sigma: float = 0.22, step: float = 0.15, dx: float = 0.0, dy: float = 0.0) -> list[list[float]]:
    """A path through noisy targets near each letter's key, sampled roughly every `step` pitches."""
    layer = get_layer("abc")
    targets = []
    for i, c in enumerate(word):
        if i and c == word[i - 1]:
            continue
        cx, cy = layer.center[c]
        targets.append((cx + dx + rng.normal(0, sigma), cy + dy + rng.normal(0, sigma)))
    # Real swipes cut corners and fall short of far keys: pull each inner target toward its neighbours'
    # midpoint, and the last one back toward the one before.
    cut = rng.uniform(0.0, 0.45)
    for i in range(1, len(targets) - 1):
        (ax, ay), (bx, by), (cx2, cy2) = targets[i - 1], targets[i], targets[i + 1]
        u = cut * rng.uniform(0.5, 1.0)
        targets[i] = (bx + u * ((ax + cx2) / 2 - bx), by + u * ((ay + cy2) / 2 - by))
    if len(targets) > 1:
        (ax, ay), (bx, by) = targets[-2], targets[-1]
        u = rng.uniform(0.0, 0.2)
        targets[-1] = (bx + u * (ax - bx), by + u * (ay - by))
    pts = [targets[0]]
    for a, b in zip(targets, targets[1:]):
        a, b = np.array(a), np.array(b)
        n = max(2, int(np.linalg.norm(b - a) / step))
        # Cut the corner slightly: bow each segment a little.
        bow = rng.normal(0, 0.08)
        perp = np.array([-(b - a)[1], (b - a)[0]]) / (np.linalg.norm(b - a) + 1e-9)
        for t in np.linspace(0, 1, n)[1:]:
            pts.append(tuple(a + t * (b - a) + bow * np.sin(np.pi * t) * perp))
    return [[float(x), float(y), 16.0 * i] for i, (x, y) in enumerate(pts)]


def sim_message(text: str, rng, swipe_words: bool = False) -> list[dict]:
    """Events for `text`: taps per character, or one swipe per word (spaces implied) if swipe_words."""
    events = []
    if swipe_words:
        for w in text.lower().split():
            events.append({"type": "swipe", "layer": "abc", "pts": sim_swipe(w, rng)})
        return events
    for c in text.lower():
        if c in get_layer("abc").center:
            events.append({"type": "tap", "layer": "abc", "pts": sim_tap(c, rng)})
    return events
