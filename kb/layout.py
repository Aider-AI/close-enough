"""Key geometry and the tap model: which keys a touch point probably meant."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

LAYOUT_PATH = Path(__file__).resolve().parent / "layout.json"

# Touch spread in key pitches. A first guess, to be fitted to real logs.
TAP_SIGMA_X = 0.45
TAP_SIGMA_Y = 0.45


@lru_cache(maxsize=1)
def load_layout() -> dict:
    return json.loads(LAYOUT_PATH.read_text())


class Layer:
    """The typable ("char") keys of one keyboard layer, as arrays."""

    def __init__(self, keys: list[dict]):
        chars = [k for k in keys if k["kind"] == "char"]
        self.labels = [k["c"] for k in chars]
        self.cx = np.array([k["x"] + k["w"] / 2 for k in chars])
        self.cy = np.array([k["y"] + k["h"] / 2 for k in chars])
        # Wide keys (the space bar) count a touch anywhere along their middle as dead on.
        self.half_core = np.array([max(0.0, (k["w"] - 1.0) / 2) for k in chars])
        self.center = {k["c"]: (k["x"] + k["w"] / 2, k["y"] + k["h"] / 2) for k in chars}
        self.uniq = sorted(set(self.labels))  # a label can appear on two keys ("." on the 123 layer)
        self.label_idx = np.array([self.uniq.index(c) for c in self.labels])

    def tap_logp(self, x: float, y: float) -> np.ndarray:
        dx = np.maximum(0.0, np.abs(x - self.cx) - self.half_core) / TAP_SIGMA_X
        dy = (y - self.cy) / TAP_SIGMA_Y
        return -0.5 * (dx * dx + dy * dy)

    def tap_probs(self, x: float, y: float, min_p: float = 0.04, top: int = 4) -> list[tuple[str, float]]:
        """Most likely keys for a tap at (x, y), probabilities summed per label."""
        lp = self.tap_logp(x, y)
        p = np.exp(lp - lp.max())
        agg = np.bincount(self.label_idx, weights=p, minlength=len(self.uniq))
        agg /= agg.sum()
        order = np.argsort(-agg)[:top]
        kept = [(self.uniq[i], float(agg[i])) for i in order if agg[i] >= min_p]
        return kept or [(self.uniq[order[0]], float(agg[order[0]]))]

    def nearest(self, x: float, y: float) -> str:
        return self.labels[int(np.argmax(self.tap_logp(x, y)))]


@lru_cache(maxsize=4)
def get_layer(name: str) -> Layer:
    return Layer(load_layout()["layers"][name])
