"""The reader: a small network that reads a swipe path, with no knowledge of language.

A transformer encoder (about 5M parameters) reads points along the path. It is trained with CTC on real swipes
(scripts/train_reader.py) to spell the word's letters, doubled letters merged. `SwipeReader.candidates` then scores
every lexicon key against its output and returns the words that fit the path best, each with its evidence: the
log-probability the reader gives that spelling.
"""

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .features import SHAPE_DIM, touch_points
from .lexicon import Lexicon, get_lexicon

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / "models" / "reader" / "reader.pt"
SPACING, MAXF = 0.35, 72  # key pitches between points along the path; points per swipe at most
FREQS = [2 * math.pi / p for p in (20.0, 8.0, 4.0, 2.0, 1.0)]
NCLASS = 27  # blank, a-z
PAD = NCLASS  # marks padding in the keys' extended (blank-interleaved) form


def best_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def featurize(pts, pace: bool = False) -> np.ndarray:
    """(n, 2 + SHAPE_DIM [+ 2]): points SPACING apart along the path (at most MAXF) and the local shape around each.
    With `pace`: how fast the finger moved at each point, relative to the swipe's mean speed (a finger slows down
    at a letter), and a flag that is 0 when the swipe has no usable timestamps."""
    a = np.asarray(pts, dtype=np.float64)
    p = a[:, :2]
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    length = float(seg.sum())
    rows, shape, _ = touch_points(p, max(SPACING, length / (MAXF - 1)))
    out = [rows, shape]
    if pace:
        extra = np.zeros((len(rows), 2))
        t = a[:, 2] - a[0, 2] if a.shape[1] > 2 else None
        if t is not None and length > 0 and t[-1] > 0 and len(rows) > 2:
            s = np.concatenate([[0.0], np.cumsum(seg)])
            along = np.linspace(0.0, length, len(rows))
            when = np.interp(along, s, t)  # the time the finger reached each row
            dt = np.maximum(when[2:] - when[:-2], 1e-3)
            rel = ((along[2:] - along[:-2]) / dt) / (length / t[-1])
            rel = np.concatenate([rel[:1], rel, rel[-1:]])
            extra[:, 0] = np.clip(np.log(rel + 0.05), -3.0, 3.0)
            extra[:, 1] = 1.0
        out.append(extra)
    return np.concatenate(out, axis=1).astype(np.float32)


class Reader(nn.Module):
    def __init__(self, d: int = 256, layers: int = 6, heads: int = 4, pace: bool = False):
        super().__init__()
        self.config = {"d": d, "layers": layers, "heads": heads, "pace": pace}
        self.inp = nn.Sequential(nn.Linear(2 + 4 * len(FREQS) + SHAPE_DIM + (2 if pace else 0), d), nn.GELU(), nn.Linear(d, d))
        pos = torch.zeros(MAXF, d)
        t = torch.arange(MAXF).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pos[:, 0::2], pos[:, 1::2] = torch.sin(t * div), torch.cos(t * div)
        self.register_buffer("pos", pos)
        self.register_buffer("freqs", torch.tensor(FREQS))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, NCLASS)

    def forward(self, feats, mask):
        """feats (B, T, 2 + SHAPE_DIM [+ 2]), mask (B, T) true on real rows -> log-probabilities (B, T, NCLASS)."""
        xy = feats[..., :2]
        a = xy.unsqueeze(-1) * self.freqs
        x = torch.cat([xy / 10.0, torch.sin(a).flatten(-2), torch.cos(a).flatten(-2), feats[..., 2:]], dim=-1)
        h = self.inp(x) + self.pos[: x.shape[1]]
        h = self.enc(h, src_key_padding_mask=~mask)
        return self.out(self.norm(h)).log_softmax(-1)


class SwipeReader:
    """The trained reader plus the lexicon keys laid out for batched CTC scoring."""

    def __init__(self, path: Path | None = None, lexicon: Lexicon | None = None, device: torch.device | None = None,
                 model: Reader | None = None):
        self.dev = device or best_device()
        if model is None:
            saved = torch.load(path or DEFAULT_PATH, map_location=self.dev)
            if "state" not in saved:  # the first reader: bare weights, no pace input
                saved = {"config": {}, "state": saved}
            model = Reader(**saved["config"])
            model.load_state_dict(saved["state"])
        self.model = model.to(self.dev).eval()
        self.pace = self.model.config["pace"]
        self.lex = lexicon or get_lexicon()
        L = max(len(k) for k in self.lex.keys)
        ext = np.full((len(self.lex.keys), 2 * L + 1), PAD, dtype=np.int64)
        for i, k in enumerate(self.lex.keys):
            ext[i, : 2 * len(k) + 1 : 2] = 0
            ext[i, 1 : 2 * len(k) : 2] = k
        self.ext = torch.from_numpy(ext).to(self.dev)
        self.len = torch.tensor([len(k) for k in self.lex.keys], device=self.dev)
        # A letter may follow the previous letter directly, unless it is the same letter (CTC needs a blank between).
        before = torch.cat([torch.full_like(self.ext[:, :2], -1), self.ext[:, :-2]], dim=1)
        self.skip = (self.ext != 0) & (self.ext != PAD) & (self.ext != before)
        self.first = self.ext[:, 1]
        self.key_logf = torch.tensor([self.lex.logf[ws[0]] for ws in self.lex.key_words], device=self.dev)
        self._cache: dict = {}

    @torch.inference_mode()
    def frames(self, pts) -> torch.Tensor:
        """Frame log-probabilities (T, NCLASS) for one swipe."""
        f = torch.from_numpy(featurize(pts, self.pace))[None].to(self.dev)
        return self.model(f, torch.ones(f.shape[:2], dtype=torch.bool, device=self.dev))[0]

    @torch.inference_mode()
    def score(self, logp: torch.Tensor, sub: torch.Tensor) -> torch.Tensor:
        """CTC log-probability of the keys in `sub`, given one swipe's frame log-probabilities."""
        ext, skip, length = self.ext[sub], self.skip[sub], self.len[sub]
        ext = ext[:, : int(2 * length.max()) + 1]
        skip = skip[:, : ext.shape[1]]
        T = logp.shape[0]
        table = torch.cat([logp, torch.full((T, 1), -1e9, device=logp.device)], dim=1)  # padding emits nothing
        N = ext.shape[0]
        neg = torch.full((N, 2), -1e9, device=logp.device)
        alpha = torch.full(ext.shape, -1e9, device=logp.device)
        alpha[:, 0] = table[0, 0]
        alpha[:, 1] = table[0, ext[:, 1]]
        for t in range(1, T):
            a1 = torch.cat([neg[:, :1], alpha[:, :-1]], dim=1)
            a2 = torch.where(skip, torch.cat([neg, alpha[:, :-2]], dim=1), neg[:, :1])
            alpha = torch.logsumexp(torch.stack([alpha, a1, a2]), dim=0) + table[t][ext]
        end = (2 * length).unsqueeze(1)
        return torch.logaddexp(alpha.gather(1, end).squeeze(1), alpha.gather(1, end - 1).squeeze(1))

    @torch.inference_mode()
    def candidates(self, pts, top: int = 50, freq_weight: float = 0.3, first_letters: int = 4):
        """[(word, evidence)] for one swipe, best first, and the reader's own spelling with no lexicon.
        Ranking adds a little word frequency (freq_weight); the evidence returned doesn't include it.
        Only keys whose first letter is among the swipe's likeliest first letters are scored."""
        key = (tuple(tuple(q) for q in pts), top, freq_weight)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        logp = self.frames(pts)
        firsts = logp[:3, 1:].max(0).values.topk(first_letters).indices + 1
        sub = torch.nonzero(torch.isin(self.first, firsts)).squeeze(1)
        s = self.score(logp, sub)
        vals, idx = torch.topk(s + freq_weight * self.key_logf[sub], min(len(sub), 2 * top))
        ev = s[idx].tolist()
        out = []
        for e, ki in zip(ev, sub[idx].tolist()):
            for wi in self.lex.key_words[ki]:
                out.append((self.lex.words[wi], e, e + freq_weight * self.lex.logf[wi]))
        out.sort(key=lambda r: -r[2])
        ids = logp.argmax(-1).tolist()
        spelled = "".join(chr(96 + c) for i, c in enumerate(ids) if c and (i == 0 or c != ids[i - 1]))
        res = ([(w, e) for w, e, _ in out[:top]], spelled)
        if len(self._cache) > 4096:
            self._cache.clear()
        self._cache[key] = res
        return res


@lru_cache(maxsize=1)
def get_reader() -> SwipeReader:
    return SwipeReader()
