"""Train the swipe reader (kb/reader.py) on real swipes: FUTO's corpus, built by scripts/build_swipes.py.

The reader learns to spell a swiped word's letters from its path (CTC). It sees no sentences and no language.
Every swipe is loosened on the fly, to cover faster and sloppier swiping than FUTO's prompted swipers show:
shifts and scales, rounded corners, overshoot past the last key, an early lift, a lead-in, and changes of pace.

  uv run python scripts/train_reader.py NAME [--steps 16000] [--no-pace] [--scale 0.9,1.1] [--round 0.5]
      [--extra data/hws/swipes.npz:3]
--extra adds another set of swipes in the same format (scripts/build_hws.py), each swipe seen WEIGHT times as often.
Writes models/reader-NAME/reader.pt (weights and config) and log.txt. It scores the reader as it goes on FUTO's
test words and on the user's own labelled swipes. Runs on a MacBook's GPU: about an hour for 16k steps.
"""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kb import yardstick  # noqa: E402
from kb.lexicon import collapse  # noqa: E402
from kb.reader import Reader, SwipeReader, best_device, featurize  # noqa: E402
from kb.textsim import round_corners  # noqa: E402

DATA = ROOT / "data" / "futo" / "swipes_v2.npz"


def loosen(a: np.ndarray, rng, scale: tuple = (0.9, 1.1), p_round: float = 0.5) -> np.ndarray:
    """One training swipe (n, 3: x, y, ms), made looser at random. `scale` bounds the shrink or stretch of each
    axis about the swipe's centre; `p_round` is the share of swipes with rounded corners."""
    p = a.copy()
    c = p[:, :2].mean(0)
    p[:, :2] = (p[:, :2] - c) * rng.uniform(*scale, size=2) + c + rng.normal(0, 0.2, size=2)
    if rng.random() < p_round:
        p = np.asarray(round_corners(p, rng.uniform(0.0, 1.0)))
    r = rng.random()
    if r < 0.25 and len(p) >= 3:  # overshoot: the finger runs on past the last key, turning a little
        d = p[-1, :2] - p[max(0, len(p) - 4), :2]
        norm = float(np.linalg.norm(d))
        if norm > 1e-6:
            k = int(rng.integers(2, 10))
            turn = np.linspace(0, rng.uniform(-0.6, 0.6), k)
            step = rng.uniform(0.05, 0.1)
            ang = math.atan2(d[1], d[0]) + turn
            xy = p[-1, :2] + np.cumsum(np.stack([np.cos(ang), np.sin(ang)], axis=1) * step, axis=0)
            dt = max(1.0, float(p[-1, 2] - p[-2, 2]))
            p = np.concatenate([p, np.concatenate([xy, (p[-1, 2] + dt * np.arange(1, k + 1))[:, None]], axis=1)])
    elif r < 0.40 and len(p) >= 6:  # an early lift: the end of the path is missing
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))])
        keep = s <= max(0.6 * s[-1], s[-1] - rng.uniform(0.1, 0.5))
        if keep.sum() >= 3:
            p = p[keep]
    if rng.random() < 0.15:  # a lead-in: the finger lands a little away and slides to the first key
        k = int(rng.integers(2, 6))
        off = rng.normal(0, 0.3, size=2)
        xy = p[0, :2] + off[None] * np.linspace(1, 0, k + 1)[:-1, None]
        dt = max(1.0, float(p[1, 2] - p[0, 2]))
        p[:, 2] += dt * k
        p = np.concatenate([np.concatenate([xy, (dt * np.arange(k))[:, None]], axis=1), p])
    p[:, :2] += rng.normal(0, 0.02, size=(len(p), 2))
    if rng.random() < 0.5 and len(p) >= 4:  # a change of pace along the swipe
        knots = rng.normal(0, 0.4, size=4)
        warp = np.exp(np.interp(np.linspace(0, 1, len(p) - 1), np.linspace(0, 1, 4), knots))
        p[1:, 2] = p[0, 2] + np.cumsum(np.diff(p[:, 2]) * warp)
    if rng.random() < 0.15:  # no timestamps at all
        p[:, 2] = 0.0
    return p


class Swipes(torch.utils.data.Dataset):
    """FUTO's swipes, then each extra set repeated WEIGHT times: [(path, weight)]."""

    def __init__(self, pace: bool, scale: tuple = (0.9, 1.1), p_round: float = 0.5, extra: list | None = None):
        self.sources = [(DATA, 1)] + list(extra or [])
        self.sizes = [len(np.load(path)["offsets"]) - 1 for path, _ in self.sources]
        self.starts = np.cumsum([0] + [n * w for n, (_, w) in zip(self.sizes, self.sources)])
        self.n, self.pace, self.z, self.rng = int(self.starts[-1]), pace, None, None
        self.scale, self.p_round = scale, p_round

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self.z is None:
            self.z = []
            for path, _ in self.sources:
                z = np.load(path)
                self.z.append((z["words"], z["offsets"], z["points"], z["times"]))
            info = torch.utils.data.get_worker_info()
            self.rng = np.random.default_rng(info.seed if info else 0)
        k = int(np.searchsorted(self.starts, i, side="right")) - 1
        words, offsets, points, times = self.z[k]
        i = (i - int(self.starts[k])) % self.sizes[k]
        a, b = offsets[i], offsets[i + 1]
        path = np.concatenate([points[a:b].astype(np.float64), times[a:b].astype(np.float64)[:, None]], axis=1)
        return featurize(loosen(path, self.rng, self.scale, self.p_round), self.pace), collapse(str(words[i]))


def collate(batch):
    T = max(len(f) for f, _ in batch)
    feats = torch.zeros(len(batch), T, batch[0][0].shape[1])
    mask = torch.zeros(len(batch), T, dtype=torch.bool)
    for i, (f, _) in enumerate(batch):
        feats[i, : len(f)] = torch.from_numpy(f)
        mask[i, : len(f)] = True
    targets = torch.tensor([c for _, t in batch for c in t], dtype=torch.long)
    return feats, mask, targets, torch.tensor([len(t) for _, t in batch])


def evaluate(reader: SwipeReader, sets: dict) -> str:
    """Where the true word ranks among the reader's candidates, with no context."""
    reader.model.eval()
    reader._cache.clear()
    out = []
    for name, pairs in sets.items():
        ranks = []
        for path, word in pairs:
            cands = [w for w, _ in reader.candidates(path, top=50)[0]]
            ranks.append(cands.index(word) + 1 if word in cands else 10**6)
        r = np.array(ranks)
        out.append(f"{name}: " + " ".join(f"top{t} {np.mean(r <= t):.1%}" for t in (1, 3, 12, 50)))
    reader.model.train()
    return "   ".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--no-pace", action="store_true", help="leave out the pace input (timestamps)")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--scale", default="0.9,1.1", help="LO,HI: the shrink or stretch of each axis in training")
    ap.add_argument("--round", type=float, default=0.5, help="the share of training swipes with rounded corners")
    ap.add_argument("--extra", action="append", default=[], metavar="PATH:WEIGHT", help="another set of swipes")
    a = ap.parse_args()
    scale = tuple(float(v) for v in a.scale.split(","))
    extra = [(ROOT / x.rsplit(":", 1)[0], int(x.rsplit(":", 1)[1])) for x in a.extra]

    out = ROOT / "models" / f"reader-{a.name}"
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.txt", "a")

    def say(msg: str) -> None:
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    dev = best_device()
    model = Reader(pace=not a.no_pace).to(dev).train()
    data = Swipes(model.config["pace"], scale, a.round, extra)
    n = data.n
    reader = SwipeReader(model=model, device=dev)
    sets = {"FUTO": yardstick.futo_words(300), "user": yardstick.user_swipes()}
    say(f"{a.name}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, {n} swipes, {dev}, "
        f"config {model.config}, scale {scale}, round {a.round}, sources {list(zip(data.sizes, data.sources))}, "
        f"args {vars(a)}")
    loader = torch.utils.data.DataLoader(data, batch_size=a.batch, shuffle=True,
                                         num_workers=a.workers, collate_fn=collate, drop_last=True,
                                         persistent_workers=True, prefetch_factor=4)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 300) * (
        0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps)))))
    step, t0, tl = 0, time.time(), 0.0
    while step < a.steps:
        for feats, mask, targets, tlen in loader:
            logp = model(feats.to(dev), mask.to(dev))
            loss = F.ctc_loss(logp.transpose(0, 1).cpu(), targets, mask.sum(1), tlen, blank=0, zero_infinity=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step, tl = step + 1, tl + loss.item()
            if step % 300 == 0:
                el = time.time() - t0
                eta = time.strftime("%H:%M", time.localtime(time.time() + (a.steps - step) / (step / el)))
                say(f"step {step}/{a.steps} loss {tl / 300:.4f} {step / el:.1f} it/s ETA {eta} (local time)")
                tl = 0.0
            if step % a.eval_every == 0 or step >= a.steps:
                torch.save({"config": model.config, "state": model.state_dict()}, out / "reader.pt")
                say(f"EVAL step {step}: {evaluate(reader, sets)}")
            if step >= a.steps:
                break
    say(f"DONE {a.name} in {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
