"""Fine-tune the decoder (kb/model.py) on simulated sloppy touch input and real swiped sentences.

Training examples are simulated on the fly (kb/textsim.py) from data/corpus/ (dialogue, web text), so no two are
alike. Swiped words use real human swipes from FUTO's corpus where available, and a share of examples are whole
sentences swiped word by word by real people (data/futo/, built by scripts/build_futo.py).
Every --eval-every steps, held-out simulated messages and real swiped sentences are greedy-decoded.

  uv run python scripts/train.py --name NAME [--init runs/PREV/ckpt] [--steps 16000]
Writes runs/<name>/{log.jsonl, ckpt/ (latest), best/ (lowest word error rate on the real swiped sentences)}.
"""

import argparse
import gzip
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from transformers import AutoTokenizer

from kb.features import Featurizer
from kb.model import BASE, KbModel
from kb.textsim import real_swipes, round_corners, simulate, swipe_style
from kb.yardstick import word_errors

ROOT = Path(__file__).resolve().parent.parent
MAX_TARGET = 128
BUCKET = 16  # batches' worth of examples each worker sorts by length before cutting them into batches


def load_corpus(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def make_example(msg: dict, rng, feat: Featurizer, shorthand_frac: float, ctx_frac: float):
    shorthand = rng.random() < shorthand_frac
    events, target = simulate(msg["t"], rng, shorthand)
    context = [{"who": w, "text": t} for w, t in msg["c"]] if rng.random() < ctx_frac else []
    x = feat.encode(events, context, shorthand)
    labels = feat.tok(target, add_special_tokens=False).input_ids[:MAX_TARGET - 1] + [feat.tok.eos_token_id]
    return x, labels, target


def load_futo(path: Path) -> list[tuple[str, list[np.ndarray]]]:
    """Real swiped sentences: (target text, one swipe path per word). Only sentences of plain words."""
    out = []
    if path.exists():
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                target = re.sub(r"\s+", " ", re.sub(r"[.,?!;:\"()]", "", r["t"])).strip()
                if all(w.replace("'", "").isalpha() for w in target.split()):
                    out.append((target, [np.asarray(p, dtype=np.float32) for p in r["swipes"]]))
    return out


def make_futo_example(sent, feat: Featurizer, corner: float = 0.0):
    """A sentence a real person swiped word by word (their natural offsets kept); punctuation isn't swiped.
    `corner` rounds the swipes' corners further (kb/textsim.round_corners): swiping styles FUTO lacks."""
    target, paths = sent
    events = [{"type": "swipe", "layer": "abc", "pts": round_corners([[float(x), float(y), 16.0 * k]
                                                                       for k, (x, y) in enumerate(p)], corner)}
              for p in paths]
    x = feat.encode(events, [], False)
    labels = feat.tok(target, add_special_tokens=False).input_ids[:MAX_TARGET - 1] + [feat.tok.eos_token_id]
    return x, labels, target


class SimStream(IterableDataset):
    """Endless batches of examples: a real swiped sentence with probability futo_frac, else a simulated message from
    `web` (no context) with probability web_frac, else from the dialogue `corpus`.
    Inputs run from a few rows to several hundred, so each batch holds examples of similar length (less padding):
    up to `batch` of them, and fewer for long inputs, so a batch's padded input stays within `tokens` rows."""

    def __init__(self, corpus, tok_name, seed, shorthand_frac, ctx_frac, web, web_frac, futo, futo_frac, candidates,
                 batch, tokens):
        self.corpus, self.tok_name, self.seed, self.candidates = corpus, tok_name, seed, candidates
        self.web, self.web_frac, self.futo, self.futo_frac = web, web_frac, futo, futo_frac
        self.shorthand_frac, self.ctx_frac, self.batch, self.tokens = shorthand_frac, ctx_frac, batch, tokens

    def __iter__(self):
        info = get_worker_info()
        rng = np.random.default_rng([self.seed, info.id if info else 0])
        examples = self.examples(rng)
        while True:
            pool = sorted((next(examples) for _ in range(self.batch * BUCKET)), key=lambda e: len(e[0][0]))
            batches = [[]]
            for e in pool:  # ascending, so e is the longest so far
                if len(batches[-1]) == self.batch or (len(batches[-1]) + 1) * len(e[0][0]) > self.tokens:
                    batches.append([])
                batches[-1].append(e)
            for i in rng.permutation(len(batches)):
                yield collate(batches[i])

    def examples(self, rng):
        feat = Featurizer(AutoTokenizer.from_pretrained(self.tok_name), candidates=self.candidates)
        n, nw, nf = len(self.corpus), len(self.web), len(self.futo)
        while True:
            if nf and rng.random() < self.futo_frac:
                x, labels, _ = make_futo_example(self.futo[rng.integers(nf)], feat, swipe_style(rng))
            else:
                msg = self.web[rng.integers(nw)] if nw and rng.random() < self.web_frac else self.corpus[rng.integers(n)]
                x, labels, _ = make_example(msg, rng, feat, self.shorthand_frac, self.ctx_frac)
            yield x, labels


def collate(batch):
    """batch: list of ((ids, w, kind, geo, shape), labels) -> padded tensors (ids, w, kind, geo, shape, mask, labels)."""
    L = max(len(b[0][0]) for b in batch)
    T = max(len(b[1]) for b in batch)
    B, K = len(batch), batch[0][0][0].shape[1]
    ids = torch.zeros(B, L, K, dtype=torch.long)
    w = torch.zeros(B, L, K)
    kind = torch.zeros(B, L, dtype=torch.long)
    geo = torch.zeros(B, L, 4)
    shape = torch.zeros(B, L, batch[0][0][4].shape[1])
    mask = torch.zeros(B, L, dtype=torch.long)
    labels = torch.full((B, T), -100, dtype=torch.long)
    for i, ((bi, bw, bk, bg, bs), bl) in enumerate(batch):
        n = len(bi)
        ids[i, :n], w[i, :n], shape[i, :n] = torch.from_numpy(bi), torch.from_numpy(bw), torch.from_numpy(bs)
        kind[i, :n], geo[i, :n], mask[i, :n] = torch.from_numpy(bk.astype(np.int64)), torch.from_numpy(bg), 1
        labels[i, : len(bl)] = torch.tensor(bl)
    return ids, w, kind, geo, shape, mask, labels


@torch.inference_mode()
def generate(model, tok, items, device, batch=64, max_new=MAX_TARGET):
    """items: list of encoded inputs (ids, w, kind, geo, shape). Returns decoded strings, in order."""
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))  # similar lengths together: less padding
    out = [""] * len(items)
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        ids, w, kind, geo, shape, mask, _ = (t.to(device) for t in collate([(items[i], [0]) for i in idx]))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            gen = model.generate(ids, w, kind, geo, shape, mask, max_new_tokens=max_new)
        for i, o in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            out[i] = o.strip()
    return out


def build_eval(corpus, feat, n, seed):
    """(input, target, group) for n simulated messages; group is "exact" or "shorthand"."""
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(corpus), size=min(n, len(corpus)), replace=False)
    ev = []
    for i in picks:
        shorthand = rng.random() < 0.35
        x, _, target = make_example(corpus[i], rng, feat, shorthand_frac=float(shorthand), ctx_frac=0.7)
        ev.append((x, target, "shorthand" if shorthand else "exact"))
    return ev


def evaluate(model, tok, ev, device):
    model.eval()
    hyps = generate(model, tok, [e[0] for e in ev], device)
    model.train()
    res = {}
    for name in ("all", "exact", "shorthand", "futo", "futo_round"):
        pairs = [(h, e[1]) for h, e in zip(hyps, ev) if name in ("all", e[2])]
        if not pairs:
            continue
        errs = [word_errors(h, r) for h, r in pairs]
        res[name] = {"n": len(pairs), "em": round(float(np.mean([h == r for h, r in pairs])), 4),
                     "wer": round(sum(e for e, _ in errs) / max(1, sum(n for _, n in errs)), 4)}
    res["examples"] = [{"hyp": h, "ref": e[1], "group": e[2]} for h, e in list(zip(hyps, ev))[:4] + list(zip(hyps, ev))[-3:]]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=128, help="examples per batch, fewer for long inputs (--tokens)")
    ap.add_argument("--tokens", type=int, default=24576, help="padded input rows per batch at most")
    ap.add_argument("--grad-ckpt", action="store_true", help="recompute activations in the backward pass: less memory, bigger batches")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-n", type=int, default=1000)
    ap.add_argument("--shorthand-frac", type=float, default=0.35)
    ap.add_argument("--ctx-frac", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--web-frac", type=float, default=0.5, help="share of simulated examples from web text")
    ap.add_argument("--futo-frac", type=float, default=0.1, help="share of examples that are real swiped sentences")
    ap.add_argument("--futo-eval", type=int, default=1000, help="real swiped sentences in the eval; they pick best/")
    ap.add_argument("--candidates", choices=["on", "off"], default=None,
                    help="lexicon candidates for swipes in the input (default: as the checkpoint, else on)")
    ap.add_argument("--init", default=None, help="warm start from one of our checkpoints (default: the pretrained base)")
    a = ap.parse_args()

    out = ROOT / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = KbModel.load(a.init or BASE, candidates={"on": True, "off": False}.get(a.candidates))
    model = model.to(device).train()
    if a.grad_ckpt:
        model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    feat = model.featurizer(tok)
    print(f"{a.init or BASE}: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M params on {device}", flush=True)

    train = load_corpus(ROOT / "data" / "corpus" / "train.jsonl.gz")
    valid = load_corpus(ROOT / "data" / "corpus" / "valid.jsonl.gz")
    corpus = ROOT / "data" / "corpus"
    web = [m for f in sorted(corpus.glob("*_train.jsonl.gz")) for m in load_corpus(f)] if a.web_frac > 0 else []
    ev = build_eval(valid, feat, a.eval_n // 2, seed=1234)
    if web:
        web_valid = [m for f in sorted(corpus.glob("*_valid.jsonl.gz")) for m in load_corpus(f)]
        ev += build_eval(web_valid, feat, a.eval_n // 2, seed=4321)
    futo = load_futo(ROOT / "data" / "futo" / "sentences_train.jsonl.gz")
    futo_test = load_futo(ROOT / "data" / "futo" / "sentences_test.jsonl.gz")
    ev += [(x, t, "futo") for x, _, t in (make_futo_example(s, feat) for s in futo_test[:a.futo_eval])]
    # The same people's swipes with rounder corners: robustness to swiping styles FUTO lacks.
    ev += [(x, t, "futo_round") for x, _, t in (make_futo_example(s, feat, 0.6) for s in futo_test[:300])]
    real = real_swipes()  # load before the workers fork, so they share it
    print(f"corpus: {len(train)} dialogue + {len(web)} web messages, {len(futo)} real swiped sentences, "
          f"{len(real.offsets) - 1 if real else 0} real swipes; eval set {len(ev)}", flush=True)
    loader = DataLoader(SimStream(train, str(a.init or BASE), a.seed, a.shorthand_frac, a.ctx_frac, web, a.web_frac,
                                  futo, a.futo_frac, model.candidates, a.batch, a.tokens), batch_size=None,
                        num_workers=a.workers, prefetch_factor=2, persistent_workers=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps)))))
    log = open(out / "log.jsonl", "a")
    best = float("inf")
    t0 = time.time()
    tl, tn = 0.0, 0
    for step, batch in enumerate(loader, 1):
        ids, w, kind, geo, shape, mask, labels = (x.to(device, non_blocking=True) for x in batch)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = model(ids, w, kind, geo, shape, mask, labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        tl, tn = tl + loss.item(), tn + 1
        if step % 100 == 0 or step == a.steps:
            el = time.time() - t0
            eta = el / step * (a.steps - step)
            rec = {"step": step, "loss": round(tl / tn, 4), "lr": sched.get_last_lr()[0], "elapsed_s": round(el)}
            print(f"step {step}/{a.steps} loss {tl / tn:.4f} {step / el:.2f} it/s ETA {eta / 60:.0f} min", flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            tl, tn = 0.0, 0
        if step % a.eval_every == 0 or step == a.steps:
            res = evaluate(model, tok, ev, device)
            print(f"EVAL step {step}: " + json.dumps({k: v for k, v in res.items() if k != "examples"}), flush=True)
            for e in res["examples"]:
                print(f"   ref {e['ref']!r}\n   hyp {e['hyp']!r}", flush=True)
            log.write(json.dumps({"step": step, "eval": res}) + "\n"); log.flush()
            model.save(out / "ckpt", tok)
            score = res["futo"]["wer"] if "futo" in res else res["all"]["wer"]  # real swipes beat simulated
            if score < best:
                best = score
                model.save(out / "best", tok)
                print(f"BEST step {step}: WER {score:.4f}", flush=True)
        if step >= a.steps:
            break
    print(f"DONE {a.name}: best WER {best:.4f}, {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
