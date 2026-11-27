"""The reference for the MLX trainer (ios/Trainer): the same examples, split, order and LoRA start as
scripts/finetune_judge.py, and PyTorch's numbers on them.

  uv run python scripts/mlx_reference.py [--layers 20:29 --seed 0 --epochs 2]
  uv run python scripts/mlx_reference.py --from 2026-11-16 --to 2026-11-21 --epochs 0 \
      --examples data/phone/train-examples-L-sends.json      (one fold's examples for kbtrain; no reference)

It writes:
- data/phone/train-examples-sends.json (or --examples): the token ids of each example (the prompt, then the send), the length of the
  prompt, the held-out and training lists, and the order of the training examples in each of 8 epochs. As
  finetune_judge.py makes them: the user's sends of the days (default: all), a tenth held out (seeded), Python's random.Random(seed).
- data/phone/train-init-a.safetensors (not with --epochs 0): the LoRA's A matrices at the start (B starts at 0), from
  finetune_judge.wrap after torch.manual_seed(seed). Names: "<layer>.<module>" (e.g. "20.q_proj").
- results/mlx_parity/<UTC>-torch-ref.json: the base judge's held-out loss; then a training with no dropout from
  that start, in that order: the loss of the first 5 batches, and the train and held-out loss of each epoch. No
  send text.

The MLX trainer, given the same files and no dropout, must give the same numbers to about 1e-3 (fp32 on two GPUs).
"""
import argparse
import datetime
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from safetensors.torch import save_file  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from finetune_judge import batches, encode, mean_loss, user_examples, wrap  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=ROOT / "data" / "models" / "smollm2-135m")
    ap.add_argument("--layers", default="20:29")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=2, help="epochs of the reference training")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--from", dest="lo", default="2000-01-01", help="the first day of sends to train on (Pacific)")
    ap.add_argument("--to", dest="hi", default="2999-12-31", help="the last day of sends to train on (Pacific)")
    ap.add_argument("--skip", default=None, help="FIRST:LAST, days not to train on (Pacific)")
    ap.add_argument("--max-sends", type=int, default=0, help="train on only the latest N sends of the days")
    ap.add_argument("--examples", type=Path, default=ROOT / "data" / "phone" / "train-examples-sends.json")
    a = ap.parse_args()
    if "sends" not in a.examples.name:
        sys.exit("the examples file holds the user's sends: its name must hold 'sends' (.gitignore)")
    stamp, t0 = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ"), time.time()
    git = lambda *x: subprocess.run(["git", "-C", str(ROOT), *x], capture_output=True, text=True).stdout.strip()  # noqa: E731
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(a.base)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0

    # As finetune_judge.main: the order of these calls fixes the random numbers.
    torch.manual_seed(a.seed)
    ex = user_examples(a.lo, a.hi, tuple(a.skip.split(":")) if a.skip else None)
    if a.max_sends:
        ex = ex[-a.max_sends:]
    random.Random(a.seed).shuffle(ex)
    nval = max(1, len(ex) // 10)
    val = [encode(tok, *e) for e in ex[:nval]]
    train = [encode(tok, *e) for e in ex[nval:]]
    rng = random.Random(a.seed)
    orders = []
    for _ in range(8):
        idx = list(range(len(train)))
        rng.shuffle(idx)
        orders.append(idx)
    first, last = (int(x) for x in a.layers.split(":"))
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32)
    loras = wrap(model, a.rank, a.alpha, range(first, last + 1))
    init = {}
    for key, lo in loras:
        parts = key.split(".")  # model.layers.<i>.<part>.<name>.weight
        init[f"{parts[2]}.{parts[4]}"] = lo.a.detach().clone().contiguous()
    out = ROOT / "data" / "phone"
    a.examples.write_text(json.dumps({
        "layers": [first, last], "rank": a.rank, "alpha": a.alpha, "seed": a.seed,
        "val": [{"ids": x, "prompt": p} for x, p in val], "train": [{"ids": x, "prompt": p} for x, p in train],
        "orders": orders}))
    print(f"wrote {a.examples.relative_to(ROOT)}: {len(val)} held-out and {len(train)} training examples", flush=True)
    if a.epochs == 0:
        return
    save_file(init, out / "train-init-a.safetensors")

    # The reference: no dropout, the same start and order.
    for _, lo in loras:
        lo.drop.p = 0.0
    model.to(dev)
    params = [p for _, lo in loras for p in (lo.a, lo.b)]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    res = {"commit": git("rev-parse", "HEAD"), "dirty": len(git("status", "--porcelain", "-uno").splitlines()),
           "command": " ".join(sys.argv), "start": stamp, "torch": torch.__version__, "device": str(dev),
           "held_out": len(val), "train": len(train),
           "held_out_tokens": sum(len(x) - p for x, p in val), "base_held_out_loss": mean_loss(model, val, dev, pad),
           "first_batches": [], "epochs": []}
    print(f"base held-out loss {res['base_held_out_loss']:.5f}", flush=True)
    for ep in range(a.epochs):
        model.train()
        tl, tn = 0.0, 0
        for ids, att, lab in batches([train[i] for i in orders[ep]], a.batch, dev, pad):
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            if len(res["first_batches"]) < 5:
                res["first_batches"].append(float(loss))
            tl, tn = tl + float(loss), tn + 1
        v = mean_loss(model, val, dev, pad)
        res["epochs"].append({"train": tl / tn, "held_out": v})
        print(f"epoch {ep + 1}: train {tl / tn:.5f}, held out {v:.5f} ({time.time() - t0:.0f} s)", flush=True)
    res["seconds"] = round(time.time() - t0)
    rep = ROOT / "results" / "mlx_parity" / f"{stamp}-torch-ref.json"
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(res, indent=1))
    print(f"wrote {rep.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
