"""A per-user LoRA on the judge: should the app fine-tune the judge on the user's own sends? This runs the test on
the Mac.

  uv run python scripts/finetune_judge.py --name L --from 2026-11-16 --to 2026-11-21
  uv run python scripts/finetune_judge.py --name soda --corpus soda --n 480     (the control: general text)
  uv run python scripts/finetune_judge.py --name Lr --from 2026-11-16 --to 2026-11-21 --replay 1

The examples:
- the user's sends (kb/yardstick.labelled_sends, with kb/prefix.history's filters and no send with 6 digits or more)
  whose day, in Pacific time, is from --from to --to, both included;
- or, with --corpus soda, --n turns of SODA's training split (data/corpus/train.jsonl.gz), with no conversation.
With --replay R, R times as many FineWeb sentences (data/corpus/web_train.jsonl.gz) join the training examples, in
the same format with no conversation, so that the judge keeps its general text. The held-out examples stay the
user's. Each example is the judge's prompt for the send (kb/decoder.Decoder.prompt: the header and the conversation), then
" " and the send. The loss is on the send's tokens only, as the judge scores only those.

LoRA of rank --rank on every linear layer of attention and MLP; the base weights stay frozen. A tenth of the
examples (seeded) is held out. Training keeps the epoch with the lowest held-out loss. The script then writes the
merged model at each --scales value (the LoRA's strength: 0 is the base) to
data/models/<base>-sends-lora-<name>-s<100 x scale>, the adapter alone (PEFT's format, for llama.cpp's
convert_lora_to_gguf.py) to data/models/<base>-sends-lora-<name>-adapter, and a report results/finetune/<UTC>-<name>-train.txt with no
send text in it. The report gives the loss in nats per token at each scale: on the held-out examples, on 200 SODA
validation turns and on FUTO's 300 test sentences (the yardstick's).

Check: each merged model, saved and loaded again, must give the LoRA model's logits (to 1e-2; a wrong merge is off
by 0.1 or more). If not, it stops.
"""

import argparse
import datetime
import gzip
import json
import math
import random
import subprocess
import sys
import time
import zoneinfo
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from kb import prefix, yardstick  # noqa: E402
from kb.decoder import DEFAULTS, Decoder  # noqa: E402

PT = zoneinfo.ZoneInfo("America/Los_Angeles")
TARGETS = {"self_attn": ("q_proj", "k_proj", "v_proj", "o_proj"), "mlp": ("gate_proj", "up_proj", "down_proj")}
MAX_PROMPT = 256  # tokens of prompt kept, from the end


class LoRA(nn.Module):
    """y = W x + mult * (alpha / r) * B A x, with B = 0 at the start (Hu et al. 2021)."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, r))
        self.k, self.mult = alpha / r, 1.0
        self.drop = nn.Dropout(0.05)

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.a.T @ self.b.T) * (self.k * self.mult)

    def delta(self) -> torch.Tensor:
        return (self.b @ self.a) * self.k


def wrap(model, r, alpha, layers: range | None = None) -> list[tuple[str, LoRA]]:
    for p in model.parameters():
        p.requires_grad_(False)
    out = []
    for i, layer in enumerate(model.model.layers):
        if layers is not None and i not in layers:
            continue
        for part, names in TARGETS.items():
            mod = getattr(layer, part)
            for n in names:
                lo = LoRA(getattr(mod, n), r, alpha)
                setattr(mod, n, lo)
                out.append((f"model.layers.{i}.{part}.{n}.weight", lo))
    return out


def day(ts: float) -> str:
    return datetime.datetime.fromtimestamp(ts, PT).strftime("%Y-%m-%d")


def user_examples(lo: str, hi: str, skip: tuple[str, str] | None = None) -> list[tuple[str, str]]:
    """(prompt, text) for the user's sends from day lo to day hi, except the days in `skip` (first, last). A send
    that the user flagged in the keyboard is left out."""
    out = []
    for r, ref in yardstick.labelled_sends():
        if (r.get("flagged") or not ref.strip() or ref.strip().lower() == "test"
                or str(r.get("session", "")).startswith("ios-sim")
                or prefix.has_digits(ref) or not lo <= day(r["ts"]) <= hi
                or (skip and skip[0] <= day(r["ts"]) <= skip[1])):
            continue
        out.append((r["ts"], Decoder.prompt(r.get("context", []), "", DEFAULTS["header"]), ref.strip()))
    return [(p, t) for _, p, t in sorted(out, key=lambda x: x[0])]  # oldest first


def corpus(path: Path, n: int, seed: int) -> list[str]:
    with gzip.open(path, "rt") as f:
        rows = [json.loads(line)["t"] for line in f]
    rows = [t for t in rows if 2 <= len(t.split()) <= 40]
    return random.Random(seed).sample(rows, n)


def encode(tok, prompt: str, text: str) -> tuple[list[int], int]:
    p = tok(prompt).input_ids[-MAX_PROMPT:]
    m = tok(" " + text, add_special_tokens=False).input_ids[:128]
    return p + m, len(p)


def batches(items, size, dev, pad):
    for k in range(0, len(items), size):
        chunk = items[k:k + size]
        L = max(len(ids) for ids, _ in chunk)
        ids = torch.full((len(chunk), L), pad, dtype=torch.long)
        lab = torch.full((len(chunk), L), -100, dtype=torch.long)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        for j, (x, np_) in enumerate(chunk):
            ids[j, :len(x)] = torch.tensor(x)
            lab[j, np_:len(x)] = torch.tensor(x[np_:])
            att[j, :len(x)] = 1
        yield ids.to(dev), att.to(dev), lab.to(dev)


@torch.no_grad()
def mean_loss(model, items, dev, pad) -> float:
    """Nats per message token, over all the items' message tokens."""
    model.eval()
    tot, n = 0.0, 0
    for ids, att, lab in batches(items, 32, dev, pad):
        logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
        y = lab[:, 1:]
        ce = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100,
                                         reduction="sum")
        tot, n = tot + float(ce), n + int((y != -100).sum())
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--from", dest="lo", default="2000-01-01", help="the first day of sends to train on (Pacific)")
    ap.add_argument("--to", dest="hi", default="2999-12-31", help="the last day of sends to train on (Pacific)")
    ap.add_argument("--skip", default=None, help="FIRST:LAST, days not to train on (Pacific)")
    ap.add_argument("--corpus", choices=["soda"], default=None, help="train on general text instead (the control)")
    ap.add_argument("--n", type=int, default=480, help="--corpus: how many turns")
    ap.add_argument("--replay", type=float, default=0, help="FineWeb sentences to add, per training example")
    ap.add_argument("--base", type=Path, default=ROOT / "data" / "models" / "smollm2-135m")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--scales", default="1,0.5")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layers", default=None, help="FIRST:LAST, the layers that get a LoRA (default: all)")
    ap.add_argument("--max-sends", type=int, default=0, help="train on only the latest N sends of the days")
    a = ap.parse_args()

    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout.strip()

    commit, dirty = git("rev-parse", "HEAD"), len(git("status", "--porcelain", "-uno").splitlines())
    stamp, t0 = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ"), time.time()
    report = ROOT / "results" / "finetune" / f"{stamp}-{a.name}-train.txt"
    torch.manual_seed(a.seed)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(a.base)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0

    if a.corpus:
        ex = [(DEFAULTS["header"] + "me:", t) for t in corpus(ROOT / "data" / "corpus" / "train.jsonl.gz", a.n, a.seed)]
    else:
        ex = user_examples(a.lo, a.hi, tuple(a.skip.split(":")) if a.skip else None)
        if a.max_sends:
            ex = ex[-a.max_sends:]  # the latest, as a phone that has seen only so many sends
    random.Random(a.seed).shuffle(ex)
    nval = max(1, len(ex) // 10)
    val = [encode(tok, *e) for e in ex[:nval]]
    train = [encode(tok, *e) for e in ex[nval:]]
    nrep = round(a.replay * len(train))
    if nrep:
        train += [encode(tok, DEFAULTS["header"] + "me:", t)
                  for t in corpus(ROOT / "data" / "corpus" / "web_train.jsonl.gz", nrep, a.seed)]
    soda = [encode(tok, DEFAULTS["header"] + "me:", t)
            for t in corpus(ROOT / "data" / "corpus" / "valid.jsonl.gz", 200, a.seed)]
    futo = [encode(tok, DEFAULTS["header"] + "me:", c["ref"]) for c in yardstick.futo(300)]
    lines = [f"commit {commit}\ntracked files changed at the start: {dirty}\nstart {stamp}\n"
             f"command {' '.join(sys.argv)}\npython {sys.version.split()[0]} torch {torch.__version__}\n",
             f"examples: {len(train)} to train ({nrep} of them FineWeb; {sum(len(x) - p for x, p in train)} message tokens), "
             f"{len(val)} held out"]
    print(lines[-1], flush=True)

    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32)
    layers = None
    if a.layers:
        first, last = (int(x) for x in a.layers.split(":"))
        layers = range(first, last + 1)
    loras = wrap(model, a.rank, a.alpha, layers)
    model.to(dev)
    params = [p for _, lo in loras for p in (lo.a, lo.b)]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    best = (mean_loss(model, val, dev, pad), 0, [p.detach().clone() for p in params])
    lines.append(f"epoch 0: held-out loss {best[0]:.4f} nats/token")
    print(lines[-1], flush=True)
    rng = random.Random(a.seed)
    for ep in range(1, a.epochs + 1):
        model.train()
        order = train[:]
        rng.shuffle(order)
        tl, tn = 0.0, 0
        for ids, att, lab in batches(order, a.batch, dev, pad):
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl, tn = tl + float(loss), tn + 1
        v = mean_loss(model, val, dev, pad)
        lines.append(f"epoch {ep}: train loss {tl / tn:.4f}, held-out loss {v:.4f} nats/token")
        print(lines[-1], f"({time.time() - t0:.0f} s)", flush=True)
        if v < best[0]:
            best = (v, ep, [p.detach().clone() for p in params])
    with torch.no_grad():
        for p, q in zip(params, best[2]):
            p.copy_(q)
    lines.append(f"kept epoch {best[1]}")

    # The adapter itself, in PEFT's format (names and shapes), at full strength: llama.cpp applies it with a scale.
    from safetensors.torch import save_file
    adir = ROOT / "data" / "models" / f"{a.base.name}-sends-lora-{a.name}-adapter"
    adir.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for key, lo in loras:
        stem = "base_model.model." + key.removesuffix(".weight")
        tensors[stem + ".lora_A.weight"] = lo.a.detach().cpu().contiguous()
        tensors[stem + ".lora_B.weight"] = lo.b.detach().cpu().contiguous()
    save_file(tensors, adir / "adapter_model.safetensors")
    (adir / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "r": a.rank, "lora_alpha": a.alpha, "lora_dropout": 0.05,
        "bias": "none", "fan_in_fan_out": False, "base_model_name_or_path": str(a.base),
        "target_modules": [n for names in TARGETS.values() for n in names]}, indent=1))
    lines.append(f"wrote the adapter {adir.relative_to(ROOT)}")

    scales = [float(s) for s in a.scales.split(",") if s]  # --scales "": the adapter only, no merged model
    lines.append("\nloss in nats/token by scale (0 is the base):")
    lines.append(f"{'scale':>6} {'held out':>9} {'SODA':>7} {'FUTO':>7}")
    for s in [0.0] + scales:
        for _, lo in loras:
            lo.mult = s
        lines.append(f"{s:6.2f} {mean_loss(model, val, dev, pad):9.4f} {mean_loss(model, soda, dev, pad):7.4f} "
                     f"{mean_loss(model, futo, dev, pad):7.4f}")
        print(lines[-1], flush=True)

    probe = [encode(tok, DEFAULTS["header"] + "me:", t) for t in ("see you at the station", "can you fix the tests")]
    for s in scales:
        for _, lo in loras:
            lo.mult = s
        out = ROOT / "data" / "models" / f"{a.base.name}-sends-lora-{a.name}-s{round(100 * s)}"
        merged = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32)
        sd = merged.state_dict()
        with torch.no_grad():
            for key, lo in loras:
                sd[key] += (s * lo.delta()).cpu()
        merged.load_state_dict(sd)
        merged.save_pretrained(out)
        tok.save_pretrained(out)
        again = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32).to(dev).eval()
        model.eval()
        with torch.no_grad():
            diff = max(float((model(input_ids=torch.tensor([x], device=dev)).logits
                              - again(input_ids=torch.tensor([x], device=dev)).logits).abs().max()) for x, _ in probe)
        lines.append(f"scale {s}: wrote {out.relative_to(ROOT)}; logits, merged against LoRA: max |diff| {diff:.2e}")
        print(lines[-1], flush=True)
        if diff > 1e-2:
            sys.exit("the merged model does not match the LoRA model")
        del merged, again

    lines.append(f"\nend {datetime.datetime.now(datetime.UTC).strftime('%Y%m%dT%H%M%SZ')} ({time.time() - t0:.0f} s)")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n")
    print(f"wrote {report.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
