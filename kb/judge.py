"""The judge: a pretrained causal language model that scores text. It is never trained on typing.

The decoder (kb/decoder.py) keeps many partial messages (hypotheses) alive and grows them word by word. Here each
hypothesis is a row in a pool: the attention keys and values of its tokens, and the log-probabilities of its
next token. `step` feeds one token to many rows in one batched pass, so a candidate word costs one small step,
not a pass over the whole message. All rows share the prompt (the conversation); its cache is computed once.

Rows hold messages of different lengths. Each pass pads them to the longest, masks the padding, and gives every
new token its true position, so the scores equal those of a plain pass over the whole text (tests/test_judge.py).
"""

from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / "models" / "judge"
# The judge that the phone runs: SmolLM2 135M in 8 bits, on llama.cpp. The tests use it. A test whose check must be
# exact uses the same model in f32: 8-bit scores move with the makeup of a batch (tests/test_judge.py).
PHONE_JUDGE = ROOT / "data" / "models" / "smollm2-135m-q8"
PHONE_JUDGE_F32 = ROOT / "data" / "models" / "smollm2-135m-f32"
ROOT_ROW = 0  # the row of the empty message: the prompt alone


class _Pass:
    """Stands in for the model's cache during one batched pass: hands each layer the prompt's and the parent rows'
    keys and values, and keeps the new token's."""

    def __init__(self, prompt, pool, parents: torch.Tensor, lmax: int):
        self.prompt, self.pool, self.parents, self.lmax = prompt, pool, parents, lmax
        self.past: dict[int, torch.Tensor] = {}
        self.new: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def update(self, keys, values, layer_idx, *args, **kwargs):
        past = self.pool[layer_idx][self.parents, :, :, : self.lmax]  # (R, 2, heads, lmax, dim)
        head = self.prompt[layer_idx].expand(past.shape[0], -1, -1, -1, -1)
        self.past[layer_idx], self.new[layer_idx] = past, (keys, values)
        return (torch.cat([head[:, 0], past[:, 0], keys], dim=2), torch.cat([head[:, 1], past[:, 1], values], dim=2))


class Judge:
    def __init__(self, path: Path | None = None, device: torch.device | None = None, dtype: torch.dtype | None = None,
                 rows: int = 1024, max_tokens: int = 128):
        path = Path(path or DEFAULT_PATH)
        self.name = path.resolve().name
        if device is None:
            device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        if dtype is None:
            dtype = torch.float32 if device.type == "cpu" else torch.float16
        self.dev, self.dtype = device, dtype
        self.tok = AutoTokenizer.from_pretrained(path)
        self.lm = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device).eval()
        cfg = self.lm.config
        self.layers = cfg.num_hidden_layers
        heads = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
        dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        self.max_tokens, self.rows = max_tokens, rows
        self.pool = [torch.zeros(rows, 2, heads, max_tokens, dim, dtype=dtype, device=device) for _ in range(self.layers)]
        self.logp = torch.zeros(rows, cfg.vocab_size, dtype=torch.float32, device=device)
        self.length = np.zeros(rows, dtype=np.int64)
        self.free_rows: list[int] = []
        self.prompt, self.prompt_text, self.prompt_len = None, None, 0
        self.epoch = 0  # goes up when the prompt changes: rows from an earlier epoch are gone
        self._tokens: dict[str, list[int]] = {}
        self.passes = 0

    # ---- the prompt
    @torch.inference_mode()
    def set_prompt(self, text: str) -> None:
        """The text every message follows (the conversation so far). A new prompt empties the pool."""
        if text == self.prompt_text:
            return
        ids = self.tok(text).input_ids or [self.lm.config.bos_token_id]
        out = self.lm(input_ids=torch.tensor([ids], device=self.dev), use_cache=True)
        self.prompt = [torch.stack([layer.keys, layer.values], dim=1) for layer in out.past_key_values.layers]
        self.prompt_text, self.prompt_len = text, len(ids)
        self.logp[ROOT_ROW] = torch.log_softmax(out.logits[0, -1].float(), -1)
        self.length[:] = 0
        self.free_rows = list(range(self.rows - 1, ROOT_ROW, -1))
        self.epoch += 1

    # ---- text to tokens
    def tokens(self, chunk: str) -> list[int]:
        """Token ids of a piece of message text, such as " word" or "." (cached)."""
        ids = self._tokens.get(chunk)
        if ids is None:
            ids = self._tokens[chunk] = self.tok(chunk, add_special_tokens=False).input_ids
        return ids

    # ---- rows
    def next_logp(self, rows: list[int], toks: list[int]) -> np.ndarray:
        """log P(tok | row's text) for each (row, token) pair."""
        r = torch.tensor(rows, device=self.dev)
        t = torch.tensor(toks, device=self.dev)
        return self.logp[r, t].cpu().numpy()

    def release(self, rows) -> None:
        for r in rows:
            if r != ROOT_ROW:
                self.free_rows.append(r)

    def room(self, row: int) -> int:
        """How many more tokens this row can take."""
        return self.max_tokens - int(self.length[row])

    def step(self, parents: list[int], toks: list[int]) -> list[int]:
        """Feed one token to each parent row. Returns the new rows (the parents stay as they are)."""
        return self.feed(parents, [[t] for t in toks])[0]

    @torch.inference_mode()
    def feed(self, parents: list[int], seqs: list[list[int]]) -> tuple[list[int], list[list[float]]]:
        """Feed a few tokens to each parent row, in one batched pass. Returns the new rows (the parents stay as
        they are) and, per row, log P of each of its tokens after the first, given the tokens before it."""
        n, q = len(parents), max(len(x) for x in seqs)
        if n > len(self.free_rows):
            raise RuntimeError("judge pool is full")
        lens = self.length[parents]
        qs = np.array([len(x) for x in seqs])
        if int((lens + qs).max()) > self.max_tokens:
            raise RuntimeError("message too long for the judge pool")
        lmax = int(lens.max())
        dev = self.dev
        par = torch.tensor(parents, device=dev)
        lens_t, qs_t = torch.from_numpy(lens).to(dev), torch.from_numpy(qs).to(dev)
        ids = torch.zeros(n, q, dtype=torch.long)
        for i, x in enumerate(seqs):
            ids[i, : len(x)] = torch.tensor(x)
        # Each new token sees the prompt, its row's own tokens, and the new tokens up to itself.
        steps = torch.arange(q, device=dev)
        old = (torch.arange(lmax, device=dev)[None] < lens_t[:, None])[:, None, :].expand(n, q, lmax)
        new = (steps[None, :] <= steps[:, None])[None] & (steps[None, None, :] < qs_t[:, None, None])
        mask = torch.cat([torch.ones(n, q, self.prompt_len, dtype=torch.bool, device=dev), old, new], dim=2)[:, None]
        cache = _Pass(self.prompt, self.pool, par, lmax)
        out = self.lm(input_ids=ids.to(dev), past_key_values=cache, attention_mask=mask,
                      position_ids=self.prompt_len + lens_t[:, None] + steps[None, :], use_cache=True)
        children = [self.free_rows.pop() for _ in range(n)]
        ch = torch.tensor(children, device=dev)
        r_idx = torch.repeat_interleave(torch.arange(n, device=dev), qs_t)  # the valid (row, step) pairs
        j_idx = torch.cat([torch.arange(k, device=dev) for k in qs.tolist()])
        for i in range(self.layers):
            block = self.pool[i]
            block[ch, :, :, :lmax] = cache.past[i]
            k, v = cache.new[i]
            block[ch[r_idx], :, :, lens_t[r_idx] + j_idx] = torch.stack([k, v], dim=1)[r_idx, :, :, j_idx]
        rows = torch.arange(n, device=dev)
        self.logp[ch] = torch.log_softmax(out.logits[rows, qs_t - 1].float(), -1)
        self.length[children] = lens + qs
        self.passes += 1
        inner = j_idx < qs_t[r_idx] - 1  # steps whose next token is also in the row's sequence
        scores: list[list[float]] = [[] for _ in range(n)]
        if bool(inner.any()):
            ri, ji = r_idx[inner], j_idx[inner]
            lp = torch.log_softmax(out.logits[ri, ji].float(), -1)
            got = lp[torch.arange(len(ri), device=dev), ids.to(dev)[ri, ji + 1]].cpu().tolist()
            for r, v in zip(ri.tolist(), got):
                scores[r].append(v)
        return children, scores

    # ---- a plain pass, for tests and slow paths
    @torch.inference_mode()
    def score_text(self, ids: list[int]) -> float:
        """Sum of log P of the message tokens `ids` after the prompt, by one pass over the whole text."""
        full = (self.tok(self.prompt_text).input_ids or [self.lm.config.bos_token_id]) + ids
        logits = self.lm(input_ids=torch.tensor([full], device=self.dev)).logits[0].float()
        lp = torch.log_softmax(logits, -1)
        pos = torch.arange(self.prompt_len - 1, len(full) - 1, device=self.dev)
        return float(lp[pos, torch.tensor(ids, device=self.dev)].sum())


def make_judge(path: Path | None = None):
    """The judge in folder `path`: a Hugging Face model (Judge), or the judge on llama.cpp (kb/judge_llama.py) when
    the folder holds a `llama.json`."""
    path = Path(path or DEFAULT_PATH)
    if (path / "llama.json").exists():
        from .judge_llama import LlamaJudge

        return LlamaJudge(path)
    return Judge(path)
