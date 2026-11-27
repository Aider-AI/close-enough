"""The judge on llama.cpp, with the phone's numbers: the same interface as kb/judge.py, for the yardstick.

The keyboard runs the judge with llama.cpp on the phone's CPU, from an 8-bit GGUF file.
This class runs that code on the Mac (ios/Judge/llama_judge.c, built by `scripts/build_llama.sh judge`), so that
the decoder's word errors show the phone's numbers: 8-bit weights, an 8-bit cache and llama.cpp's kernels.

A judge row is a llama.cpp sequence in one unified cache. A child row gets its parent's cells (shared, not copied),
then its new tokens. The pool has 1024 rows, as in kb/judge.py. llama.cpp allows 256 sequences; our build allows 1024
(scripts/build_llama.sh).

A judge of this kind is a folder with a `llama.json`:
    {"gguf": "../../probe/judge-probe.gguf", "tokenizer": "../smollm2-135m", "kv": "q8_0",
     "n_ctx": 16384, "n_batch": 512, "threads": 8}
With "lora": "adapter.gguf" and "lora_scale": 0.5, llama.cpp applies a LoRA adapter on top of the GGUF's weights
(ios/Judge/llama_judge.c, lj_set_lora): the per-user judge as a small file beside the shared one.
The paths are relative to the folder. The tokenizer is the Hugging Face one, as in kb/judge.py, so that both judges
read the same tokens. kb/judge.py's `make_judge` picks this class for such a folder.
"""

import ctypes
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
LIB = ROOT / "vendor" / "build" / "macosx" / "libjudge.dylib"
ROOT_ROW = 0

_i32p = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
_i8p = np.ctypeslib.ndpointer(dtype=np.int8, flags="C_CONTIGUOUS")
_f32p = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")


def _load():
    lib = ctypes.CDLL(str(LIB))
    lib.lj_open.restype = ctypes.c_void_p
    lib.lj_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.lj_close.argtypes = [ctypes.c_void_p]
    lib.lj_set_lora.restype = ctypes.c_int
    lib.lj_set_lora.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_float]
    lib.lj_n_vocab.restype = ctypes.c_int
    lib.lj_n_vocab.argtypes = [ctypes.c_void_p]
    lib.lj_weights.restype = ctypes.c_char_p
    lib.lj_weights.argtypes = [ctypes.c_void_p]
    lib.lj_decode.restype = ctypes.c_int
    lib.lj_decode.argtypes = [ctypes.c_void_p, ctypes.c_int, _i32p, _i32p, _i32p, _i8p, _f32p]
    for f in (lib.lj_seq_cp,):
        f.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.lj_seq_rm.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.lj_clear.argtypes = [ctypes.c_void_p]
    return lib


class LlamaJudge:
    def __init__(self, path: Path, rows: int = 1024, max_tokens: int = 128):
        path = Path(path)
        spec = json.loads((path / "llama.json").read_text())
        self.name = path.resolve().name
        self.spec = spec
        tok_dir = (path / spec["tokenizer"]).resolve()
        self.tok = AutoTokenizer.from_pretrained(tok_dir)
        self.bos = AutoConfig.from_pretrained(tok_dir).bos_token_id
        self.lib = _load()
        gguf = str((path / spec["gguf"]).resolve()).encode()
        self.h = self.lib.lj_open(gguf, spec.get("n_ctx", 16384), rows, spec.get("n_batch", 512),
                                  int(spec.get("kv", "q8_0") == "q8_0"), spec.get("threads", 8))
        if not self.h:
            raise RuntimeError(f"llama.cpp could not open {gguf.decode()}")
        if spec.get("lora"):
            lora = str((path / spec["lora"]).resolve()).encode()
            if self.lib.lj_set_lora(self.h, lora, float(spec.get("lora_scale", 1.0))):
                raise RuntimeError(f"llama.cpp could not apply the adapter {lora.decode()}")
        self.nv = self.lib.lj_n_vocab(self.h)
        self.weights = self.lib.lj_weights(self.h).decode()  # "all F32", "Q8_0", ...
        self.max_tokens, self.rows = max_tokens, rows
        self.logp = np.zeros((rows, self.nv), dtype=np.float32)
        self.length = np.zeros(rows, dtype=np.int64)
        self.free_rows: list[int] = []
        self.prompt_text, self.prompt_len, self.prompt_ids = None, 0, []
        self.epoch = 0
        self._tokens: dict[str, list[int]] = {}
        self.passes = 0
        # The cells in use: each row holds the cells of its chain of segments (the new tokens of each feed that led
        # to it). A segment's cells are free when no row holds it. The peaks size the phone's cache.
        self._chain: dict[int, list[int]] = {}
        self._seg_n: dict[int, int] = {}
        self._seg_ref: dict[int, int] = {}
        self._next_seg = 0
        self.cells = self.cells_max = 0
        self.live_max = 0
        self.fulls = 0  # how often the pool was full (the decoder then starts its memory over)
        # Optional: a list that gets one record per call of set_prompt, feed or release, with its time in ms. The
        # judge probe (ios/Probe/judge_replay.c) replays such a trace on the phone.
        self.trace: list | None = None

    def __del__(self):
        h, self.h = getattr(self, "h", None), None
        if h:
            self.lib.lj_close(h)

    # ---- llama.cpp
    def _decode(self, tok, seq, pos, want) -> np.ndarray:
        n = len(tok)
        want = np.asarray(want, dtype=np.int8)
        out = np.empty((int(want.sum()), self.nv), dtype=np.float32)
        rc = self.lib.lj_decode(self.h, n, np.asarray(tok, dtype=np.int32), np.asarray(seq, dtype=np.int32),
                                np.asarray(pos, dtype=np.int32), want, out)
        if rc == 1:
            self.fulls += 1
            raise RuntimeError("judge pool is full: no room in llama.cpp's cache")
        if rc != 0:
            raise RuntimeError(f"llama.cpp failed: {rc}")
        return out

    # ---- the prompt
    def set_prompt(self, text: str) -> None:
        """The text every message follows (the conversation so far). A new prompt empties the pool."""
        if text == self.prompt_text:
            return
        t0 = time.perf_counter()
        ids = self.tok(text).input_ids or [self.bos]
        self.lib.lj_clear(self.h)
        n = len(ids)
        want = np.zeros(n, dtype=np.int8)
        want[-1] = 1
        out = self._decode(ids, np.zeros(n, dtype=np.int32), np.arange(n, dtype=np.int32), want)
        self.logp[ROOT_ROW] = torch.log_softmax(torch.from_numpy(out[0]), -1).numpy()
        self.prompt_text, self.prompt_len, self.prompt_ids = text, n, list(ids)
        self.length[:] = 0
        self.free_rows = list(range(self.rows - 1, ROOT_ROW, -1))
        self.epoch += 1
        self._chain, self._seg_n, self._seg_ref = {ROOT_ROW: []}, {}, {}
        self.cells = n
        self.cells_max = max(self.cells_max, n)
        if self.trace is not None:
            self.trace.append({"op": "prompt", "tokens": n, "ms": round(1000 * (time.perf_counter() - t0), 3)})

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
        return self.logp[np.asarray(rows), np.asarray(toks)]

    def release(self, rows) -> None:
        t0 = time.perf_counter()
        for r in rows:
            if r == ROOT_ROW:
                continue
            self.lib.lj_seq_rm(self.h, int(r))
            for s in self._chain.pop(r, []):
                self._seg_ref[s] -= 1
                if self._seg_ref[s] == 0:
                    self.cells -= self._seg_n.pop(s)
                    del self._seg_ref[s]
            self.free_rows.append(r)
        if self.trace is not None:
            self.trace.append({"op": "release", "rows": [int(r) for r in rows if r != ROOT_ROW],
                               "ms": round(1000 * (time.perf_counter() - t0), 3)})

    def room(self, row: int) -> int:
        """How many more tokens this row can take."""
        return self.max_tokens - int(self.length[row])

    def step(self, parents: list[int], toks: list[int]) -> list[int]:
        """Feed one token to each parent row. Returns the new rows (the parents stay as they are)."""
        return self.feed(parents, [[t] for t in toks])[0]

    def feed(self, parents: list[int], seqs: list[list[int]]) -> tuple[list[int], list[list[float]]]:
        """Feed a few tokens to each parent row, in one batched pass. Returns the new rows (the parents stay as
        they are) and, per row, log P of each of its tokens after the first, given the tokens before it."""
        t0 = time.perf_counter()
        n = len(parents)
        if n > len(self.free_rows):
            self.fulls += 1
            raise RuntimeError("judge pool is full")
        lens = self.length[parents]
        qs = np.array([len(x) for x in seqs])
        if int((lens + qs).max()) > self.max_tokens:
            raise RuntimeError("message too long for the judge pool")
        children = [self.free_rows.pop() for _ in range(n)]
        for p, c in zip(parents, children):
            self.lib.lj_seq_cp(self.h, int(p), c)
        tok = [t for x in seqs for t in x]
        seq = [c for c, x in zip(children, seqs) for _ in x]
        pos = [self.prompt_len + int(lens[i]) + j for i, x in enumerate(seqs) for j in range(len(x))]
        try:
            out = self._decode(tok, seq, pos, np.ones(len(tok), dtype=np.int8))
        except RuntimeError:
            for c in children:
                self.lib.lj_seq_rm(self.h, c)
            self.free_rows.extend(reversed(children))
            raise
        lg = torch.from_numpy(out)
        lse = torch.logsumexp(lg, -1)
        ends = np.cumsum(qs) - 1
        self.logp[children] = (lg[ends] - lse[ends, None]).numpy()
        scores: list[list[float]] = []
        k = 0
        for x in seqs:
            scores.append([float(lg[k + j, x[j + 1]] - lse[k + j]) for j in range(len(x) - 1)])
            k += len(x)
        self.length[children] = lens + qs
        self.passes += 1
        for p, c, q in zip(parents, children, qs.tolist()):
            s = self._next_seg
            self._next_seg += 1
            self._seg_n[s] = q
            self.cells += q
            chain = self._chain.get(p, []) + [s]
            for x in chain:
                self._seg_ref[x] = self._seg_ref.get(x, 0) + 1
            self._chain[c] = chain
        self.cells_max = max(self.cells_max, self.cells)
        self.live_max = max(self.live_max, self.rows - 1 - len(self.free_rows))
        if self.trace is not None:
            self.trace.append({"op": "feed", "parents": [int(p) for p in parents], "rows": children,
                               "lens": [int(v) for v in lens], "qs": qs.tolist(), "cells": self.cells,
                               "ms": round(1000 * (time.perf_counter() - t0), 3)})
        return children, scores

    # ---- a plain pass, for tests and slow paths
    def score_text(self, ids: list[int]) -> float:
        """Sum of log P of the message tokens `ids` after the prompt, by one pass over the whole text."""
        full = self.prompt_ids + list(ids)
        r = self.free_rows[0]  # a free row, used for this pass only
        n = len(full)
        want = np.zeros(n, dtype=np.int8)
        want[self.prompt_len - 1: n - 1] = 1
        try:
            out = self._decode(full, np.full(n, r, dtype=np.int32), np.arange(n, dtype=np.int32), want)
        finally:
            self.lib.lj_seq_rm(self.h, r)
        lg = torch.from_numpy(out)
        lp = lg - torch.logsumexp(lg, -1, keepdim=True)
        return float(lp[torch.arange(len(ids)), torch.tensor(ids)].sum())
