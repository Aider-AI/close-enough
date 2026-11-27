"""Write the reader (kb/reader.py) for the Swift decoder (ios/Decoder, Reader.swift), and its parity cases.

  uv run python scripts/export_reader.py data/phone/reader.bin [--cases data/phone/reader-cases-sends.json --n 120]

reader.bin, little-endian: "KBRD1\\0\\0\\0"; int32 tensors; per tensor: int32 name bytes, the name (padded to 4),
int32 dims, the dims, float32 data. Then the trie of the lexicon's swipe keys (letters with doubled letters merged),
in breadth-first order: int32 nodes, keys, word ids; first_child int32[nodes], n_child int32[nodes], letter
uint8[nodes] (padded), key_of int32[nodes] (the key that ends at the node, or -1), key_logf float32[keys], key_off
int32[keys + 1], key_words int32[ids] (word ids of data/phone/lexicon.bin).
The cases: swipes from the phone's logged messages, with Python's features, frame log-probabilities, candidates and
spelling. They are the user's typing, so the name must contain "sends".
"""

import argparse
import json
import random
import struct
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from kb.reader import DEFAULT_PATH, SwipeReader, featurize  # noqa: E402


def pad(b: bytes) -> bytes:
    return b + b"\0" * (-len(b) % 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--cases", type=Path)
    ap.add_argument("--n", type=int, default=120)
    a = ap.parse_args()
    rd = SwipeReader(None, device=torch.device("cpu"))
    assert rd.model.config == {"d": 256, "layers": 6, "heads": 4, "pace": True}, rd.model.config
    state = torch.load(DEFAULT_PATH, map_location="cpu")["state"]
    parts = [b"KBRD1\0\0\0", struct.pack("<i", len(state))]
    for name, v in state.items():
        v = v.detach().numpy().astype("<f4")
        nb = name.encode()
        parts += [struct.pack("<i", len(nb)), pad(nb), struct.pack("<i", v.ndim), struct.pack(f"<{v.ndim}i", *v.shape),
                  v.tobytes()]
    lex = rd.lex
    child, key_of = [{}], {}
    for ki, k in enumerate(lex.keys):
        n = 0
        for c in k:
            nxt = child[n].get(c)
            if nxt is None:
                nxt = len(child)
                child[n][c] = nxt
                child.append({})
            n = nxt
        key_of[n] = ki
    order, first, count, letter, kend = [0], [], [], [0], [-1]
    k = 0
    while k < len(order):
        old = order[k]
        first.append(len(order))
        count.append(len(child[old]))
        for c in sorted(child[old]):
            order.append(child[old][c])
            letter.append(c)
            kend.append(key_of.get(child[old][c], -1))
        k += 1
    off = np.cumsum([0] + [len(ws) for ws in lex.key_words]).astype("<i4")
    ids = np.array([w for ws in lex.key_words for w in ws], dtype="<i4")
    parts += [struct.pack("<3i", len(order), len(lex.keys), len(ids)), np.array(first, "<i4").tobytes(),
              np.array(count, "<i4").tobytes(), pad(np.array(letter, "u1").tobytes()), np.array(kend, "<i4").tobytes(),
              rd.key_logf.numpy().astype("<f4").tobytes(), off.tobytes(), ids.tobytes()]
    a.out.write_bytes(b"".join(parts))
    print(f"{a.out}: {len(state)} tensors, {len(order)} trie nodes, {len(lex.keys)} keys, {a.out.stat().st_size / 1e6:.1f} MB")
    if not a.cases:
        return
    if "sends" not in a.cases.name:
        sys.exit("the cases come from the user's typing: the name must contain 'sends'")
    from replay_typing import messages

    swipes = [e["pts"] for m in messages([]) for e in m[-1]["events"] if e["type"] == "swipe" and not e.get("deleted")]
    random.Random(0).shuffle(swipes)
    cases = []
    for pts in swipes[: a.n]:
        cands, spelled = rd.candidates(pts)
        cases.append({"pts": pts, "feats": featurize(pts, True).tolist(), "logp": rd.frames(pts).tolist(),
                      "cands": [[w, float(v)] for w, v in cands], "spelled": spelled})
    a.cases.write_text(json.dumps(cases))
    print(f"{a.cases}: {len(cases)} of {len(swipes)} swipes")


if __name__ == "__main__":
    main()
