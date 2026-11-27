"""Do two llama.cpp LoRA adapter files hold the same adapter? The check of the MLX trainer's GGUF writer
(ios/Trainer/Sources/KBTrain/GGUFLoRA.swift) against llama.cpp's convert_lora_to_gguf.py on the same weights.

  uv run python scripts/check_gguf_lora.py A.gguf B.gguf

It compares the metadata that llama.cpp's adapter loader reads, then the tensors: names, shapes, types and the
data (the order is printed, not checked). It exits 1 if they differ.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "llama.cpp" / "gguf-py"))
import gguf  # noqa: E402

KEYS = ("general.architecture", "general.type", "adapter.type", "adapter.lora.alpha")


def read(path):
    r = gguf.GGUFReader(path)
    kv = {}
    for k in KEYS:
        f = r.fields.get(k)
        if f is None:
            kv[k] = None
        elif f.types[0] == gguf.GGUFValueType.STRING:
            kv[k] = bytes(f.parts[f.data[0]]).decode()
        else:
            kv[k] = float(f.parts[f.data[0]][0])
    return r, kv


def main():
    (ra, ka), (rb, kb) = read(sys.argv[1]), read(sys.argv[2])
    bad = 0
    for k in KEYS:
        same = ka[k] == kb[k]
        bad += not same
        print(f"{k}: {ka[k]!r} {'==' if same else '!='} {kb[k]!r}")
    na, nb = [t.name for t in ra.tensors], [t.name for t in rb.tensors]
    # llama.cpp finds an adapter's tensors by name. The converter keeps its input file's order, so only the set counts.
    print(f"tensors: {len(na)} and {len(nb)}; the same names: {sorted(na) == sorted(nb)}; in the same order: {na == nb}")
    bad += sorted(na) != sorted(nb)
    tb = {t.name: t for t in rb.tensors}
    diff = vals = 0
    worst = 0.0
    for t in ra.tensors:
        u = tb.get(t.name)
        if u is None or list(t.shape) != list(u.shape) or t.tensor_type != u.tensor_type:
            print(f"{t.name}: missing, or another shape or type")
            bad += 1
            continue
        x, y = np.asarray(t.data), np.asarray(u.data)
        vals += x.size
        diff += int((x != y).sum())
        worst = max(worst, float(np.abs(x.astype(np.float32) - y.astype(np.float32)).max()))
    print(f"data: {diff} of {vals} values differ; max |diff| {worst:.3g}")
    bad += diff > 0
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
