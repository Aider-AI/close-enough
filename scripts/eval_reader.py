"""Score reader checkpoints on their own, with no context: where the true word ranks among the candidates.

Sets: FUTO's test words (the words of the yardstick's 300 sentences), the user's labelled swipes (a test only:
no reader trains on them), and 3000 swipes of the held-out "How We Swipe" swipers (scripts/build_hws.py).
Each set also gets top-1 for its words of 5 or more letters, where a small swipe loses most.

  uv run python scripts/eval_reader.py models/reader-v2 models/reader-v3-wide [--out results/reader/NAME]
--out writes NAME.txt (the table) and NAME.env (commit, checkpoints, time).
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kb import yardstick  # noqa: E402
from kb.reader import SwipeReader  # noqa: E402

HWS_TEST = ROOT / "data" / "hws" / "test.npz"


def hws_words(n: int = 3000, seed: int = 0) -> list[tuple[list, str]]:
    z = np.load(HWS_TEST)
    words, offsets, points, times = z["words"], z["offsets"], z["points"], z["times"]
    idx = np.random.default_rng(seed).permutation(len(words))[:n]
    out = []
    for i in sorted(idx):
        a, b = offsets[i], offsets[i + 1]
        p = np.concatenate([points[a:b].astype(np.float64), times[a:b].astype(np.float64)[:, None]], axis=1)
        out.append((p.tolist(), str(words[i])))
    return out


def ranks(reader: SwipeReader, pairs) -> np.ndarray:
    r = []
    for path, word in pairs:
        cands = [w for w, _ in reader.candidates(path, top=50)[0]]
        r.append(cands.index(word) + 1 if word in cands else 10**6)
    return np.array(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+", type=Path, help="model directories (with reader.pt) or .pt files")
    ap.add_argument("--hws", type=int, default=3000)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    sets = {"FUTO": yardstick.futo_words(300), "user": yardstick.user_swipes(), "HWS held out": hws_words(a.hws)}
    lines = [f"{'checkpoint':<22} {'set':<13} {'n':>5}   top1          top3    top12   top50   top1, 5+ letters"]
    for ck in a.checkpoints:
        path = ck / "reader.pt" if ck.is_dir() else ck
        reader = SwipeReader(path=path)
        for name, pairs in sets.items():
            r = ranks(reader, pairs)
            long = np.array([len(w) >= 5 for _, w in pairs])
            p1 = np.mean(r <= 1)
            se = np.sqrt(p1 * (1 - p1) / len(r))
            pl = np.mean(r[long] <= 1)
            sel = np.sqrt(pl * (1 - pl) / long.sum())
            lines.append(f"{ck.name:<22} {name:<13} {len(r):>5}   {p1:6.1%} ± {se:4.1%}  "
                         + "  ".join(f"{np.mean(r <= t):6.1%}" for t in (3, 12, 50))
                         + f"   {pl:6.1%} ± {sel:4.1%} (n {long.sum()})")
            print(lines[-1], flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        for suffix in (".txt", ".env"):
            if a.out.with_suffix(suffix).exists():
                sys.exit(f"{a.out.with_suffix(suffix)} exists: results are never overwritten")
        a.out.with_suffix(".txt").write_text("\n".join(lines) + "\n")
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        a.out.with_suffix(".env").write_text(
            f"commit={commit}\ndirty={bool(dirty)}\ncheckpoints={' '.join(str(c) for c in a.checkpoints)}\n"
            f"hws={a.hws}\nfinished_utc={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")


if __name__ == "__main__":
    main()
