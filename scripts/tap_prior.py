"""The user's own tap prior, from the clean phone sends: where this user's taps land on each key.

A clean send is a phone send with no backspaced touch whose decode, as sent, equals the sent text. Its letter taps
are aligned to the sent text (scripts/tap_offsets.align). The prior is:
- the overall offset sideways (dx) and down per row (dy), and the spread (sx, sy), as kb/taps.TapModel takes them;
- an offset per key from that overall one (kx, ky), shrunk toward 0 by n / (n + SHRINK) for a key with n taps.
With --smooth H, each key's offset is a weighted mean over the nearby keys' taps (a Gaussian of H key pitches), so
a key with few taps takes its neighbours' offset and keys do not crowd each other. Units are key pitches. The check: the per-key offsets measured on the odd sends against the even sends. If they
do not agree, the per-key offsets are noise.

  uv run python scripts/tap_prior.py --from 2026-11-07 --to 2026-11-18 [--out results/taps/<UTC>-prior.json]
"""
import argparse
import datetime
import json
import sys
import zoneinfo
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from kb import yardstick  # noqa: E402
from kb.layout import get_layer  # noqa: E402
from tap_offsets import align  # noqa: E402

ABC = get_layer("abc")
PT = zoneinfo.ZoneInfo("America/Los_Angeles")
SHRINK = 20.0  # taps of pseudo-count at no per-key offset


def clean_sends(lo: str, hi: str, skip=None):
    for r, ref in yardstick.labelled_sends():
        d = datetime.datetime.fromtimestamp(r["ts"], PT).strftime("%Y-%m-%d")
        if (r.get("source") != "ios" or str(r.get("session", "")).startswith("ios-sim") or not lo <= d <= hi
                or (skip and skip[0] <= d <= skip[1]) or any(e.get("deleted") for e in r["events"])
                or yardstick.norm(r.get("decoded") or "") != yardstick.norm(r["final"])):
            continue
        yield r, ref


def deltas(sends) -> np.ndarray:
    """(dx, dy, key index, send index) for each aligned letter tap."""
    out = []
    for k, (r, text) in enumerate(sends):
        taps = [e["pts"][0][:2] for e in r["events"]
                if e["type"] == "tap" and e.get("layer", "abc") == "abc"]
        if len(taps) < 4:
            continue
        off = (0.0, 0.0)
        for _ in range(3):
            pairs = [(t, c) for t, c in align(taps, text, off) if c != " "]
            if not pairs:
                break
            d = np.array([[t[0] - ABC.center[c][0], t[1] - ABC.center[c][1]] for t, c in pairs])
            off = tuple(np.median(d, axis=0))
        for t, c in pairs:
            out.append((t[0] - ABC.center[c][0], t[1] - ABC.center[c][1], ABC.labels.index(c), k))
    return np.array(out)


def fit(d: np.ndarray, smooth: float = 0.0) -> dict:
    mad = lambda v: 1.4826 * float(np.median(np.abs(v - np.median(v))))  # noqa: E731
    dx = float(np.median(d[:, 0]))
    rows = np.floor(ABC.cy[d[:, 2].astype(int)]).astype(int)
    dy = [float(np.median(d[rows == r, 1])) if (rows == r).sum() >= 8 else float(np.median(d[:, 1])) for r in range(4)]
    rx, ry = d[:, 0] - dx, d[:, 1] - np.array(dy)[rows]
    kx, ky, n = [0.0] * len(ABC.labels), [0.0] * len(ABC.labels), [0] * len(ABC.labels)
    med = np.zeros((len(ABC.labels), 2))
    for i in range(len(ABC.labels)):
        sel = d[:, 2] == i
        n[i] = int(sel.sum())
        if n[i]:
            med[i] = float(np.median(rx[sel])), float(np.median(ry[sel]))
    cnt = np.array(n, dtype=float)
    for i in range(len(ABC.labels)):
        if smooth:
            w = cnt * np.exp(-0.5 * ((ABC.cx - ABC.cx[i]) ** 2 + (ABC.cy - ABC.cy[i]) ** 2) / smooth**2)
        else:
            w = cnt * (np.arange(len(cnt)) == i)
        kx[i], ky[i] = (float(v) for v in (w[:, None] * med).sum(0) / (w.sum() + SHRINK))
    rx2 = rx - np.array(kx)[d[:, 2].astype(int)]
    ry2 = ry - np.array(ky)[d[:, 2].astype(int)]
    return {"dx": dx, "dy": dy, "sx": mad(rx), "sy": mad(ry), "sx_keys": mad(rx2), "sy_keys": mad(ry2),
            "kx": kx, "ky": ky, "n": n, "labels": ABC.labels, "taps": len(d)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="lo", default="2000-01-01")
    ap.add_argument("--to", dest="hi", default="2999-12-31")
    ap.add_argument("--skip", default=None, help="FIRST:LAST, days left out (Pacific)")
    ap.add_argument("--smooth", type=float, default=0.0, help="key pitches over which offsets are pooled (0: none)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    sends = list(clean_sends(a.lo, a.hi, a.skip.split(":") if a.skip else None))
    d = deltas(sends)
    p = fit(d, a.smooth)
    print(f"{len(sends)} clean sends, {p['taps']} letter taps")
    print(f"overall: dx {p['dx']:+.3f}, dy by row {[round(v, 3) for v in p['dy']]}; spread sx {p['sx']:.3f} sy "
          f"{p['sy']:.3f}; with per-key offsets sx {p['sx_keys']:.3f} sy {p['sy_keys']:.3f} (key pitches)")
    odd, even = fit(d[d[:, 3] % 2 == 1], a.smooth), fit(d[d[:, 3] % 2 == 0], a.smooth)
    big = [i for i in range(len(ABC.labels)) if odd["n"][i] >= 15 and even["n"][i] >= 15]
    for k in ("kx", "ky"):
        a1, a2 = np.array([odd[k][i] for i in big]), np.array([even[k][i] for i in big])
        print(f"{k}: odd against even sends, {len(big)} keys with 15+ taps in each: r = {np.corrcoef(a1, a2)[0, 1]:+.2f}; "
              f"spread of the offsets {a1.std():.3f} and {a2.std():.3f}")
    order = sorted(range(len(ABC.labels)), key=lambda i: -(p["kx"][i] ** 2 + p["ky"][i] ** 2))
    print("largest per-key offsets (key: kx, ky, taps):",
          ", ".join(f"{ABC.labels[i]}: {p['kx'][i]:+.2f} {p['ky'][i]:+.2f} {p['n'][i]}" for i in order[:10]))
    if a.out:
        if a.out.exists():
            sys.exit(f"{a.out} exists: a result file is never overwritten")
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({**p, "from": a.lo, "to": a.hi, "skip": a.skip, "smooth": a.smooth, "sends": len(sends)}, indent=1))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
