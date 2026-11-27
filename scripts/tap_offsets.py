"""Measure the user's touch offsets and spread from sent messages (analysis only).

Each sent message's letter-layer taps are aligned to its final text (dynamic programming over tap likelihoods,
allowing skipped and extra taps). The offsets are the median tap-minus-centre, overall in x and per row in y.
Rows with few aligned taps fall back to the overall y offset.

  uv run python scripts/tap_offsets.py
"""

import numpy as np

from kb.layout import get_layer
from kb.yardstick import labelled_sends

ABC = get_layer("abc")


def align(taps, text, off, sig=0.4, skip=6.0):
    chars = [c for c in text.lower() if c in ABC.center]
    n, m = len(taps), len(chars)
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, :] = np.arange(m + 1) * skip
    cost[:, 0] = np.arange(n + 1) * skip
    bt = np.zeros((n + 1, m + 1), dtype=int)
    for i in range(1, n + 1):
        x, y = taps[i - 1][0] - off[0], taps[i - 1][1] - off[1]
        for j in range(1, m + 1):
            cx, cy = ABC.center[chars[j - 1]]
            dx = max(0.0, abs(x - cx) - (2.0 if chars[j - 1] == " " else 0.0))
            dy = y - cy
            opts = (cost[i - 1, j - 1] + 0.5 * (dx * dx + dy * dy) / sig**2, cost[i - 1, j] + skip, cost[i, j - 1] + skip)
            bt[i, j] = int(np.argmin(opts))
            cost[i, j] = opts[bt[i, j]]
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        if bt[i, j] == 0:
            pairs.append((taps[i - 1], chars[j - 1]))
            i, j = i - 1, j - 1
        elif bt[i, j] == 1:
            i -= 1
        else:
            j -= 1
    return pairs


def main():
    deltas = []
    for r, text in labelled_sends():
        taps = [e["pts"][0][:2] for e in r["events"]
                if e["type"] == "tap" and not e.get("deleted") and e.get("layer", "abc") == "abc"]
        if len(taps) < 10:
            continue
        off = (0.0, 0.0)
        for _ in range(4):
            pairs = [(t, c) for t, c in align(taps, text, off) if c != " "]
            d = np.array([[t[0] - ABC.center[c][0], t[1] - ABC.center[c][1], ABC.center[c][1]] for t, c in pairs])
            off = tuple(np.median(d[:, :2], axis=0))
        deltas.append(d)
    if not deltas:
        raise SystemExit("No sent messages with enough taps yet")
    d = np.concatenate(deltas)
    dx, dy_all = float(np.median(d[:, 0])), float(np.median(d[:, 1]))
    dy = []
    for row in range(4):
        sel = d[np.floor(d[:, 2]).astype(int) == row, 1]
        dy.append(round(float(np.median(sel)), 3) if len(sel) >= 8 else round(dy_all, 3))
    print(f"{len(d)} letter taps: dx {dx:+.3f} keys, dy by row {dy} rows; spread sx {d[:, 0].std():.2f} sy {d[:, 1].std():.2f}")


if __name__ == "__main__":
    main()
