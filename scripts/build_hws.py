"""Build reader training and test swipes from the "How We Swipe" corpus (Leiva et al., MobileHCI 2021; MIT).

Source: https://osf.io/sj67f, swipelogs.zip (70 MB; sha256 c7e6398d...a00874), unzipped into
data/hws/raw/swipelogs/: one log per swiper (1,338 swipers), with pixel positions on the authors' web keyboard
and each device's keyboard width and height.

The map to our key pitches was fitted on the starts and ends of clean swipes: x = 9.758 x/W + 0.087 and
y = 3.296 y/H + 0.054. 99.3% of the ends then fall within 1.5 key pitches of their letter, and each row's median
error is under 0.11 key pitches. Kept: swipes with is_err 0 (the authors'
recognizer read them right), of a word of 2 or more ASCII letters, whose start and end fall within 1.5 key pitches
of the first and last letter. A hash of the swiper's id holds out 10% of the swipers as a test.

Writes data/hws/swipes.npz (the training swipers) and data/hws/test.npz (the held-out swipers), in the format of
data/futo/swipes_v2.npz: `words`, `offsets`, `points` (x, y in key pitches), `times` (ms from the first point).

  uv run python scripts/build_hws.py
"""

import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kb.layout import load_layout  # noqa: E402

RAW = ROOT / "data" / "hws" / "raw" / "swipelogs"
OUT = ROOT / "data" / "hws"
AX, BX, AY, BY = 9.758, 0.087, 3.296, 0.054
MAX_END = 1.5  # key pitches from the first and last letter's centre
MAX_POINTS = 300
TEST_SHARE = 0.10


def centres() -> dict:
    keys = [k for k in load_layout()["layers"]["abc"] if k["kind"] == "char" and k["c"].isalpha()]
    return {k["c"]: (k["x"] + k["w"] / 2, k["y"] + k["h"] / 2) for k in keys}


def swipes(path: Path):
    """Each touchstart..touchend run of one log: {word, err, pts: (n, 3) x, y in key pitches, ms from the start}."""
    cur = None
    for line in path.read_text().splitlines()[1:]:
        r = line.split()
        if len(r) != 12:
            continue
        ev, W, H = r[4], float(r[2]), float(r[3])
        if W <= 0 or H <= 0:
            continue
        pt = (AX * float(r[5]) / W + BX, AY * float(r[6]) / H + BY, int(r[1]))
        if ev == "touchstart":
            cur = dict(word=r[10].lower(), err=r[11], pts=[pt])
        elif cur is not None:
            cur["pts"].append(pt)
            if ev == "touchend":
                p = np.array(cur["pts"], dtype=np.float64)
                p[:, 2] -= p[0, 2]
                cur["pts"] = p
                yield cur
                cur = None


def held_out(uid: str) -> bool:
    return int(hashlib.sha256(uid.encode()).hexdigest()[:8], 16) / 2**32 < TEST_SHARE


def main():
    C = centres()
    out = {False: ([], [0], [], []), True: ([], [0], [], [])}
    seen = dropped = 0
    files = sorted(RAW.glob("*.log"))
    for path in files:
        words, offsets, pts, times = out[held_out(path.stem)]
        for s in swipes(path):
            w, p = s["word"], s["pts"]
            if s["err"] != "0" or len(w) < 2 or not w.isalpha() or not w.isascii() or len(p) < 3:
                continue
            seen += 1
            if (np.hypot(*(p[0, :2] - C[w[0]])) > MAX_END or np.hypot(*(p[-1, :2] - C[w[-1]])) > MAX_END):
                dropped += 1
                continue
            if len(p) > MAX_POINTS:
                p = p[np.linspace(0, len(p) - 1, MAX_POINTS).round().astype(int)]
            words.append(w)
            pts.append(p[:, :2])
            times.append(np.clip(p[:, 2], 0, 65535))
            offsets.append(offsets[-1] + len(p))
    print(f"{len(files)} swipers; {seen} clean swipes of 2+ letters; {dropped} dropped by the end check")
    for test, name in ((False, "swipes.npz"), (True, "test.npz")):
        words, offsets, pts, times = out[test]
        np.savez(OUT / name, words=np.array(words), offsets=np.array(offsets, dtype=np.int64),
                 points=np.concatenate(pts).astype(np.float16), times=np.concatenate(times).astype(np.uint16))
        print(f"{name}: {len(words)} swipes of {len(set(words))} distinct words")


if __name__ == "__main__":
    main()
