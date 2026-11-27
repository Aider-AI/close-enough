"""Make the scripted touches of the README's demo: sloppy taps and swipes that type one message.

The touches come from kb/sim.py, the repo's rough simulator, with its default spread and a fixed seed. Words of
three letters or fewer are tapped, longer words are swiped, and the comma and the full stop are taps. A swipe
brings its own space, so a space tap goes only between a tapped word and the next tapped word, and after a comma
or a full stop that is not the last.

The simulator knows only the letter keys. On the real keyboard a touch on shift, delete, 123 or return presses that
key, and a touch below or above the keys is lost. So a tap must land on a letter or punctuation key, and a swipe must
begin on one; the simulator draws again until it does. A tap may still land on the wrong letter.

The output is in key units (x in key widths, y in rows, as kb/layout.json), with times in seconds from the first
touch. ios/Demo/DemoTests.m turns the units into screen points from where the keyboard sits on screen, and replays
the touches into the Simulator. scripts/demo.sh runs the whole recording.

With --judge, the Python decoder reads the same touches first and prints what it makes of them. The keyboard
decodes as you type, not once at the end, so this is a check, not a guarantee. With --try N as well, it decodes the
touches of seeds 0 to N-1 and lists the seeds that come out exactly; SEED is one of them. The message may show a
wrong word on the way, as the keyboard fixes earlier words when the later ones come.

    uv run python scripts/demo_touches.py --out ios/build/demo/touches.json [--judge data/models/smollm2-135m-q8]
    uv run python scripts/demo_touches.py --judge data/models/smollm2-135m-q8 --try 20
"""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kb.sim import sim_swipe, sim_tap  # noqa: E402

TEXT = "You can type or swipe really fast, without aiming at the keys. The right words will come out in the end."
SEED = 3  # one whose touches the Python decoder reads exactly (--try)

# The timing, in seconds. A typist's taps can come 0.17 s apart, but the replay sends one touch at a time, and each
# costs the test runner about 0.25 s more than the touch itself.
TAP_HOLD = 0.07  # from touch-down to lift-off
TAP_GAP = 0.30  # from one tap's touch-down to the next
WORD_GAP = 0.30  # from a swipe's lift-off to the next touch, and before a swipe
SWIPE_SPEED = 20.5  # along the path, in key units a second: a fast real swipe, about 0.6 s for a five-letter word
# The test runner seems to round each gap between a path's points up to whole 60 Hz frames: points 25 or 37 ms apart
# play about a third slower, and points 16 ms apart play the whole path in about 0.2 s. So a swipe is resampled along
# its path every 1/30 s, two frames, and its times are written 33.2 ms apart; 33.4 ms would round up to three frames.
SWIPE_FRAME = 1 / 30
SWIPE_FRAME_WRITTEN = 0.0332

# The keyboard's geometry, for ios/Demo/DemoTests.m. The keys are layout.json's width and rows; the rest is
# KeyboardViewController: the keyboard is at most 560 pt wide, the strip above the keys is 32 pt, and 2 pt are left
# below them.
KEYBOARD = {"max_width": 560, "strip": 32, "bottom": 2}


LAYOUT = json.loads((ROOT / "kb" / "layout.json").read_text())


def key_at(x: float, y: float) -> dict | None:
    """The key of the abc layer under the point, as the keyboard finds it, or None off the keys."""
    for k in LAYOUT["layers"]["abc"]:
        if k["x"] <= x < k["x"] + k["w"] and k["y"] <= y < k["y"] + k["h"]:
            return k
    return None


def on_char(x: float, y: float) -> bool:
    k = key_at(x, y)
    return k is not None and k["kind"] == "char"


def draw(make, first, tries: int = 50):
    """make() again until its first point is on a letter or punctuation key."""
    for _ in range(tries):
        pts = make()
        if on_char(*first(pts)):
            return pts
    raise SystemExit("no touch on a character key in 50 draws")


def plan(text: str) -> list[tuple[str, str]]:
    """The touches that type `text`, as (kind, what): ("swipe", word), ("tap", one character)."""
    tokens = re.findall(r"[A-Za-z]+|[,.]", text)
    out = []
    for i, tok in enumerate(tokens):
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        if tok in ",.":
            out.append(("tap", tok))
            if nxt:
                out.append(("tap", " "))
        elif len(tok) > 3:
            out.append(("swipe", tok.lower()))
        else:
            out += [("tap", c) for c in tok.lower()]
            if nxt and nxt.isalpha() and len(nxt) <= 3:
                out.append(("tap", " "))
    return out


def touches(text: str, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    out, t, last = [], 0.0, None
    for kind, what in plan(text):
        if last is not None:
            t += TAP_GAP if kind == "tap" and last == "tap" else WORD_GAP
        if kind == "tap":
            x, y, _ = draw(lambda: sim_tap(what, rng), lambda p: p[0][:2])[0]
            pts = [[round(x, 4), round(y, 4), 0.0], [round(x, 4), round(y, 4), TAP_HOLD]]
            out.append({"kind": "tap", "what": what, "start": round(t, 4), "pts": pts})
            # A tap's next touch is timed from this touch-down, as a typist's taps overlap in rhythm.
        else:
            raw = np.array(draw(lambda: sim_swipe(what, rng), lambda p: p[0][:2]))
            t_raw = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(raw, axis=0).T))]) / SWIPE_SPEED
            # The last frame may come a few ms after the path ends; the finger rests on the last point until then.
            frames = np.arange(int(np.ceil(t_raw[-1] / SWIPE_FRAME - 1e-9)) + 1) * SWIPE_FRAME
            xs, ys = np.interp(frames, t_raw, raw[:, 0]), np.interp(frames, t_raw, raw[:, 1])
            pts = [[round(float(x), 4), round(float(y), 4), round(k * SWIPE_FRAME_WRITTEN, 4)]
                   for k, (x, y) in enumerate(zip(xs, ys))]
            out.append({"kind": "swipe", "what": what, "start": round(t, 4), "pts": pts})
            t += pts[-1][2]
        last = kind
    return out


def key_tap(c: str) -> dict:
    """A tap on the middle of the abc layer's key `c`."""
    k = next(k for k in LAYOUT["layers"]["abc"] if k["c"] == c)
    x, y = k["x"] + k["w"] / 2, k["y"] + k["h"] / 2
    return {"kind": "tap", "what": c, "start": 0.0, "pts": [[x, y, 0.0], [x, y, TAP_HOLD]]}


def events(ts: list[dict]) -> list[dict]:
    """The touches as the decoder's events: a tap is its touch-down point, a swipe its path; times in ms."""
    ev = []
    for tc in ts:
        t0 = 1000 * tc["start"]
        if tc["kind"] == "tap":
            x, y, _ = tc["pts"][0]
            ev.append({"type": "tap", "layer": "abc", "pts": [[x, y, t0]]})
        else:
            ev.append({"type": "swipe", "layer": "abc", "pts": [[x, y, t0 + 1000 * dt] for x, y, dt in tc["pts"]]})
    return ev


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--text", default=TEXT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--judge", type=Path, default=None, help="check the touches with the Python decoder and this judge")
    ap.add_argument("--try", dest="tries", type=int, default=0, help="decode seeds 0 to N-1 and list the exact ones")
    a = ap.parse_args()
    if a.tries:
        if not a.judge:
            ap.error("--try needs --judge")
        from kb.decoder import Decoder

        dec = Decoder(judge=a.judge)
        exact = []
        for seed in range(a.tries):
            got = dec.decode(events(touches(a.text, seed)), [], False)["text"]
            if got == a.text:
                exact.append(seed)
            print(f"seed {seed:3d}: {'exact' if got == a.text else got}", flush=True)
        print(f"{len(exact)} of {a.tries} seeds exact: {exact}")
        return
    if not a.out:
        ap.error("--out is required")

    ts = touches(a.text, a.seed)
    # What each tap hit: the key under it, as the keyboard highlights it.
    for tc in ts:
        if tc["kind"] == "tap":
            tc["hit"] = key_at(*tc["pts"][0][:2])["c"]
    missed = [tc for tc in ts if tc["kind"] == "tap" and tc["hit"] != tc["what"]]
    end = ts[-1]["start"] + ts[-1]["pts"][-1][2]
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short=7", "HEAD"], capture_output=True, text=True).stdout.strip()
    keyboard = {"width": LAYOUT["width"], "rows": LAYOUT["rows"], "row_aspect": LAYOUT["row_aspect"], **KEYBOARD}
    rec = {
        "text": a.text, "seed": a.seed, "made": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "commit": commit,
        "duration": round(end, 3), "keyboard": keyboard, "touches": ts,
        # Sent before the timed touches, outside the WebP: a letter, then delete. The test's tap on the empty message
        # box opens iOS's edit menu ("AutoFill") above it, and a key press closes the menu.
        "clear": [key_tap("x"), key_tap("bksp")],
    }
    print(f"{len(ts)} touches over {end:.1f} s: {sum(t['kind'] == 'swipe' for t in ts)} swipes, "
          f"{sum(t['kind'] == 'tap' for t in ts)} taps, {len(missed)} taps on another key: "
          + " ".join(f"{t['what']!r}->{t['hit']!r}" for t in missed))
    if a.judge:
        from kb.decoder import Decoder

        out = Decoder(judge=a.judge).decode(events(ts), [], False)
        rec["python_decode"] = out["text"]
        print("decoded:", out["text"])
        print("wanted: ", a.text)
        print("match" if out["text"] == a.text else "DIFFERENT")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rec, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
