"""Put the frames of the README's demo on a card: round the frame's corners as the keyboard rounds its bottom corners,
and draw a thin grey border along the edge. Outside the corners the frame is transparent, so that the card looks the
same on a light page and on a dark page.

scripts/demo.sh pipes the frames through it, as raw RGB in and raw RGBA out:

    ffmpeg ... -f rawvideo -pix_fmt rgb24 - | python scripts/demo_card.py --size 600x480 --radius 86 | ffmpeg ...
"""

import argparse
import sys

import numpy as np


def coverage(w: int, h: int, r: float, inset: float = 0.0) -> np.ndarray:
    """How much of each pixel a rounded rectangle covers, from 0 to 1. The rectangle fills the frame less `inset` on
    each side, and its corners are circles of radius r - inset, so that two such rectangles have the same corners'
    centres."""
    y, x = np.mgrid[0:h, 0:w] + 0.5  # pixel centres
    # The signed distance to the rectangle's edge: negative inside, positive outside.
    qx = np.abs(x - w / 2) - (w / 2 - r)
    qy = np.abs(y - h / 2) - (h / 2 - r)
    d = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - (r - inset)
    return np.clip(0.5 - d, 0, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", required=True, help="the frames' size, WxH")
    ap.add_argument("--radius", type=float, required=True, help="the corners' radius, in pixels")
    ap.add_argument("--border", type=float, default=2.0, help="the border's width, in pixels")
    ap.add_argument("--color", default="200,200,205", help="the border's colour, R,G,B")
    a = ap.parse_args()
    w, h = (int(v) for v in a.size.split("x"))
    color = np.array([float(v) for v in a.color.split(",")])

    card = coverage(w, h, a.radius)
    border = card - coverage(w, h, a.radius, inset=a.border)
    out = np.empty((h, w, 4), np.uint8)
    out[..., 3] = np.round(255 * card)
    size = w * h * 3
    while True:
        raw = sys.stdin.buffer.read(size)
        if len(raw) < size:
            break
        frame = np.frombuffer(raw, np.uint8).reshape(h, w, 3).astype(float)
        rgb = frame * (1 - border[..., None]) + color * border[..., None]
        # Outside the card, the border's colour: a scaler or encoder that mixes in a transparent pixel's colour then
        # mixes in grey, not black.
        rgb[card == 0] = color
        out[..., :3] = np.round(rgb)
        sys.stdout.buffer.write(out.tobytes())


if __name__ == "__main__":
    main()
