"""Write kb/layout.json: the keyboard's key geometry, shared by the iOS keyboard and the server.

Units: x in horizontal key pitches (the keyboard is 10 wide), y in row pitches. Each key has a top-left
(x, y), a size (w, h), a label `c`, and a kind: "char" keys type their label, "ctl" keys are actions
(bksp, layer, send, sym, nums) handled by the iOS keyboard. The layers are "abc" (letters), "123"
(digits and punctuation) and "sym" (more symbols: iOS's "#+=" page). "layer" goes to abc or 123, "sym" goes from
123 to sym, and "nums" goes back.
"""

import json
from pathlib import Path


def row(chars, y, x0=0.0, w=1.0):
    return [{"c": c, "x": x0 + i * w, "y": y, "w": w, "h": 1.0, "kind": "char"} for i, c in enumerate(chars)]


def ctl(c, x, y, w, label):
    return {"c": c, "x": x, "y": y, "w": w, "h": 1.0, "kind": "ctl", "label": label}


def bottom_row(layer_label):
    return [
        ctl("layer", 0.0, 3, 1.5, layer_label),
        {"c": ",", "x": 1.5, "y": 3, "w": 1.0, "h": 1.0, "kind": "char"},
        {"c": " ", "x": 2.5, "y": 3, "w": 5.0, "h": 1.0, "kind": "char", "label": "space"},
        {"c": ".", "x": 7.5, "y": 3, "w": 1.0, "h": 1.0, "kind": "char"},
        ctl("send", 8.5, 3, 1.5, "send"),
    ]


abc = (
    row("qwertyuiop", 0)
    + row("asdfghjkl", 1, x0=0.5)
    + row("zxcvbnm", 2, x0=1.5)
    + [ctl("bksp", 8.5, 2, 1.5, "⌫")]
    + bottom_row("123")
)
nums = (
    row("1234567890", 0)
    + row('-/:;()$&@"', 1)
    + row(".,?!'", 2, x0=1.5, w=1.4)
    + [ctl("bksp", 8.5, 2, 1.5, "⌫")]
    + bottom_row("ABC")
    + [ctl("sym", 0.0, 2, 1.5, "#+=")]
)
sym = (
    row("[]{}#%^*+=", 0)
    + row("_\\|~<>€£¥•", 1)
    + row(".,?!'", 2, x0=1.5, w=1.4)
    + [ctl("bksp", 8.5, 2, 1.5, "⌫")]
    + bottom_row("ABC")
    + [ctl("nums", 0.0, 2, 1.5, "123")]
)

layout = {"width": 10.0, "rows": 4, "row_aspect": 1.35, "layers": {"abc": abc, "123": nums, "sym": sym}}
out = Path(__file__).resolve().parent.parent / "kb" / "layout.json"
out.write_text(json.dumps(layout, ensure_ascii=False, indent=1) + "\n")
print(f"wrote {out}")
