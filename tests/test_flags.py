"""The keyboard's flag: a flagged send is marked by kb/yardstick.labelled_sends and left out of the judge's training
(scripts/finetune_judge.py, user_examples). The last flag record for a message id wins, whatever the file order. It
runs on made-up records in a folder of its own, never on data/log/.

  uv run python tests/test_flags.py
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from kb import yardstick  # noqa: E402

tmp = Path(tempfile.mkdtemp(prefix="kb-flags-test-"))
(tmp / "data" / "log").mkdir(parents=True)
yardstick.ROOT = tmp
yardstick.LABELS = tmp / "data" / "log" / "labels.json"

T = 1_795_000_000.0  # 2026-11-18, Pacific


def send(msg, ts, text):
    return {"kind": "send", "source": "ios", "session": "ios-test", "msg": msg, "ts": ts, "final": text,
            "events": [], "context": []}


def flag(msgs, ts, on):
    return {"kind": "flag", "source": "ios", "session": "ios-test", "msgs": msgs, "on": on, "ts": ts}


day1 = [
    send("a", T, "kept one"),
    flag(["b"], T + 5, True),  # flagged while it was typed: before its send
    send("b", T + 10, "flagged one"),
    send("c", T + 20, "flag off again"),
    flag(["c"], T + 25, True),
    flag(["x", "d"], T + 26, True),  # a group: an earlier piece and the send
]
day2 = [
    flag(["c"], T + 30, False),  # the user took the flag off
    send("d", T + 20.5, "a piece's send"),  # a late record, in the next day's file
]
for name, recs in [("2026-11-18.jsonl", day1), ("2026-11-19.jsonl", day2)]:
    (tmp / "data" / "log" / name).write_text("".join(json.dumps(r) + "\n" for r in recs))

flags = yardstick.fold_flags(day2 + day1)
assert flags == {"b": True, "c": False, "x": True, "d": True}, flags

got = {r["msg"]: bool(r.get("flagged")) for r, _ in yardstick.labelled_sends()}
assert got == {"a": False, "b": True, "c": False, "d": True}, got

import finetune_judge  # noqa: E402

texts = [t for _, t in finetune_judge.user_examples("2000-01-01", "2999-12-31")]
assert texts == ["kept one", "flag off again"], texts
print("ok: flags fold by time; flagged sends are marked and left out of training")
