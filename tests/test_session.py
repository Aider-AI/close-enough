"""A session's memory must not change the result: decoding a message touch by touch with a session gives the
same text at every step as decoding each prefix from scratch. It prints how many judge passes the memory saves,
and the cost of live typing: a rough decode after each touch, then an exact one at the end.

The judge is the phone's model in f32 (kb/judge.py, PHONE_JUDGE_F32): its cached rows give a fresh pass's scores to
rounding. So two texts within NEAR_TIE nats of each other can still swap places. Such a difference is printed and
allowed; a larger one fails.

  uv run python tests/test_session.py [N sends]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kb import yardstick  # noqa: E402
from kb.decoder import Decoder  # noqa: E402
from kb.judge import PHONE_JUDGE_F32  # noqa: E402

NEAR_TIE = 0.05  # nats
# No tap-model fitting: a session keeps its fit, which would differ from a fresh one.
dec = Decoder(judge=PHONE_JUDGE_F32, fit_rounds=0)
J = dec.judge
cases = yardstick.sends()
if not cases:
    print("skip: no sends in data/log/ (the Debug build's typing log)")
    sys.exit(0)
pick = [c for c in cases if len(c["ref"].split()) >= 4][: int(sys.argv[1]) if len(sys.argv) > 1 else 4]
bad = 0
for k, c in enumerate(pick):
    live = [e for e in c["events"] if not e.get("deleted")]
    plain, inc, ms = 0, 0, []
    for m in range(1, len(live) + 1):
        a = dec.decode(live[:m], c["context"], c["shorthand"])
        b = dec.decode(live[:m], c["context"], c["shorthand"], session=f"s{k}")
        plain, inc = plain + a["passes"], inc + b["passes"]
        ms.append(b["ms"])
        if a["text"] != b["text"]:
            tie = abs(a["score"] - b["score"]) < NEAR_TIE
            bad += not tie
            print(f"  {'near-tie' if tie else 'DIFFERENT'} at touch {m}: plain {a['text']!r} {a['score']:.4f} / "
                  f"session {b['text']!r} {b['score']:.4f}")
    free = len(J.free_rows) + len(dec.sess["rows"]) if dec.sess else len(J.free_rows)
    assert free == J.rows - 1, "judge rows leaked"
    lv, lms = 0, []
    for m in range(1, len(live) + 1):  # live typing: rough decodes
        r = dec.decode(live[:m], c["context"], c["shorthand"], session=f"live{k}", final=False)
        lv += r["passes"]
        lms.append(r["ms"])
    end = dec.decode(live, c["context"], c["shorthand"], session=f"live{k}", final=True)
    if end["text"] != b["text"]:
        bad += 1
        print(f"  DIFFERENT after live typing: {end['text']!r} / {b['text']!r}")
    lms.sort()
    print(f"{len(live):3d} touches: passes {plain} from scratch, {inc} with the session ({inc / len(live):.1f} per touch), "
          f"{lv} typing live ({lv / len(live):.1f} per touch) + {end['passes']} at the end; "
          f"live per touch p50 {lms[len(lms) // 2]} ms, max {lms[-1]} ms  {b['text']!r}")
assert not bad
print("ok")
