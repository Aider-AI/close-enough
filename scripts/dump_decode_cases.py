"""Parity cases for the Swift decoder (ios/Decoder, Search.swift): the phone's logged messages, request by request,
with the text that kb/decoder.py gives with the llama.cpp judge, and every piece of text that the judge tokenized.

  uv run python scripts/dump_decode_cases.py --judge data/models/smollm2-135m-q8 data/phone/decode-cases-sends.json \
      [--messages 60] [--glued] [--digits]

--glued keeps only the messages with glued text: a symbol inside a word ("x=y", "don't") or two symbols together
("!!"). The search reads such text in the tokenizer's own tokens, which can differ from its pieces' tokens.
--digits keeps only the messages with a letter tap next to a digit tap ("c4", "2pm"), by the keys shown.
--after-word keeps only the messages typed right after a word in the field: their first taps may end that word.
--edits keeps only edits (kb/edits.py): the messages typed with text after the cursor, or right after the user
deleted text there. Each request gets the message's "after" and "deleted", the reply's "back", and "fix": the new
case of the word after the cursor (kb/edits.py, fix_case), or "" for none.

{"tokens": {text: ids}, "prompts": {text: ids}, "messages": [{"touches", "swipes", "requests": [
    {"ev", "final", "before", "context", "text", "held", "head", "passes", "ms"[, "after", "deleted", "back", "fix"]}]}]}
"ev" holds a request's live touches as indices into "touches"; a swipe carries "sw", an index into "swipes" (the
reader's candidates). The cases are the user's typing, so the name must contain "sends".
"""

import argparse
import glob
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from replay_typing import messages  # noqa: E402

from kb.decoder import Decoder, fragment  # noqa: E402
from kb.edits import fix_case, is_edit  # noqa: E402
from kb.layout import get_layer  # noqa: E402

KEEP = ("type", "pts", "layer", "shift", "typed", "t")
GLUED = re.compile(r"\S[^\w\s]\w|[^\w\s]{2}")


def digit_glued(r: dict) -> bool:
    """A letter tap next to a digit tap, by the keys that the keyboard showed."""
    keys = [get_layer(e.get("layer", "abc")).nearest(*e["pts"][0][:2]) if e["type"] == "tap" else " "
            for e in r["events"] if not e.get("deleted")]
    return any((a.isalpha() and b.isdigit()) or (a.isdigit() and b.isalpha()) for a, b in zip(keys, keys[1:]))


def edit_fields() -> dict[str, tuple[str, str]]:
    """For each phone message, by its session and its first decode's time: the text after the cursor at its start,
    from its send or end record, and what the user deleted at the cursor just before it, from the edit records since
    the last message. An edit record that deleted nothing (a cursor move) starts that text again."""
    out: dict[str, tuple[str, str]] = {}
    first: dict[str, float] = {}  # session -> the open message's first decode time
    deleted: dict[str, str] = {}  # session -> the deletions since the last message or cursor move
    for f in sorted(glob.glob(str(ROOT / "data" / "log" / "*.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            s = r.get("session") or ""
            if r["kind"] == "edit":
                deleted[s] = r.get("deleted", "") + deleted.get(s, "") if r.get("deleted") else ""
            elif r["kind"] == "decode" and s not in first:
                first[s] = r["ts"]
            elif r["kind"] in ("send", "end"):
                if s in first:
                    out[f"{s}|{first.pop(s):.3f}"] = (r.get("after", ""), deleted.get(s, ""))
                deleted[s] = ""
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--judge", type=Path, required=True)
    ap.add_argument("--messages", type=int, default=60)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--glued", action="store_true", help="only messages with glued text")
    ap.add_argument("--digits", action="store_true", help="only messages with a letter tap next to a digit tap")
    ap.add_argument("--after-word", action="store_true", help="only messages typed right after a word in the field")
    ap.add_argument("--edits", action="store_true", help="only edits, with their text after the cursor")
    a = ap.parse_args()
    if "sends" not in a.out.name:
        sys.exit("the cases come from the user's typing: the name must contain 'sends'")
    dec = Decoder(judge=a.judge)
    J = dec.judge
    toks, prompts = {}, {}
    plain = J.tokens

    def tokens(chunk):
        ids = plain(chunk)
        toks[chunk] = list(ids)
        return ids

    J.tokens = tokens
    fields = edit_fields() if a.edits else {}

    def edit_of(m: list[dict]) -> tuple[str, str]:
        if "deleted" in m[0]:  # the keyboard sends both with each decode since it decodes edits
            return m[0].get("after", ""), m[0]["deleted"]
        return fields.get(f"{m[0].get('session') or ''}|{m[0]['ts']:.3f}", ("", ""))

    msgs = [m for m in messages([]) if (not a.glued or any(GLUED.search(r["text"]) for r in m))
            and (not a.digits or any(digit_glued(r) for r in m))
            and (not a.after_word or any(fragment(r.get("before", "")) for r in m))
            and (not a.edits or is_edit(*edit_of(m)))]
    random.Random(a.seed).shuffle(msgs)
    out = []
    for k, m in enumerate(msgs[: a.messages]):
        touches, ids, swipes, sw, reqs = [], {}, [], {}, []
        for r in m:
            live = []
            for e in r["events"]:
                if e.get("deleted"):
                    continue
                e = {f: e[f] for f in KEEP if f in e}
                if e["type"] == "swipe":
                    key = json.dumps(e["pts"])
                    if key not in sw:
                        cands, spelled = dec.reader.candidates(e["pts"], top=dec.cfg["top_swipe"])
                        sw[key] = len(swipes)
                        swipes.append({"cands": [[w, float(v)] for w, v in cands], "spelled": spelled})
                    e["sw"] = sw[key]
                key = json.dumps(e, sort_keys=True)
                if key not in ids:
                    ids[key] = len(touches)
                    touches.append(e)
                live.append(ids[key])
            ctx, before = r.get("context") or [], r.get("before", "")
            after, deleted = edit_of(m)
            res = dec.decode(r["events"], ctx, bool(r.get("shorthand")), session=f"case-{k}", final=bool(r.get("final")),
                             before=before, after=after, deleted=deleted)
            prompts[J.prompt_text] = list(J.prompt_ids)
            req = {"ev": live, "final": bool(r.get("final")), "before": before, "context": ctx,
                   "shorthand": bool(r.get("shorthand")), "text": res["text"], "held": res["held"], "head": res["head"],
                   "passes": res["passes"], "ms": res["ms"]}
            if a.edits:
                req.update(after=after, deleted=deleted, back=res.get("back"))
                if "back" in res:  # the case of the word after the cursor, after this decode
                    req["fix"] = fix_case(before[:len(before) - res["back"]] + res["text"], after, was=before) or ""
            reqs.append(req)
        out.append({"touches": touches, "swipes": swipes, "requests": reqs})
    a.out.write_text(json.dumps({"tokens": toks, "prompts": prompts, "messages": out}))
    n = sum(len(m["requests"]) for m in out)
    print(f"{a.out}: {len(out)} messages, {n} requests, {len(toks)} pieces of text, {len(prompts)} prompts, "
          f"{sum(r['shorthand'] for m in out for r in m['requests'])} requests with shorthand")


if __name__ == "__main__":
    main()
