"""The retype fix: the user flicks left from the space bar, types the wrong words again, and flicks right. The
decoder finds the words of the message that the retype replaces, reads the old and the new touches of those words
together, and gives the message with the fix.

- A span is one word of the message's decode, or a few words in a row. Its touches are the touches of its word
  arcs.
- The spans are ranked by a cheap score: the old touches proposed a word of the retype (1), plus how alike the keys
  of the old touches and of the retype are (0 to 1). A tie goes to the span whose length is the retype's word
  count. On 28 logged fixes the first span held the fixed word in 25; the judge's choice among 3 spans did worse.
- A span is decoded when it is needed: the first TOP at once, the next ones on request (`decode_span`). All the
  decodes use the typing session's memory, so the judge's work on the text before the span is not done again.
  The span's touches are replaced by the retype, and the whole message is decoded
  again with the judge. A word over the whole retype also gets the old touches' evidence for it, or FLOOR below
  their worst candidate if the old touches did not propose it. The old word itself pays PEN: the user retyped it
  because it was wrong. No arc crosses either end of the retype: in the Simulator, the arc "what" read the old
  "a", a space tap and the retype "hat" together, and "A cat" became "What".
- With HOLD, the words outside the span stay as they were: the search may use only the old decode's arc at each
  of their positions. The user retyped the wrong words, and only those change. Without it, the judge read the whole
  message again, and in the Simulator "A cat on a mat" with the retype "hat" became "A cat in a hat".
- Anchors: the user may retype a right word next to the wrong ones, to show where the fix goes. A retyped word at
  an end of the retype is an anchor if it reads as the message word next to the span. It also is one if it reads
  as no word of the lexicon ("ojase") and the message word is among its candidates ("phase"). The anchor keeps its
  old word and touches, and only the retype's words between the anchors replace the span. Each anchor adds ANCHOR
  to the cheap score. Without anchors, the retype "a hat" for "on a mat" replaced "mat" alone and gave "on a a
  hat". A reading that is a word of the lexicon must be the message word itself: the retype "phase probe" for
  "phase prove" has the same keys at its end as the old touches, and "prove" was a candidate of "probe".
- The fixed words become kept swipes (an event with "typed", marked "fixed"): later decodes keep them as they are.
  With HOLD, the other words of the message become kept swipes too. Without that, the next decode of the message
  changed a word outside the span in some fixes ("annealed" to "Anker", "chat" to "chart").

The Swift port is ios/Decoder/Sources/KBDecoder/Fix.swift. scripts/fix_test.py tests this file on the typing log.
"""

import copy
import functools
import re

FLOOR = 3.0  # a word that the old touches did not propose: this far below their worst candidate
PEN = 6.0  # the old word, chosen again
TOP = 1  # spans decoded at once; the keyboard asks for the next one when the user flicks left again
JOIN_MS = 1500  # the time gap at each end of the retype (above dot_ms: no ". " from two spaces)
HOLD = True  # the words outside the span stay as they were
ANCHOR = 1.0  # the cheap score of each anchor


def splice(ev: list[dict], a: int, b: int, retype: list[dict]) -> list[dict]:
    """The message with touches a..b replaced by the retype. Times are moved so that they rise, with JOIN_MS at
    each end of the retype."""
    out, clock = [], None
    for seg in (ev[:a], retype, ev[b:]):
        base = None
        for e in seg:
            e = copy.deepcopy(e)
            if base is None:
                base = e["pts"][0][2] - (clock + JOIN_MS if clock is not None else e["pts"][0][2])
            for q in e["pts"]:
                q[2] -= base
            clock = e["pts"][-1][2]
            out.append(e)
    return out


def lev(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def keys(dec, events: list[dict]) -> str:
    """The letters of the touches' plain reading (each tap's nearest key, each swipe's own word)."""
    return re.sub(r"[^a-z]", "", dec.literal(events, dec.swipe_words(events)).lower())


def nw(s: str) -> str:
    """A word for an anchor match: lower case, letters, digits and apostrophes only."""
    return re.sub(r"[^a-z0-9']", "", s.lower())


def run(dec, events: list[dict], before: str, edit=None, session: str | None = None):
    """The exact decode of `events`, with the memory of typing session `session` (None: no memory). `edit(lattice)`
    may change the lattice first. Gives (the best hypothesis, the lattice before the pruning)."""
    with dec.lock:
        dec.fresh_line = dec.cfg["use_before"] and before.rstrip(" \t").endswith("\n")
        dec.judge.set_prompt(dec.prompt([], before if dec.cfg["use_before"] else ""))
        _, lat = dec.fit_taps(events)
        if edit:
            edit(lat)
        try:
            best = dec.search(dec.prune(lat), dec._session(session), True)
        except RuntimeError:  # the judge pool is full: start the session's memory over, as decode does
            dec._empty_pool([], before)
            best = dec.search(dec.prune(lat), dec._session(session), True)
    return best, lat


def pieces(best) -> list[dict]:
    """The path of a hypothesis, first piece first: its touches, its arc, the form and where it is in the text."""
    out, h = [], best
    while h.back:
        prev, start, arc, form = h.back
        out.append({"a": start, "b": arc.end, "arc": arc, "form": form, "c0": len(prev.text), "c1": len(h.text)})
        h = prev
    return out[::-1]


def words(best) -> list[dict]:
    """The words of a decode as the field shows them (split at spaces), each with the touches of its word arcs.
    `w` is the word arc's word when the field word is one word arc; `ev` is the arcs' evidence."""
    ps = [p for p in pieces(best) if p["arc"].kind == "word" and p["c1"] > p["c0"]]
    out = []
    for m in re.finditer(r"\S+", best.text):
        mine = [p for p in ps if m.start() <= p["c1"] - 1 < m.end()]
        out.append({"text": m.group(), "a": min((p["a"] for p in mine), default=None),
                    "b": max((p["b"] for p in mine), default=None),
                    "w": mine[0]["arc"].texts[0] if len(mine) == 1 else None, "ev": sum(p["arc"].ev for p in mine)})
    return out


def kept(dec, events: list[dict], best, a: int, n: int, every: bool = False) -> list[dict]:
    """`events` with each word arc of `best` inside touches a..a + n turned into one kept swipe of its word, marked
    "fixed". With `every`, the other word arcs become kept swipes too, not marked."""
    out, i = [], 0
    for p in pieces(best):
        inside = not (p["b"] <= a or p["a"] >= a + n)
        if p["arc"].kind != "word" or not (inside or every):
            continue
        out += [copy.deepcopy(e) for e in events[i:p["a"]]]
        part = events[p["a"]:p["b"]]
        w = p["arc"].texts[0]
        e = {"type": "swipe", "layer": "abc", "pts": [q for x in part for q in copy.deepcopy(x["pts"])],
             "t": part[0].get("t"), "typed": w.lower() if w.lower() in dec.lex.index else w}
        if inside:
            e["fixed"] = True
        if part[0].get("shift"):
            e["shift"] = part[0]["shift"]
        out.append(e)
        i = p["b"]
    return out + [copy.deepcopy(e) for e in events[i:]]


def candidates(dec, live: list[dict], retype: list[dict], before: str, top: int | None = TOP,
               floor: float = FLOOR, pen: float = PEN, session: str | None = None, hold: bool = HOLD,
               anchor: float | None = ANCHOR) -> dict:
    """The spans that the retype may replace, best first. `live` and `retype` hold the touches that are not deleted.
    Gives {"words": the decode's words, "nr": the retype's word count, "spans": [...]}; each span has its word span
    k..k2, its touches a..b, the cheap score `pre`, the judge's `score` (None if not decoded), `text` and `events`
    (the message after the fix). With anchors, retype words 0..p and the last q are anchors: the retype's touches
    rs..re (its m middle words) replace the span. The spans come in the order of the cheap score. The first `top`
    are decoded (None: all); `decode_span` decodes another one. `anchor` None: no anchors."""
    best, lat = run(dec, live, before, session=session)
    ws = words(best)
    _, rlat = dec.fit_taps(retype)
    rpath = dec.best_path(dec.prune(rlat))
    rw = [(i, x.end, x.texts[0], x.src) for i, x in rpath if x.kind == "word"]  # the retype's words
    nr = max(1, len(rw))
    olds, floors = [], []  # per word: what its touches proposed, and the evidence of a word they did not propose
    for w in ws:
        o = {} if w["w"] is None else {x.texts[0]: x.ev for x in lat[w["a"]] if x.end == w["b"] and x.kind == "word"}
        olds.append(o)
        floors.append((min(o.values()) if o else w["ev"]) - floor)

    @functools.cache
    def same(j: int, w: int) -> bool:
        """Retype word j reads as message word w: it is the word, or it is no word of the lexicon and w is a
        candidate of its touches."""
        i, e, t, src = rw[j]
        if ws[w]["a"] is None:
            return False
        if nw(ws[w]["text"]) == nw(t):
            return True
        return src == "lit" and nw(ws[w]["text"]) in {nw(x.texts[0]) for x in rlat[i] if x.kind == "word" and x.end == e}

    spans = []
    ends = [(0, 0)] + [(p, q) for p in range(nr) for q in range(nr - p) if p + q and anchor is not None and len(rw) == nr]
    for p, q in ends:
        m = nr - p - q
        rs, re_ = rw[p][0] if p else 0, rw[nr - q - 1][1] if q else len(retype)
        mid = retype[rs:re_]
        mkeys = keys(dec, mid)
        mwords = {x.texts[0] for x in rlat[rs] if x.kind == "word" and x.end == re_}
        for k in range(p, len(ws)):
            if not all(same(j, k - p + j) for j in range(p)):
                continue
            for L in sorted({m - 1, m, m + 1}):
                k2 = k + L
                if L < 1 or k2 + q > len(ws) or any(w["a"] is None for w in ws[k:k2]):
                    continue
                if not all(same(nr - q + j, k2 + j) for j in range(q)):
                    continue
                a, b = ws[k]["a"], ws[k2 - 1]["b"]
                ok = keys(dec, live[a:b])
                sim = 1.0 - lev(ok, mkeys) / max(1, len(ok), len(mkeys))
                overlap = L == 1 and bool(mwords & (olds[k].keys() - {ws[k]["w"]}))
                spans.append({"k": k, "k2": k2, "a": a, "b": b, "L": L, "m": m, "p": p, "q": q, "rs": rs, "re": re_,
                              "pre": sim + overlap + (anchor or 0.0) * (p + q), "sim": sim, "overlap": overlap,
                              "score": None, "text": None, "events": None})
    spans.sort(key=lambda s: (-s["pre"], abs(s["L"] - s["m"])))
    got = {"words": [w["text"] for w in ws], "text": best.text, "nr": nr, "spans": spans,
           "ctx": {"live": live, "retype": retype, "before": before, "olds": olds, "floors": floors,
                   "was": [w["w"] for w in ws], "pen": pen, "session": session, "hold": hold,
                   "path": [(p["a"], p["b"], p["arc"].kind, p["arc"].texts[0] if p["arc"].texts else "")
                            for p in pieces(best)]}}
    for i in range(min(top, len(spans)) if top else len(spans)):
        decode_span(dec, got, i)
    return got


def decode_span(dec, got: dict, i: int) -> dict:
    """Decode span i of `got` (from `candidates`), if it is not decoded yet, and give it."""
    s, c = got["spans"][i], got["ctx"]
    if s.get("done"):
        return s
    s["done"] = True
    k, k2, a, b = s["k"], s["k2"], s["a"], s["b"]
    mid = c["retype"][s["rs"]:s["re"]]  # the anchors keep their old touches
    one = k2 == k + 1 and c["was"][k] is not None
    old, fl, end, was = c["olds"][k] if one else {}, sum(c["floors"][k:k2]), a + len(mid), c["was"][k]

    shift = len(mid) - (b - a)
    held = {}  # a position outside the span, in the message after the fix -> the old decode's arc there
    for p0, p1, kind, w in c["path"] if c["hold"] else ():
        if p1 <= a:
            held[p0] = (p1, kind, w)
        elif p0 >= b:
            held[p0 + shift] = (p1 + shift, kind, w)

    def edit(L):
        for i in range(end):  # no word reads old touches and retyped ones together
            L[i][:] = [x for x in L[i] if x.end <= (a if i < a else end)]
        for i, (e, kind, w) in held.items():
            keep = [x for x in L[i] if x.end == e and x.kind == kind and (x.texts[0] if x.texts else "") == w]
            if keep:  # the refit tap model may have lost the old word: then the position stays open
                L[i][:] = keep
        for x in L[a]:
            if one and x.end == end and x.kind == "word":
                x.ev += old.get(x.texts[0], fl) - (c["pen"] if x.texts[0] == was else 0.0)
            else:
                x.ev += fl

    ev = splice(c["live"], a, b, mid)
    h, _ = run(dec, ev, c["before"], edit, c["session"])
    if h is not None and h.score >= -1e17:
        s["score"], s["text"], s["events"] = h.score, h.text, kept(dec, ev, h, a, len(mid), c["hold"])
    return s


def norm_text(s: str) -> str:
    """A text for comparison: words only, as the yardstick counts them (no case, no punctuation)."""
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", s.lower()).split())
