"""Write the lexicon (kb/lexicon.py) as one binary file for the Swift decoder (ios/Decoder, Lexicon.swift).

  uv run python scripts/export_lexicon.py data/phone/lexicon.bin
  uv run python scripts/export_lexicon.py --skeleton data/phone/skeleton.bin

Little-endian. "KBLX1\\0\\0\\0", then int32 nodes, words, ends, end-word ids, word bytes; then the arrays:
first_child int32[nodes], n_child int32[nodes], letter uint8[nodes], depth uint8[nodes], end_index int32[nodes],
end_logf float32[ends], end_off int32[ends + 1], end_words int32[ids], logf float64[words], word_off int32[words + 1],
the words' UTF-8 bytes. The uint8 arrays are padded to 4 bytes.
--skeleton writes the trie of the words' skeletons (kb/lexicon.skeleton, for kb/taps.SpellMatcher) with no words:
its end_words are ids into lexicon.bin's words, which Lexicon.swift shares.
"""

import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kb.lexicon import get_lexicon, get_skeleton_lexicon  # noqa: E402


def main():
    skel = sys.argv[1] == "--skeleton"
    out = Path(sys.argv[-1])
    lex = get_skeleton_lexicon() if skel else get_lexicon()
    n, ends = len(lex.parent), len(lex.end_words)
    off = np.cumsum([0] + [len(ws) for ws in lex.end_words]).astype("<i4")
    ids = np.array([w for ws in lex.end_words for w in ws], dtype="<i4")
    raw = [] if skel else [w.encode() for w in lex.words]
    logf = [] if skel else lex.logf
    woff = np.cumsum([0] + [len(b) for b in raw]).astype("<i4")
    pad = lambda b: b + b"\0" * (-len(b) % 4)  # noqa: E731
    parts = [b"KBLX1\0\0\0", struct.pack("<5i", n, len(raw), ends, len(ids), int(woff[-1])),
             lex.first_child.astype("<i4").tobytes(), lex.n_child.astype("<i4").tobytes(),
             pad(lex.letter.astype("u1").tobytes()), pad(lex.depth.astype("u1").tobytes()),
             lex.end_index.astype("<i4").tobytes(), lex.end_logf.astype("<f4").tobytes(), off.tobytes(), ids.tobytes(),
             np.array(logf, dtype="<f8").tobytes(), woff.tobytes(), b"".join(raw)]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b"".join(parts))
    print(f"{out}: {n} nodes, {len(raw)} words, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
