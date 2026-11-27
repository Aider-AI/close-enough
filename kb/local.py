"""Run the fine-tuned small decoder (kb/model.py) on this machine's CPU."""

import os
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path

import torch

from .layout import get_layer
from .model import KbModel
from .swipe import get_lexicon

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / "models" / "current"
MAX_NEW = 160
# Beam search keeps several spellings open, so a swipe that reads as "soxet" letter by letter can still come out
# as "soccer". Width 2 got all of 4's gain on the user's sends and FUTO for ~85 ms more than greedy.
BEAMS = 2
DRAFTS = 64  # sessions whose last decode is kept as the draft for their next one


class LocalDecoder:
    def __init__(self, path: Path = DEFAULT_PATH, threads: int = 8, beams: int = BEAMS):
        torch.set_num_threads(threads)
        self.model, self.tok = KbModel.load(path, dtype=torch.bfloat16)
        self.model.eval()
        self.feat = self.model.featurizer(self.tok)
        self.lock = threading.Lock()  # one decode at a time; torch already uses all the threads
        self.name = Path(os.path.realpath(path)).name
        self.beams = beams  # 1 is greedy
        gc = self.model.lm.generation_config
        self.start = gc.decoder_start_token_id if gc.decoder_start_token_id is not None else gc.bos_token_id
        self.eos = set(gc.eos_token_id if isinstance(gc.eos_token_id, list) else [gc.eos_token_id])
        self.drafts: OrderedDict[str, list[int]] = OrderedDict()

    @torch.inference_mode()
    def decode(self, events: list[dict], context: list[dict], shorthand: bool, session: str | None = None) -> dict:
        """Decode the whole message. With a session, its previous decode is the draft: one decoder pass checks it,
        the part the model still agrees with is kept, and generation (beam search) starts where it first differs.
        While typing, that's usually just the end, so a re-decode costs a few tokens, not the whole message."""
        t0 = time.perf_counter()
        x = [torch.from_numpy(a)[None] for a in self.feat.encode(events, context, shorthand)]
        x[2] = x[2].long()
        mask = torch.ones(x[0].shape[:2], dtype=torch.long)
        lm = self.model.lm
        with self.lock:
            enc = lm.get_encoder()(inputs_embeds=self.model.embed(*x), attention_mask=mask)
            draft = self.drafts.get(session, []) if session else []
            kept = self._agreed(enc, mask, draft) if draft else 0
            if draft and kept == len(draft) and draft[-1] in self.eos:
                new = draft  # the model would write the draft exactly
            else:
                prefix = torch.tensor([[self.start] + draft[:kept]])
                out = lm.generate(encoder_outputs=enc, attention_mask=mask, decoder_input_ids=prefix,
                                  max_new_tokens=max(1, MAX_NEW - kept), num_beams=self.beams, do_sample=False)
                new = out[0, 1:].tolist()
                end = next((i for i, t in enumerate(new) if t in self.eos), None)
                new = new[: end + 1] if end is not None else new
            if session:
                self.drafts[session] = new
                self.drafts.move_to_end(session)
                while len(self.drafts) > DRAFTS:
                    self.drafts.popitem(last=False)
        text = re.sub(r"\s+([.,?!])", r"\1", self.tok.decode(new, skip_special_tokens=True)).strip()
        return {"text": text, "model": f"local:{self.name}", "ms": round(1000 * (time.perf_counter() - t0)),
                "kept": kept, "made": len(new) - kept}

    def _agreed(self, enc, mask, draft: list[int]) -> int:
        """How many leading draft tokens the model still picks (greedy), from one pass over the whole draft."""
        ids = torch.tensor([[self.start] + draft])
        pred = self.model.lm(encoder_outputs=enc, attention_mask=mask, decoder_input_ids=ids).logits[0].argmax(-1)
        agree = (pred[: len(draft)] == torch.tensor(draft)).tolist()
        return agree.index(False) if False in agree else len(draft)


_decoder: LocalDecoder | None = None
_load_lock = threading.Lock()


def get_decoder() -> LocalDecoder | None:
    """The local model, loaded on first use; None if models/current doesn't exist yet."""
    global _decoder
    with _load_lock:
        if _decoder is None and DEFAULT_PATH.exists():
            _decoder = LocalDecoder()
    return _decoder


def literal(events: list[dict]) -> str:
    """The nearest-key reading, shown under the decode: each tap's likeliest key, each swipe's best lexicon word."""
    out = ""
    for ev in events:
        if ev.get("deleted"):
            continue
        if ev["type"] == "swipe":
            cands = get_lexicon().candidates(ev["pts"], top=1)
            out += ("" if not out or out.endswith(" ") else " ") + (cands[0][0] if cands else "") + " "
        else:
            c = get_layer(ev.get("layer", "abc")).tap_probs(*ev["pts"][0][:2])[0][0]
            if not (c == " " and out.endswith(" ")):  # a space right after a swipe is already there
                out += c
    return out
