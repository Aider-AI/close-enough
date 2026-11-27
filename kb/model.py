"""The small decoder: T5Gemma 2 (encoder-decoder) plus layers that feed touch geometry into the encoder.

Every touch row (kb/features.py) adds to its likely keys' token embeddings:
- `geo`: Fourier features of its position and its move from the previous row;
- `shape`: an MLP over the local shape of the path around it (zero for a plain tap).
Both start at zero, so a pretrained model or an older checkpoint begins unchanged and learns how much to trust
position, relative motion and shape.
"""

import json
import math
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel, AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.models.t5gemma2.modeling_t5gemma2 import T5Gemma2MultiModalProjector

from .features import SHAPE_DIM, TOUCH_MARK, Featurizer

BASE = Path(__file__).resolve().parent.parent / "data" / "models" / "t5gemma-2-270m-270m"
FREQS = [2 * math.pi / p for p in (20.0, 8.0, 4.0, 2.0, 1.0)]  # periods in key pitches
GEO_DIM = 4 + 4 * 2 * len(FREQS)


def fourier(geo: torch.Tensor) -> torch.Tensor:
    """(..., 4) [x, y, dx, dy] in key pitches -> (..., GEO_DIM)."""
    f = torch.tensor(FREQS, device=geo.device, dtype=geo.dtype)
    a = geo.unsqueeze(-1) * f  # (..., 4, F)
    return torch.cat([geo / 10.0, torch.sin(a).flatten(-2), torch.cos(a).flatten(-2)], dim=-1)


def zero_linear(n_in: int, n_out: int) -> nn.Linear:
    layer = nn.Linear(n_in, n_out)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def strip_vision(lm) -> None:
    """T5Gemma 2 is multimodal: 417M of its 786M parameters are an image encoder this keyboard never uses (the
    forward pass only runs it on images). Swap in a tiny stand-in, so it costs no memory and checkpoints stay small."""
    enc = lm.get_encoder()
    v = lm.config.encoder.vision_config
    if v.hidden_size > 16:
        side = int(lm.config.encoder.mm_tokens_per_image ** 0.5)
        v.hidden_size, v.intermediate_size, v.num_hidden_layers, v.num_attention_heads = 8, 8, 1, 1
        v.image_size, v.patch_size = side, 1  # the projector pools side x side patches
    enc.config.vision_config = v
    enc.vision_tower = AutoModel.from_config(v)
    enc.multi_modal_projector = T5Gemma2MultiModalProjector(enc.config)


class KbModel(nn.Module):
    def __init__(self, lm, tok, candidates: bool = True):
        super().__init__()
        self.lm = lm
        d = lm.get_input_embeddings().weight.shape[1]
        self.geo = zero_linear(GEO_DIM, d)
        self.shape = nn.Sequential(nn.Linear(SHAPE_DIM, 512), nn.GELU(), zero_linear(512, d))
        self.mark = tok.convert_tokens_to_ids(TOUCH_MARK)
        self.candidates = candidates  # whether inputs include lexicon candidates for swipes

    def featurizer(self, tok) -> Featurizer:
        return Featurizer(tok, candidates=self.candidates)

    def embed(self, ids, weights, kind, geo, shape):
        E = self.lm.get_input_embeddings()  # Gemma scales embeddings inside this module
        x = (E(ids) * weights.unsqueeze(-1).to(E.weight.dtype)).sum(-2)
        touch = (kind == 1).unsqueeze(-1).to(x.dtype)
        mark = E(torch.tensor([self.mark], device=ids.device))[0]
        dt = self.geo.weight.dtype
        extra = self.geo(fourier(geo.to(dt))) + self.shape(shape.to(dt))
        return x + touch * (mark + extra.to(x.dtype))

    def forward(self, ids, weights, kind, geo, shape, mask, labels):
        return self.lm(inputs_embeds=self.embed(ids, weights, kind, geo, shape), attention_mask=mask, labels=labels)

    def generate(self, ids, weights, kind, geo, shape, mask, max_new_tokens=160, beams=1):
        return self.lm.generate(inputs_embeds=self.embed(ids, weights, kind, geo, shape), attention_mask=mask,
                                max_new_tokens=max_new_tokens, num_beams=beams, do_sample=False)

    def save(self, path: Path, tok) -> None:
        path = Path(path)
        self.lm.save_pretrained(path)
        tok.save_pretrained(path)
        torch.save(self.geo.state_dict(), path / "geo.pt")
        torch.save(self.shape.state_dict(), path / "shape.pt")
        (path / "kb.json").write_text(json.dumps({"candidates": self.candidates}) + "\n")

    @classmethod
    def load(cls, path=BASE, dtype=torch.float32, candidates: bool | None = None):
        """Our checkpoint, or the pretrained base. Layers a checkpoint lacks start at zero."""
        path = Path(path)
        tok = AutoTokenizer.from_pretrained(path)
        cfg = json.loads((path / "kb.json").read_text()) if (path / "kb.json").exists() else {}
        cand = candidates if candidates is not None else cfg.get("candidates", True)
        # .to(dtype) also converts buffers: T5Gemma 2 keeps its embedding scale in bf16.
        lm = AutoModelForSeq2SeqLM.from_pretrained(path, dtype=dtype)
        strip_vision(lm)
        m = cls(lm.to(dtype), tok, cand)
        for name in ("geo", "shape"):
            if (path / f"{name}.pt").exists():
                getattr(m, name).load_state_dict(torch.load(path / f"{name}.pt", map_location="cpu"))
        return m.to(dtype), tok
