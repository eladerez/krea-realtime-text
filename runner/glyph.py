"""LIVE.md 23 Nov (phase 3; Elad: "There must be some training and adding components to make it work", "Start. You
have my permission to run on the vm"): a glyph branch for Krea Realtime 14B.

The typed line (the prompt's `It reads "..."`) is rendered as a plain strip of letters (black on white, one fixed font:
deterministic, like a tokenizer; no OCR, no tracker, nothing from the scene), encoded by Krea's own VAE encoder and its
own patch embedding (both frozen: the letters in the same features Krea's memory gives it, which is what the teacher's
memory write supplies and the prompt does not), and mapped by a small trainable network to N rows in the text encoder's
space (4096). Those rows go into the last N rows of the prompt embedding, rows that are always padding (umT5 pads to
512 with zeros, utils/wan_wrapper.py). The mapper's last layer starts at zero, so at step 0 the rows are zeros and the
model is exactly the model without the branch; nothing in Krea's code changes (third_party unchanged).

Prior work: glyph conditioning for text rendering in image diffusion (GlyphControl, Yang et al. 2023; AnyText, Tuo et
al. 2024; Glyph-ByT5, Liu et al. 2024). Here it is a prompt-side branch of a causal video model, trained by
distillation from the memory-write teacher (research/distill/PLAN_phase3.md).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FONT = ROOT / "assets/fonts/DejaVuSans-Bold.ttf"
READS = re.compile(r'It reads "([^"]+)"')
GH, GW = 64, 512            # the strip in pixels -> 8 x 64 latents -> 4 x 32 patch tokens
N_ROWS = (GH // 16) * (GW // 16)  # 128 prompt rows
TEXT_LEN = 512


def line_of(prompt: str) -> str | None:
    m = READS.search(prompt)
    return m.group(1) if m else None


def render(line: str) -> np.ndarray:
    """The line in black on white, centred, as large as fits the strip (uint8 [GH, GW, 3])."""
    img = Image.new("RGB", (GW, GH), (255, 255, 255))
    d = ImageDraw.Draw(img)
    size = 52
    while size > 10:
        f = ImageFont.truetype(str(FONT), size)
        x0, y0, x1, y1 = d.textbbox((0, 0), line, font=f)
        if x1 - x0 <= GW - 16 and y1 - y0 <= GH - 8:
            break
        size -= 2
    d.text(((GW - (x1 - x0)) / 2 - x0, (GH - (y1 - y0)) / 2 - y0), line, font=f, fill=(0, 0, 0))
    return np.asarray(img)


class GlyphBranch(nn.Module):
    """patch tokens of the rendered line [N_ROWS, dim] -> prompt rows [N_ROWS, text_dim]."""

    def __init__(self, dim: int = 5120, text_dim: int = 4096, hidden: int = 1024) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.inp = nn.Linear(dim, hidden)
        self.pos = nn.Parameter(torch.randn(N_ROWS, hidden) * 0.02)  # where in the strip: the letters' order
        self.mid = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, text_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self._tokens: dict[str, torch.Tensor] = {}
        self._enc = None

    def bind(self, vae_encoder, patch_embedding) -> "GlyphBranch":
        """Krea's frozen VAE encoder and patch embedding (kept outside the module: not trained, not saved)."""
        self._enc = (vae_encoder, patch_embedding)
        return self

    @torch.no_grad()
    def tokens(self, line: str) -> torch.Tensor:
        """The line's patch tokens [N_ROWS, dim] (frozen; cached per line)."""
        if line not in self._tokens:
            from v2v import encode_video_latent  # Krea's own encoder call (third_party/krea-realtime/v2v.py)
            vae, patch = self._enc
            px = torch.from_numpy(np.array(render(line))).permute(2, 0, 1).float().div(127.5).sub(1)[None]  # [1, 3, GH, GW]
            lat = encode_video_latent(vae, [None] * 55, resample_to=16, max_frames=81, video_path_or_url=None,
                                      frames=px.half(), height=GH, width=GW, stream=False)[0]  # [16, 1, GH/8, GW/8]
            w = patch.weight
            tok = patch(lat[None].to(w.device, w.dtype))  # [1, dim, 1, GH/16, GW/16]
            tok = tok.flatten(2).transpose(1, 2)[0]
            assert tok.shape[0] == N_ROWS, f"glyph tokens {tuple(tok.shape)}"
            self._tokens[line] = tok.float()
        return self._tokens[line]

    def forward(self, line: str) -> torch.Tensor:
        h = self.inp(self.norm(self.tokens(line).to(self.inp.weight.device)))
        h = F.gelu(h + self.pos)
        return self.out(F.gelu(self.mid(h)))  # [N_ROWS, text_dim]

    def insert(self, emb: torch.Tensor, prompt: str) -> torch.Tensor:
        """The prompt embedding [1, TEXT_LEN, text_dim] with the line's rows in its last N_ROWS rows (a new tensor;
        with gradients to the branch when they are on). No line in the prompt: unchanged."""
        line = line_of(prompt)
        if line is None:
            return emb
        assert emb.shape[1] == TEXT_LEN, f"prompt embedding {tuple(emb.shape)}"
        assert not bool(emb[:, TEXT_LEN - N_ROWS:].abs().any()), "the prompt reaches the glyph rows"
        rows = self(line).to(emb.dtype)
        return torch.cat([emb[:, :TEXT_LEN - N_ROWS], rows[None]], 1)


def wrap_text_encoder(enc, branch: GlyphBranch):
    """Krea's text encoder (or gen_krea's CachedText) with the glyph rows added to every prompt it encodes; `.inner`
    is the original (gen_krea puts it back when the arm ends)."""

    class GlyphText:
        def __init__(self) -> None:
            self.inner = enc

        def __call__(self, text_prompts: list[str]) -> dict:
            out = dict(self.inner(text_prompts=text_prompts))
            (q,) = text_prompts
            with torch.no_grad():
                out["prompt_embeds"] = branch.insert(out["prompt_embeds"], q)
            return out

        def __getattr__(self, name):  # .to(), .parameters(), ... reach the original (only names not found here)
            if name == "inner":
                raise AttributeError(name)
            return getattr(self.inner, name)

    return GlyphText()
