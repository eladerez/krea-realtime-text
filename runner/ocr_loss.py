"""LIVE.md 21 Nov (phase 2b; Elad: "Is there a loss function that incorporates the loss of letters and digits shown
incorrectly?", then "YOu have my permission to run the next phase"): a text-recognition loss for runner/lora_train.py.

The model's x0 prediction is cut to the text region (the sample's loss-weight cells >= 1, the tracked line padded), that
crop of the latents is decoded by Krea's own VAE decoder (zero caches sized to the crop; the 3 latents in order, so the
last latent gives the block's last 4 frames), and a pretrained text recogniser (TrOCR, transformers
VisionEncoderDecoderModel) scores the line the prompt names ("It reads \\"ROUTE 42\\"") with its teacher-forced
cross-entropy. A wrong letter or digit costs much more than a slightly moved right one, which the latent MSE cannot tell
apart (phase 1: "FOLL" for FULL, "B12" for C12). The recogniser and the decoder are frozen; gradients reach the adapters
through the decoded pixels and x0.
"""
from __future__ import annotations

import re

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

READS = re.compile(r'It reads "([^"]+)"')
LAT_H, LAT_W = 60, 104


def line_of(prompt: str) -> str | None:
    m = READS.search(prompt)
    return m.group(1) if m else None


def crop_box(weight: torch.Tensor, pad: int = 3, max_hw: tuple[int, int] = (32, 72)) -> tuple[int, int, int, int] | None:
    """The text region's box in latent cells (union over the block's latents of cells with weight >= 1), padded; None
    when the block has no verified text cell or the box is larger than max_hw (code-distill-r4: a cut line would reward
    inventing the letters cut off)."""
    m = (weight >= 1).any(0)
    if not bool(m.any()):
        return None
    ys, xs = torch.nonzero(m, as_tuple=True)
    y0, y1 = max(0, int(ys.min()) - pad), min(LAT_H, int(ys.max()) + 1 + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(LAT_W, int(xs.max()) + 1 + pad)
    if y1 - y0 > max_hw[0] or x1 - x0 > max_hw[1]:
        return None
    return y0, y1, x0, x1


def zero_caches(h: int, w: int, like: torch.Tensor) -> list[torch.Tensor]:
    """Krea's decoder caches (demo_utils/constant.py, sized for 60x104 latents) resized to an h x w crop: each layer's
    height and width are 1, 2, 4 or 8 times the latent's."""
    from demo_utils.constant import DECODER_ZERO_VAE_CACHE
    return [torch.zeros(c.shape[0], c.shape[1], c.shape[2], h * (c.shape[3] // LAT_H), w * (c.shape[4] // LAT_W),
                        device=like.device, dtype=like.dtype) for c in DECODER_ZERO_VAE_CACHE]


class GradScale(torch.autograd.Function):
    """Identity forward; the gradient multiplied by `s` (code-distill-r4 should-fix 1: the OCR term's gradient through
    the fp16 decoder is ~1e-5..1e-7 per element, below fp16's normal range; scaled up inside the decoder, down after)."""

    @staticmethod
    def forward(ctx, x, s):
        ctx.s = s
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return g * ctx.s, None


GSCALE = 1024.0


class OcrLoss:
    def __init__(self, name: str, device, tries: int = 4) -> None:
        import time
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        for i in range(tries):  # code-distill-r4 should-fix 5: the public model, no token on the VM; retry a refusal
            try:
                self.proc = TrOCRProcessor.from_pretrained(name)
                self.model = VisionEncoderDecoderModel.from_pretrained(name).to(device).eval()
                break
            except Exception:
                if i == tries - 1:
                    raise
                time.sleep(30 * (i + 1))
        cfg, gen = self.model.config, self.model.generation_config
        cfg.decoder_start_token_id = cfg.decoder_start_token_id or gen.decoder_start_token_id or self.proc.tokenizer.cls_token_id
        cfg.pad_token_id = cfg.pad_token_id or self.proc.tokenizer.pad_token_id
        self.model.requires_grad_(False)
        self.size = self.proc.image_processor.size
        self.device = device

    def decode(self, decoder, x0: torch.Tensor, box) -> torch.Tensor:
        """x0 [1, latents, 16, 60, 104] -> the crop's last decoded frame [3, H, W] in [-1, 1] (with gradients)."""
        y0, y1, x0_, x1 = box
        z32 = x0[:, :, :, y0:y1, x0_:x1].float()
        self.crop = z32  # the OCR term's gradient at x0 is read from here (KreaLive-free: lora_train hooks it)
        z = GradScale.apply(z32, 1.0 / GSCALE).to(torch.float16)
        caches = zero_caches(y1 - y0, x1 - x0_, z)
        out = checkpoint(lambda t: decoder(t, *caches)[0], z, use_reentrant=False)  # [1, frames, 3, H, W]
        return GradScale.apply(out[0, -1].float(), GSCALE)

    def pixels(self, img: torch.Tensor) -> torch.Tensor:
        """[3, H, W] in [-1, 1] -> TrOCR's input (its [0, 1] normalisation with mean 0.5, std 0.5 is the same range)."""
        h, w = (self.size["height"], self.size["width"]) if isinstance(self.size, dict) else (384, 384)
        return F.interpolate(img[None].float(), size=(h, w), mode="bilinear", align_corners=False, antialias=True)

    @torch.no_grad()
    def reference(self, decoder, target: torch.Tensor, weight: torch.Tensor, prompt: str) -> float | None:
        """LIVE.md 22 Nov (phase 2b try 2): the recogniser's cross-entropy on the TEACHER's crop (the sample's target
        latents, same box); None when there is no line or box. The trainer caches it per sample."""
        text, box = line_of(prompt), crop_box(weight)
        if text is None or box is None:
            return None
        y0, y1, x0_, x1 = box
        z = target[:, :, :, y0:y1, x0_:x1].to(torch.float16)
        img = decoder(z, *zero_caches(y1 - y0, x1 - x0_, z))[0][0, -1]
        return float(self.ce(self.pixels(img), text))

    def __call__(self, decoder, x0: torch.Tensor, weight: torch.Tensor, prompt: str,
                 ref: float | None = None, max_ref: float = 1.0) -> tuple[torch.Tensor | None, dict]:
        """The student's cross-entropy above the teacher's: max(0, CE(student crop) - ref). Try 1 (LIVE.md 22 Nov) scored
        the absolute CE: a crop that cuts the line ("TERY 42" for BATTERY 42) or a font the recogniser cannot read gave
        a large loss for letters that are not in the crop. Relative to the teacher's crop, those cancel; a block whose
        teacher crop does not read (ref > max_ref) is skipped."""
        text = line_of(prompt)
        box = crop_box(weight)
        if text is None or box is None:
            why = "no line" if text is None else ("no text cell" if not bool((weight >= 1).any()) else "box too large")
            return None, {"skip": why}
        if ref is None or ref > max_ref:
            return None, {"skip": "teacher crop does not read"}
        img = self.decode(decoder, x0, box)
        ce = self.ce(self.pixels(img), text)
        if float(ce.detach()) <= ref:  # code-distill-r4c: reads as well as the teacher: no term, no backward through it
            return None, {"skip": "reads as well as the teacher", "ce": float(ce.detach()), "ref": ref}
        return ce - ref, {"text": text, "box": box, "img": img.detach(), "ce": float(ce.detach()), "ref": ref}

    def ce(self, px: torch.Tensor, text: str) -> torch.Tensor:
        """Teacher-forced cross-entropy of `text`, aligned by hand (code-distill-r4 blocker: transformers 4.54.1's
        VisionEncoderDecoderModel(labels=...) shifts the labels and its default loss shifts the logits again, and the
        tokenizer's leading <s> is never generated): targets = the tokens without <s>, ending in </s>; decoder input =
        decoder_start_token_id + targets[:-1]."""
        ids = self.proc.tokenizer(text, return_tensors="pt").input_ids[:, 1:].to(self.device)
        start = torch.full((1, 1), int(self.model.config.decoder_start_token_id), dtype=ids.dtype, device=self.device)
        logits = self.model(pixel_values=px, decoder_input_ids=torch.cat([start, ids[:, :-1]], 1)).logits
        return F.cross_entropy(logits[0].float(), ids[0])

    @torch.no_grad()
    def read(self, img: torch.Tensor) -> str:
        g = self.model.generate(self.pixels(img), max_new_tokens=24)
        return self.proc.batch_decode(g, skip_special_tokens=True)[0]
