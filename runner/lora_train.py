"""The LoRA pilot's trainer (research/plans/LORA_PILOT.md, stage 2; Elad: "Yes", 16 Nov 2026), on the GPU VM in Krea's
environment. Krea's transformer stays frozen in bf16; low-rank adapters are added to the self-attention projections
(fused q/k/v and output) of chosen blocks (the feature probe, data/scores/probe_digits.json, read the digit best in
blocks 10-20).

Data: the samples runner/gen_krea.py live_collect saved (logs/live/<launch>/lora_samples/*.pt): for each block, the
KV-cache rebuild's input (context latents), the 4 denoising calls' inputs and timesteps, Krea's output latents and the
corrected target (textbench/lora_targets.py), with loss weights per latent cell (LCD 1, elsewhere 0.1, an unverified
LCD 0); prompts_*.pt hold the prompts' embeddings.

A step (as Krea's own Self-Forcing training, which back-propagates through one random denoising step per block, but
with a regression loss instead of DMD and no teacher): rebuild the KV cache from the sample's context without
gradients; pick one of the 4 denoising calls at random; run it with gradients from its stored input (the base model's
trajectory: off-policy, the pilot's simplification); loss = weighted squared error of Krea's x0 prediction against the
target. AdamW on the adapters only; gradient checkpointing through the blocks (Krea's own path for training). The KV
cache's writes during a denoising call land in the same slot on every call (causal_model.py), so the checkpoint's
recompute sees the same cache.

Writes <out>/lora_<step>.pt (adapter weights + settings) every --save steps and <out>/train_log.jsonl.
Usage: python runner/lora_train.py --data logs/live/<launch>/lora_samples --models /opt/models --out data/lora/pilot
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT  # noqa: E402

KREA = ROOT / "third_party/krea-realtime"


class LoRALinear:
    """Wraps an nn.Linear: y = W x + b + scale * B(A x). A: normal with std 1/r, B = 0, so training starts from Krea."""

    @staticmethod
    def wrap(linear, rank: int, alpha: float):
        import torch
        import torch.nn as nn

        class Wrapped(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.base = linear
                dev = linear.weight.device
                self.A = nn.Parameter(torch.randn(rank, linear.in_features, device=dev, dtype=torch.float32) / rank)
                self.B = nn.Parameter(torch.zeros(linear.out_features, rank, device=dev, dtype=torch.float32))
                self.scale = alpha / rank

            def forward(self, x):
                y = self.base(x)
                return y + (x.float() @ self.A.t() @ self.B.t() * self.scale).to(y.dtype)

        return Wrapped()


TARGETS = {  # LIVE.md 21 Nov (phase 1, research/distill/PLAN_phase1.md): where adapters can go
    "self": lambda i: [f"blocks.{i}.self_attn.to_qkv", f"blocks.{i}.self_attn.o"],
    "cross": lambda i: [f"blocks.{i}.cross_attn.{n}" for n in ("q", "k", "v", "o")],
}
TEXT_PATHS = ["text_embedding.0", "text_embedding.2"]  # the prompt's projection into the model (all 40 blocks read it)


def adapter_paths(layers: list[int], targets: list[str]) -> list[str]:
    out = [p for t in targets if t in TARGETS for i in layers for p in TARGETS[t](i)]
    return out + (TEXT_PATHS if "text" in targets else [])


def _parent(model, path: str):
    """(parent module, attribute name) of a dotted path ("blocks.3.cross_attn.k", "text_embedding.0")."""
    *head, name = path.split(".")
    m = model
    for part in head:
        m = getattr(m, part)
    return m, name


def add_lora(model, layers: list[int], rank: int, alpha: float, targets: list[str] | None = None) -> list:
    params = []
    targets = targets or ["self"]
    if "self" in targets:
        for i in layers:
            assert model.blocks[i].self_attn.fused_projections, \
                "Krea's loader fuses q/k/v (release_server.py); the adapters go on to_qkv"
    for path in adapter_paths(layers, targets):
        parent, name = _parent(model, path)
        w = LoRALinear.wrap(getattr(parent, name), rank, alpha)
        setattr(parent, name, w)
        params += [w.A, w.B]
    return params


def lora_state(model, layers: list[int], targets: list[str] | None = None) -> dict:
    out = {}
    for path in adapter_paths(layers, targets or ["self"]):
        parent, name = _parent(model, path)
        m = getattr(parent, name)
        out[f"{path}.A"] = m.A.detach().cpu()
        out[f"{path}.B"] = m.B.detach().cpu()
    return out


def attach_lora(model, state: dict, scale: float) -> int:
    """code-lora-r1 should-fix 2: evaluation runs the adapters as trained (fp32, beside the bf16 weights) instead of
    merging them (bf16 rounding lost most of a small update); detach_lora puts the original modules back exactly."""
    import torch
    n = 0
    for key, a in state.items():
        if not key.endswith(".A"):
            continue
        path = key[:-2]
        parent, name = _parent(model, path)
        w = LoRALinear.wrap(getattr(parent, name), a.shape[0], 1.0)
        with torch.no_grad():
            w.A.copy_(a.to(w.A.device, torch.float32))
            w.B.copy_(state[path + ".B"].to(w.B.device, torch.float32))
        w.scale = scale
        w.requires_grad_(False)
        setattr(parent, name, w)
        n += 1
    return n


def detach_lora(model) -> int:
    n = 0
    for mod_name, mod in list(model.named_modules()):
        for name, child in list(mod.named_children()):
            if hasattr(child, "base") and hasattr(child, "A"):
                setattr(mod, name, child.base)
                n += 1
    return n


def merge_lora(model, state: dict, scale: float, keep: bool = False):
    """Add scale * B @ A into the base weights in place (inference: no extra cost), rounded to the weights' dtype once
    (W + delta in fp32, then bf16). keep: also return the original weights (CPU) for unmerge_lora and how much of the
    update survives the rounding: 1 - |bf16(W + d) - W - d| / |d| over all merged layers (1.0: all of it). With keep,
    a failure part way puts the changed layers back before raising (a half-merged model never reaches the next arm)."""
    import torch
    n, orig, res2, d2 = 0, {}, 0.0, 0.0
    grp: dict = {}  # code-glyph-self-r1 should-fix 1: the survival per group (self, cross, text), not only pooled
    try:
        with torch.no_grad():
            for key, a in state.items():
                if not key.endswith(".A"):
                    continue
                path = key[:-2]
                b = state[path + ".B"]
                parent, name = _parent(model, path)
                lin = getattr(parent, name)
                assert not hasattr(lin, "base"), "merge into plain layers (adapters attached)"
                w0 = lin.weight.float()
                d = scale * (b.float().to(w0.device) @ a.float().to(w0.device))
                if keep:
                    orig[path] = lin.weight.detach().to("cpu", copy=True)
                lin.weight.copy_((w0 + d).to(lin.weight.dtype))
                r_, d_ = float(((lin.weight.float() - w0 - d) ** 2).sum()), float((d ** 2).sum())
                res2 += r_
                d2 += d_
                g_ = "self" if ".self_attn." in path else ("cross" if ".cross_attn." in path else "text")
                gr = grp.setdefault(g_, [0.0, 0.0])
                gr[0] += r_
                gr[1] += d_
                del w0, d
                n += 1
    except Exception:
        if keep:
            unmerge_lora(model, orig)
        raise
    if not keep:
        return n
    by = {g_: round(1 - (r_ / max(d_, 1e-30)) ** 0.5, 4) for g_, (r_, d_) in sorted(grp.items())}
    return n, orig, (round(1 - (res2 / max(d2, 1e-30)) ** 0.5, 4) if len(by) < 2 else
                     f"{round(1 - (res2 / max(d2, 1e-30)) ** 0.5, 4)} (" + ", ".join(f"{k_} {v_}" for k_, v_ in by.items()) + ")")


def unmerge_lora(model, orig: dict) -> int:
    """Put back the weights merge_lora(keep=True) kept (exactly)."""
    import torch
    with torch.no_grad():
        for path, w in orig.items():
            parent, name = _parent(model, path)
            lin = getattr(parent, name)
            lin.weight.copy_(w.to(lin.weight.device))
    return len(orig)


def load_models(models: Path):
    os.environ["MODEL_FOLDER"] = str(models / "Wan-AI")
    os.environ["DO_COMPILE"] = "false"
    os.chdir(KREA)
    sys.path.insert(0, str(KREA))
    from wan.modules.causal_model import CausalWanModel
    CausalWanModel.from_pretrained = classmethod(lambda cls, path, **kw: cls.from_config(cls.load_config(path), **kw))
    from gen_krea import prepare_t5
    prepare_t5(models)
    from release_server import load_all, load_merge_config
    config = load_merge_config("configs/self_forcing_server_14b.yaml")
    config.checkpoint_path = str(models / "krea/krea-realtime-video-14b.safetensors")
    return load_all(config), config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, nargs="+", required=True, help="folders of lora_samples")
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layers", default="0-39", help="blocks with adapters, e.g. 0-39 or 5-25")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--save", type=int, default=500)
    ap.add_argument("--hold-out", default="", help="comma-separated numbers whose samples are never trained on")
    ap.add_argument("--max-minutes", type=float, default=240.0, help="stop (and save) after this long")
    ap.add_argument("--sources", default="krea", help="repair sources to train on (Elad, 16 Nov: Krea-sourced only)")
    # LIVE.md 16 Nov (v2): the last denoising call (t=0) maps its already clean input to ~itself (grad ~0 in the pilot's
    # log): a quarter of the steps taught nothing; --skip-last trains only the calls before it
    ap.add_argument("--skip-last", action="store_true", help="never pick the last denoising call (t=0)")
    # LIVE.md 17 Nov (v2 audit): on s2's small display the 7-segment reader took a 9 for a 3 or 5 in a few copy
    # sources (79798 for 79738, 48996 for 48936), all where OCR of the source disagreed: drop those blocks
    ap.add_argument("--source-ocr-agree", default="",
                    help="per --data folder, 1 to skip Krea-sourced samples whose copy source OCR reads as another "
                         "number (e.g. 0,1: code-v2-r2, round 1 is s1 only, where the reader is reliable)")
    ap.add_argument("--repeat", default="", help="per --data folder, how often its samples are listed (e.g. 1,2): "
                                                 "code-v2-r1 nit 3, the on-policy round's samples drawn more often")
    ap.add_argument("--init", type=Path, default=None,
                    help="start the adapters from this checkpoint (another run's), when --out has none of its own")
    ap.add_argument("--targets", default="self", help="adapters on: self (self-attention, as v1-v4), cross "
                    "(cross-attention q/k/v/o), text (the prompt's projection); comma-separated (LIVE.md 21 Nov, phase 1)")
    ap.add_argument("--k0-prob", type=float, default=None, help="pick the first denoising call (pure noise in: on-policy) "
                    "with this probability, else one of the others; default: all calls alike")
    ap.add_argument("--switch-repeat", type=int, default=1, help="list samples whose block is a text change "
                    "(info['switch']) this many times")
    ap.add_argument("--ocr-weight", type=float, default=0.0, help="weight of the text-recognition loss (runner/ocr_loss.py; "
                    "LIVE.md 21 Nov, phase 2b); 0: off")
    ap.add_argument("--ocr-model", default="microsoft/trocr-base-printed", help="the recogniser (transformers)")
    ap.add_argument("--ocr-dump", type=int, default=250, help="every this many steps save the decoded text crop and its reading")
    ap.add_argument("--ocr-max-ref", type=float, default=1.0, help="skip the OCR term when the teacher's own crop reads "
                    "worse than this cross-entropy")
    ap.add_argument("--max-gpu-gb", type=float, default=0.0, help="stop (and save) when a step's peak GPU memory passes this")
    ap.add_argument("--glyph-hidden", type=int, default=0, help="train a glyph branch (runner/glyph.py) with this hidden "
                    "width beside the adapters (LIVE.md 23 Nov, phase 3); 0: off")
    a = ap.parse_args()
    targets = [t for t in a.targets.split(",") if t]
    assert targets and set(targets) <= {"self", "cross", "text"}, f"--targets: {a.targets}"
    a.data = [d.resolve() for d in a.data]
    a.out = a.out.resolve()
    a.init = a.init.resolve() if a.init else None  # code-v2-r1 blocker: load_models() changes directory
    a.out.mkdir(parents=True, exist_ok=True)
    lo, hi = (int(x) for x in a.layers.split("-"))
    layers = list(range(lo, hi + 1))
    held = set(x for x in a.hold_out.split(",") if x)

    reps = [int(x) for x in a.repeat.split(",")] if a.repeat else [1] * len(a.data)
    assert len(reps) == len(a.data) and min(reps) >= 1, "--repeat: one count >= 1 per --data folder"
    agree = [x == "1" for x in a.source_ocr_agree.split(",")] if a.source_ocr_agree else [False] * len(a.data)
    assert len(agree) == len(a.data), "--source-ocr-agree: one 0/1 per --data folder"
    files, prompts, rep_of, agree_of = [], {}, {}, {}
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # before CUDA starts
    import torch
    for d, r, ag in zip(a.data, reps, agree):
        for f in sorted(d.glob("*.pt")):
            files.append(f)
            rep_of[f], agree_of[f] = r, ag
        for p in d.glob("prompts_*.pt"):
            prompts.update(torch.load(p))
    files = [f for f in files if not f.name.startswith("prompts_")]
    samples, n_ocr_drop = [], 0
    for f in files:
        s = torch.load(f)
        if s["shown"] in held or s["prompt"] not in prompts or not bool((s["weight"] >= 1).any()):
            continue  # no verified display cell: nothing for the display to learn
        if s["info"].get("source") not in a.sources.split(","):
            continue
        so = s["info"].get("source_ocr")
        if agree_of[f] and so is not None and so != "".join(ch for ch in s["shown"] if ch.isdigit()):
            n_ocr_drop += 1
            continue
        samples += [f] * rep_of[f] * (a.switch_repeat if s["info"].get("switch") else 1)
    print(f"{len(set(samples))} samples, {len(samples)} listed with --repeat {reps}, {n_ocr_drop} dropped by --source-ocr-agree ({len(files)} files, {len(prompts)} prompts, held out {sorted(held)})", flush=True)
    if not samples:
        sys.exit("no samples")

    ocr = None
    if a.ocr_weight > 0:  # code-distill-r4 should-fix 5: before the 14B model, so a failed download costs a minute
        sys.path.insert(0, str(KREA))  # ocr_loss imports demo_utils (Krea's decoder caches)
        from ocr_loss import OcrLoss
        ocr = OcrLoss(a.ocr_model, torch.device("cuda"))
        (a.out / "ocr_dump").mkdir(exist_ok=True)
        print(f"text-recognition loss: {a.ocr_model}, weight {a.ocr_weight}", flush=True)
    models, config = load_models(a.models)
    # stage 1's smoke test (textbench-run-20261116-1313): release_server.py turns autograd off for the whole process
    # at import (torch.set_grad_enabled(False), its line 2), so the loss had no graph; on again here (the KV-cache
    # rebuild below runs under no_grad explicitly)
    torch.set_grad_enabled(True)
    pipe, tr = models.pipeline, models.transformer
    model = tr.model
    try:  # the prompts' embeddings are saved; Krea's text encoder (~11 GB) leaves the GPU
        models.text_encoder.to("cpu")
    except Exception as ex:
        print("text encoder stays:", ex, flush=True)
    torch.cuda.empty_cache()
    params = add_lora(model, layers, a.rank, a.alpha, targets)
    # code-glyph-self-r1 should-fix 1: each adapter group's gradient (before clipping) and B norm in the log
    groups = {t: [getattr(*_parent(model, p_)) for p_ in adapter_paths(layers, [t])] for t in targets}
    branch = None
    if a.glyph_hidden > 0:  # LIVE.md 23 Nov (phase 3): the glyph branch, its last layer zero (step 0 = no branch)
        from glyph import GlyphBranch
        branch = GlyphBranch(hidden=a.glyph_hidden).to(torch.device("cuda"))
        branch.bind(models.vae_encoder, model.patch_embedding)
        params = params + list(branch.parameters())
    model.gradient_checkpointing = True
    first = 1
    done_ck = sorted(a.out.glob("lora_[0-9]*.pt"))
    src = done_ck[-1] if done_ck else a.init
    if src is not None:  # resume the adapters (not the optimizer state) from the latest checkpoint, or --init
        ck = torch.load(src, map_location="cpu")
        assert ck["settings"]["rank"] == a.rank and ck["scale"] == a.alpha / a.rank, "--init: other rank or alpha"
        assert ck["settings"].get("targets", ["self"]) == targets, "--init: adapters on other modules"
        for path in adapter_paths(layers, targets):
            parent, name = _parent(model, path)
            m = getattr(parent, name)
            m.A.data.copy_(ck["state"][f"{path}.A"].to(m.A.device))
            m.B.data.copy_(ck["state"][f"{path}.B"].to(m.B.device))
        if branch is not None and ck.get("glyph") is not None:
            branch.load_state_dict(ck["glyph"])
        first = ck["step"] + 1 if done_ck else 1  # --init: this run's own step count starts at 1
        print(f"resumed from {src}", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    n_par = sum(p.numel() for p in params)
    print(f"adapters ({','.join(targets)}) on blocks {lo}-{hi}: {n_par / 1e6:.1f} M parameters", flush=True)
    dev = torch.device("cuda")
    settings = {"layers": layers, "targets": targets, "k0_prob": a.k0_prob, "switch_repeat": a.switch_repeat, "ocr_weight": a.ocr_weight, "ocr_max_ref": a.ocr_max_ref, "glyph_hidden": a.glyph_hidden, "ocr_model": a.ocr_model if a.ocr_weight > 0 else None, "rank": a.rank, "alpha": a.alpha, "lr": a.lr, "held_out": sorted(held),
                "samples": len(set(samples)), "listed": len(samples), "repeat": reps, "source_ocr_agree": agree, "ocr_dropped": n_ocr_drop, "skip_last": a.skip_last, "init": str(a.init) if a.init else None}
    (a.out / "settings.json").write_text(json.dumps(settings, indent=1))
    log = (a.out / "train_log.jsonl").open("a")
    t_start = time.time()
    rng = random.Random(first)
    n_bad = 0
    ocr_ref: dict = {}

    def stop_run(step: int, why: str) -> None:
        """code-distill-r4 should-fix 3/4: an abnormal stop saves the adapters as lora_stopped_<step>.pt (never
        last.pt, so the chained evaluation does not take a partial run for a finished one) and exits non-zero."""
        ck = {"state": lora_state(model, layers, targets), "settings": settings, "step": step,
              "scale": a.alpha / a.rank, "stopped": why, "glyph": branch.state_dict() if branch is not None else None}
        torch.save(ck, a.out / f"lora_stopped_{step:05d}.pt")
        print(f"step {step}: STOPPED ({why}); saved lora_stopped_{step:05d}.pt", flush=True)
        sys.exit(3)

    for step in range(first, a.steps + 1):
        f = rng.choice(samples)
        torch.cuda.reset_peak_memory_stats()  # gpu_gb: this step's peak (code-lora-r2 r3 nit 2)
        s = torch.load(f)
        emb = prompts[s["prompt"]].to(dev, torch.bfloat16)
        g_info: dict = {}
        if branch is not None:  # the line's glyph rows in the prompt's last rows (with gradients to the branch); the
            emb = branch.insert(emb, s["prompt"])  # KV rebuild below sees them too, as at inference
            with torch.no_grad():  # code-glyph-r1 should-fix 1: are the rows used (their size vs the prompt's)
                from glyph import N_ROWS
                g_rows, p_rows = emb[0, -N_ROWS:].float(), emb[0, :-N_ROWS].float()
                p_rows = p_rows[p_rows.abs().sum(-1) > 0]
                g_info["glyph_rms"] = float(g_rows.pow(2).mean().sqrt())
                g_info["prompt_rms"] = float(p_rows.pow(2).mean().sqrt()) if len(p_rows) else 0.0
        cond = {"prompt_embeds": emb}
        ctx = s["ctx"]
        t0 = time.perf_counter()
        with torch.no_grad():
            # textbench-run-20261116-1544: out of memory at step 2. Krea re-initialises its caches by zeroing them in
            # place (pipeline/causal_inference.py), but after a step the KV cache holds that step's autograd history
            # (the denoising call's writes with grad), so step 2 kept step 1's graph alive. Fresh caches every step.
            pipe.kv_cache1, pipe.crossattn_cache = None, None
            pipe._initialize_kv_cache(batch_size=1, dtype=torch.bfloat16, device=dev)
            pipe._initialize_crossattn_cache(batch_size=1, dtype=torch.bfloat16, device=dev)
            x_ctx = ctx["x"].to(dev)
            model.block_mask = model._prepare_blockwise_causal_attn_mask(
                device=str(dev), num_frames=x_ctx.shape[1], frame_seqlen=pipe.frame_seq_length,
                num_frame_per_block=pipe.num_frame_per_block, local_attn_size=-1)
            tr(noisy_image_or_video=x_ctx, conditional_dict=cond, timestep=ctx["t"].to(dev),
               kv_cache=pipe.kv_cache1, crossattn_cache=pipe.crossattn_cache, current_start=ctx["start"])
            model.block_mask = None
        n_k = len(s["steps"]) - 1 if a.skip_last else len(s["steps"])
        if a.k0_prob is not None and n_k > 1:
            k = 0 if rng.random() < a.k0_prob else rng.randrange(1, n_k)
        else:
            k = rng.randrange(n_k)
        call = s["steps"][k]
        if "cross" in targets or "text" in targets or branch is not None:
            # A guard (code-distill-r1 should-know 1): Krea caches the prompt's cross-attention keys/values
            # (wan/modules/model.py WanT2VCrossAttention); in this checkpointed training path the blocks do not get the
            # cache (causal_model.py), so k/v are recomputed with gradients anyway. Reset so a cached k/v can never skip
            # the adapters on k/v and the text projection.
            for c in pipe.crossattn_cache:
                c["is_init"] = False
        gx: dict = {}
        try:  # code-distill-r4 should-fix 3: an out-of-memory step saves a "stopped" checkpoint and ends the run
            _, x0 = tr(noisy_image_or_video=call["x"].to(dev), conditional_dict=cond, timestep=call["t"].to(dev),
                       kv_cache=pipe.kv_cache1, crossattn_cache=pipe.crossattn_cache, current_start=call["start"])
            target = s["target"].to(dev).float()
            w = s["weight"].to(dev)[None, :, None]  # [1, latents, 1, 60, 104]
            err = (x0.float() - target) ** 2
            loss = (w * err).sum() / (w.sum() * err.shape[2])
            mse = float(loss.detach())
            ocr_l, ocr_info = None, {}
            if ocr is not None:
                if str(f) not in ocr_ref:  # the teacher crop's reading, once per sample (LIVE.md 22 Nov, try 2); by path:
                    # names repeat across collections (code-distill-r4c)
                    ocr_ref[str(f)] = ocr.reference(models.vae_decoder, s["target"].to(dev), s["weight"].to(dev), s["prompt"])
                ocr_l, ocr_info = ocr(models.vae_decoder, x0, s["weight"].to(dev), s["prompt"], ref=ocr_ref[str(f)],
                                      max_ref=a.ocr_max_ref)
                if ocr_l is not None:
                    loss = loss + a.ocr_weight * ocr_l
                    # code-distill-r4 should-fix 2: how hard each term pulls at x0 (the OCR term from a hook on its
                    # crop, the MSE term from its formula; no extra backward)
                    ocr.crop.register_hook(lambda g: gx.__setitem__("ocr_gx", float(g.norm())))
                    with torch.no_grad():  # code-distill-r4b point 3: inside the OCR crop, like ocr_gx
                        by0, by1, bx0, bx1 = ocr_info["box"]
                        gm = 2 * w * (x0.float() - target) / (w.sum() * err.shape[2])
                        gx["mse_gx"] = float(gm[..., by0:by1, bx0:bx1].norm())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if branch is not None:  # code-glyph-r1 should-fix 1: the branch's own gradient, before clipping
                g2 = [(p.grad.float() ** 2).sum() for p in branch.parameters() if p.grad is not None]
                g_info["glyph_gn"] = float(torch.stack(g2).sum().sqrt()) if g2 else 0.0
            if len(groups) > 1:
                with torch.no_grad():
                    for t_, mods in groups.items():
                        g2 = [(m.B.grad.float() ** 2).sum() + (m.A.grad.float() ** 2).sum() for m in mods if m.B.grad is not None and m.A.grad is not None]
                        g_info[f"{t_}_gn"] = float(torch.stack(g2).sum().sqrt()) if g2 else 0.0
                        g_info[f"{t_}_bn"] = float(torch.stack([(m.B.float() ** 2).sum() for m in mods]).sum().sqrt())
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            finite = math.isfinite(float(loss.detach())) and math.isfinite(float(gn))
            if finite:  # code-distill-r4 should-fix 4: a non-finite step is skipped, not applied
                opt.step()
            else:
                n_bad += 1
        except torch.cuda.OutOfMemoryError as ex:
            stop_run(step, f"out of memory: {ex}"[:300])
        with torch.no_grad():  # the display's error alone (what the pilot is for)
            lcd = (s["weight"] >= 1).to(dev)[None, :, None]
            lcd_err = float((err * lcd).sum() / max(1.0, float(lcd.sum()) * err.shape[2]))
        rec = {"step": step, "loss": round(float(loss.detach()), 5), "mse": round(mse, 5),
               **({"ocr": round(float(ocr_l.detach()), 4), "ocr_ce": round(ocr_info["ce"], 4),
                   "ocr_ref": round(ocr_info["ref"], 4)} if ocr_l is not None else {}),
               **({"ocr_skip": ocr_info["skip"]} if "skip" in ocr_info else {}), "lcd_err": round(lcd_err, 5), "k": k, "t": int(call["t"].flatten()[0]),
               "grad_norm": round(float(gn), 4), "s": round(time.perf_counter() - t0, 2), "file": f.name,
               **{k_: round(v_, 6) for k_, v_ in gx.items()}, **{k_: round(v_, 6) for k_, v_ in g_info.items()}, **({} if finite else {"skipped": "non-finite"}),
               "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}
        if ocr_l is not None and a.ocr_dump and step % a.ocr_dump == 0:  # what the recogniser sees, for a look by eye
            try:
                import numpy as np
                from PIL import Image
                im = ((ocr_info["img"].float().clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
                rd = ocr.read(ocr_info["img"])
                Image.fromarray(im).save(a.out / "ocr_dump" / f"step{step:05d}.jpg", quality=90)
                rec.update(ocr_read=rd, ocr_text=ocr_info["text"])
            except Exception as ex:
                rec["ocr_dump_error"] = f"{type(ex).__name__}: {ex}"[:200]
        log.write(json.dumps(rec) + "\n")
        log.flush()
        del x0, _, err, loss, target, w, lcd, ocr_l, ocr_info, gx  # nothing of this step's graph reaches the next
        if step % 25 == 0 or step == 1:
            print(rec, flush=True)
        if a.max_gpu_gb > 0 and torch.cuda.max_memory_allocated() / 1e9 > a.max_gpu_gb:
            stop_run(step, f"peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB > --max-gpu-gb {a.max_gpu_gb}")
        if n_bad > 20:
            stop_run(step, f"{n_bad} non-finite steps")
        done = step == a.steps or (time.time() - t_start) / 60 > a.max_minutes
        if step % a.save == 0 or done:
            ck = {"state": lora_state(model, layers, targets), "settings": settings, "step": step, "scale": a.alpha / a.rank,
                  "glyph": branch.state_dict() if branch is not None else None}
            torch.save(ck, a.out / f"lora_{step:05d}.pt")
            torch.save(ck, a.out / "last.pt")  # the evaluation replay's live_lora (runner/configs.yaml)
            print(f"saved lora_{step:05d}.pt", flush=True)
        if done:
            break
    if not all(math.isfinite(float(p.detach().abs().sum())) for p in params):
        sys.exit("non-finite adapter weights")


if __name__ == "__main__":
    main()
