"""Text-to-video with Wan2.1-T2V-14B, the model Krea Realtime 14B is built from, through diffusers' WanPipeline and the
official Wan-AI/Wan2.1-T2V-14B-Diffusers weights. Settings are Wan's own text-to-video defaults (50 UniPC steps, CFG 5,
shift 5, Wan's negative prompt); the VAE runs in fp32 as the diffusers docs recommend. Resumable.
Usage: python runner/gen_wan.py --config wan_t2v_gate --models $MODELS [--preflight] [--out data/videos]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import diffusers
import numpy as np
import torch
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, jobs, load_config, log_timing, video_path, write_mp4  # noqa: E402

# Wan's default negative prompt (wan/configs/shared_config.py, sample_neg_prompt).
NEGATIVE = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，"
            "多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "data/videos")
    args = ap.parse_args()
    cfg = load_config(args.config)
    assert cfg["backend"] == "wan", args.config
    out = args.out / args.config
    out.mkdir(parents=True, exist_ok=True)
    todo = [(p, s) for p, s in jobs(cfg, args.preflight) if not video_path(out, p["id"], s).exists()]
    print(f"{args.config}: {len(todo)} videos to make", flush=True)
    if not todo:
        return

    repo = args.models / "Wan-AI/Wan2.1-T2V-14B-Diffusers"
    t = time.perf_counter()
    vae = AutoencoderKLWan.from_pretrained(repo, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(repo, vae=vae, torch_dtype=torch.bfloat16)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=cfg["flow_shift"])
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    print(f"models loaded in {time.perf_counter() - t:.0f} s", flush=True)
    (out / "env.json").write_text(json.dumps({
        "config": args.config, "cfg": cfg, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "diffusers": diffusers.__version__, "scheduler": dict(pipe.scheduler.config)}, indent=1, default=str))

    for p, seed in todo:
        steps: list[float] = []

        def on_step(_pipe, _i, _t, kw):
            torch.cuda.synchronize()
            steps.append(time.perf_counter())
            return kw

        torch.cuda.synchronize()
        t = time.perf_counter()
        frames = pipe(prompt=p["prompt"], negative_prompt=NEGATIVE, height=480, width=832, num_frames=cfg["frames"],
                      guidance_scale=cfg["guidance"], num_inference_steps=cfg["steps"],
                      generator=torch.Generator("cuda").manual_seed(seed), output_type="np",
                      callback_on_step_end=on_step).frames[0]
        torch.cuda.synchronize()
        total = time.perf_counter() - t
        frames = (np.clip(frames, 0, 1) * 255).round().astype(np.uint8)
        path = video_path(out, p["id"], seed)
        write_mp4(frames, path)
        step_s = np.diff(steps)  # step 1 includes text encoding and first-call kernel selection, so it is left out
        log_timing(out, {"video": path.name, "prompt_id": p["id"], "seed": seed, "frames": len(frames),
                         "total_s": total, "fps": len(frames) / total, "median_step_s": float(np.median(step_s)),
                         "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9})
        print(f"{path.name}: {len(frames)} frames in {total:.0f} s (median step {np.median(step_s):.1f} s)", flush=True)


if __name__ == "__main__":
    main()
