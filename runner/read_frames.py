"""A blind reader for the no-memory test: a vision-language model (Qwen3.8-27B through vLLM) transcribes every third
frame of each text-only video, full frame, without being told what text to expect. Code scores the answers later
(scripts/score_reader_t2v.py). vLLM settings: bfloat16, enforce_eager, thinking off, temperature 0.
Writes data/judge/<answers> (one JSON line per frame: config, video, frame, answer).
Usage: python runner/read_frames.py --config read_t2v --models $MODELS [--dry-run]
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import time
from pathlib import Path

import av
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/judge"
SYSTEM = "You transcribe text in images. Report only what is visible, exactly as written."
READ = ("List every piece of text you can read in this image, exactly as written, character by character "
        "(keep capitals, digits, spaces and symbols). Do not correct spelling and do not guess words: write ? for a "
        "character you cannot read. Answer only with JSON: {\"texts\": [\"...\"]}")


def block_start(b: int) -> int:
    return 0 if b == 0 else 6 + 12 * (b - 1)


def frames_at(path: Path, wanted: set[int]) -> dict[int, Image.Image]:
    out = {}
    with av.open(str(path)) as c:
        for i, f in enumerate(c.decode(video=0)):
            if i in wanted:
                out[i] = f.to_image()
            if i >= max(wanted):
                break
    return out


def uri(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "runner/configs.yaml").read_text())[a.config]
    jobs = []
    want = set(range(0, block_start(int(cfg["blocks"])), 3))  # every 3rd frame from 0, as score_text's stride
    for name in cfg["evaluate"]:
        for v in sorted((ROOT / "data/videos" / name).glob("*.mp4"))[:1 if a.dry_run else None]:
            for i, im in sorted(frames_at(v, want).items()):
                jobs.append(({"config": name, "video": v.stem, "frame": i}, im))
    convs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": uri(im)}}, {"type": "text", "text": READ}]}] for _, im in jobs]
    print(f"{len(jobs)} frames", flush=True)
    if a.dry_run:
        print(json.dumps(convs[0][1]["content"][1]), jobs[0][0])
        return
    from vllm import LLM, SamplingParams
    t = time.perf_counter()
    llm = LLM(model=str(a.models / "Qwen/Qwen3.8-27B"), dtype="bfloat16", max_model_len=16384,
              gpu_memory_utilization=0.9, limit_mm_per_prompt={"image": 1}, enforce_eager=True)
    print(f"reader loaded in {time.perf_counter() - t:.0f} s", flush=True)
    t = time.perf_counter()
    outs = llm.chat(convs, sampling_params=SamplingParams(temperature=0.0, max_tokens=256), use_tqdm=False,
                    chat_template_kwargs={"enable_thinking": False})
    total = time.perf_counter() - t
    OUT.mkdir(parents=True, exist_ok=True)
    answers = OUT / cfg["answers"]
    with open(answers, "w") as f:
        for (job, _), o in zip(jobs, outs):
            f.write(json.dumps({**job, "answer": o.outputs[0].text}) + "\n")
    (OUT / cfg["answers"].replace("answers", "timing").replace(".jsonl", ".json")).write_text(
        json.dumps({"frames": len(jobs), "seconds": total}))
    print(f"{len(jobs)} answers in {total:.0f} s", flush=True)


if __name__ == "__main__":
    main()
