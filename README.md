# Typed text that holds in Krea Realtime 14B

![Left: Krea Realtime 14B as released keeps the old price. Right: with the adapters, the tag follows the typed price.](media/hero.webp)

*Typed text in the prompt only, same seed and typing, scenes the adapters never saw. Left: [Krea Realtime 14B](https://github.com/krea-ai/realtime-video)
as released keeps the old price. Right: with my adapters it follows the typing. Every frame is drawn by the model: no
overlay, no OCR at run time. Full video: [media/krea_text_prompt_only.mp4](media/krea_text_prompt_only.mp4).*

- **Problem.** In a causal, real-time video model the prompt cannot change text the model has already drawn: type a
  new price and the tag keeps the old one, because the model copies its memory of the past frames. Runway's Solaris
  write-up: "Fully real-time generated text remains an open challenge."
- **Result.** Adapters distilled from an inference-time teacher raise the share of frames where OCR finds the typed
  text from **10% to 53% from the prompt alone** (five held-out scenes, 3 seeds), with no added time per block and the
  camera still moving.
- **Findings.** A linear probe reads the digit from the hidden state at the first denoising step, while the frame is
  still noise (45%, up to 81% at later steps; chance 2%): it comes from the memory, so the memory is the lever. The one scene the adapters do not fix,
  the airport gate, is a limit of the base model: with no memory at all, Krea and Wan 2.1 14B, the model it is built
  from, draw its codes right in 23% of frames.
- **Everything is measured.** Held-out scenes, fixed typing scripts and seeds, OCR scoring, a blind VLM reader and a
  camera-motion check; every number traces to a file in [results/scores/](results/scores). Five training follow-ups
  and two run-time changes that did not beat the first trained model are reported with their numbers.

It has two parts:
1. **A trained model change (phase 1):** small adapters, trained by distillation, so that Krea follows the typed text
   from the prompt alone. No OCR, tracker or overlay at run time.
2. **The teacher:** an inference-time method that writes the new text into the model's memory for the first denoising
   steps. It is more accurate, but needs OCR and a tracker at run time. Its outputs are the adapters' training data.

## 1. The prompt alone, after training

![Same seed and typing, text in the prompt only. Left: Krea as released. Right: Krea with the adapters.](media/prompt_only_stills.jpg)

*Same seed and typing; the typed text is in the prompt only. Left: Krea as released. Right: Krea with the adapters.
Video: [media/krea_text_prompt_only.mp4](media/krea_text_prompt_only.mp4) (42 s, five scenes the adapters never saw).*

Share of frames where OCR finds the typed text, prompt only, five held-out scenes (160 frames per video, 10 typed
changes, camera moving), noise seeds 101 / 102 / 103 ([results/scores/](results/scores): `before_eval_*`,
`before2_eval_*`, `d1_eval_*`, `*_contains.json`):

| Scene | Krea as released | **Krea + adapters** | Teacher (memory write, seed 101) |
|---|---|---|---|
| Price tag | 4 / 4 / 4 (4%) | **78 / 69 / 63 (70%)** | 53% |
| Gas pump display | 31 / 18 / 21 (23%) | **93 / 87 / 100 (93%)** | 99% |
| Door sign (words) | 5 / 11 / 6 (7%) | **40 / 59 / 51 (50%)** | 99% |
| Coffee machine label | 11 / 11 / 13 (12%) | **42 / 42 / 56 (47%)** | 73% |
| Airport gate sign | 4 / 4 / 4 (4%) | 4 / 4 / 12 (7%) | 92% |
| **Mean** | **10%** | **53%** | **83%** |

- **The adapters:** rank 64 on cross-attention (q, k, v, o) in all 40 blocks and on the prompt's projection
  (`text_embedding`): 106 M parameters, under 1% of the model, merged into the weights at run time: 3.31 s per
  12-frame block, the same as Krea as released (median block time in the `_fb.json` files). Self-attention, where the model copies its memory, is left untouched.
- **Training (distillation):** the teacher (part 2) ran on 25 training scenes with random typed values and recorded, per
  block, the model's real memory, the new prompt and the teacher's output. The student sees the real memory (with the
  old text) and the new prompt, and is trained to produce the teacher's output: the only place the new text exists in
  its input is the prompt. Loss on the predicted clean latents, weighted to the text region; half the steps train the
  first denoising step, whose input is pure noise. 922 usable samples, 2000 steps, one GPU (`runner/lora_train.py`,
  configs `lora_d1`, `d1_eval_*`).
- **The camera still moves.** Median global shift between frames (phase correlation), mean over videos: 1.8 px for
  Krea as released, 2.3 px with the adapters ([results/scores/camera_motion_d1.json](results/scores/camera_motion_d1.json),
  `scripts/camera_motion.py`).
- **The airport gate fails.** Mixed letter-and-digit codes blend with the old one: "B12" for C12, "D4" for D7. Krea,
  and Wan 2.1 14B it is built from, draw these codes right in only 23% of frames even with no memory at all: see
  [Why the gate fails](#why-the-gate-fails-the-base-models-own-limit). The door
  sign sometimes misspells ("FOLL" for FULL), and on the coffee machine the last value can revert to the old word.

### What did not beat it

Five follow-ups, each one change against phase 1, same scenes, seeds and scoring (mean contains rate):

| Run | Change | Mean |
|---|---|---|
| `d1` (phase 1) | | **53%** |
| `d2` | + training data with mixed letter-and-digit codes, +1000 steps | 45% |
| `d3` | + a text-recognition loss (TrOCR on the decoded text crop, relative to the teacher's crop; `runner/ocr_loss.py`) | 48% |
| `g1` | + a glyph branch: the typed line rendered as an image, encoded by Krea's own VAE, mapped into 128 prompt tokens (`runner/glyph.py`; after GlyphControl, AnyText, Glyph-ByT5) | 50% |
| `gs1` | `g1` + adapters on self-attention | 47.5% |
| `sf1` | on-policy distillation, in the spirit of Self-Forcing (below) | 38% |

Per-scene numbers: `results/scores/{d2,d3,g1,gs1}_eval_*_contains.json`. The glyph branch is used (its tokens grow
larger than the prompt's) and changes what is drawn: on the gate it now replaces the letter but loses the digits
("GATE D6" for D7, "GATE BB" for B9). None of the prompt-side changes closed the gap to the teacher.

**On-policy distillation (`sf1`).** Phase 1's student learned from single blocks of the teacher's own rollouts, where
the memory already held the new text a block or two after a change. At inference the memory is the student's own,
often half old text and half new: exposure bias, which Self-Forcing (Huang et al. 2025) closes by training on the
model's own rollouts. Here (DAgger, Ross et al. 2011, in that spirit) the student, d1's adapters, makes every block
from its own memory with the prompt only; before each block the teacher (base Krea with the early write of section 2)
makes the same block from that memory with the same noise, unseen. The sample is the student's inputs and the
teacher's output, kept where OCR reads the line in the teacher's frames (`KreaLive.teacher_early_block`,
`save_onpolicy_sample`; configs `onpolicy_collect`, `lora_sf1`). 25 training scenes, 2 seeds, 1,000 teacher blocks:
the teacher was right on 65% of them, giving 567 samples (a block is kept when one of its latents' 4 frames all read
the line); in those, the student's own frames already read the line 65% of the time. d1 trained on phase 1's samples plus these (listed twice), 1,000 steps at lr 5e-5.

| Scene | d1 | sf1 |
|---|---|---|
| door | 50% | 44% |
| gas pump | 93% | 54% |
| price tag | 70% | 64% |
| airport gate | 7% | 4% |
| coffee machine | 47% | 22% |
| **mean** | **53%** | **38%** |

![sf1 (rows 2 and 4) against d1 (rows 1 and 3), seed 101, on frames where OCR found no text in sf1's video.](media/sf1_vs_d1_stills.jpg)

*Seed 101, frames where OCR read nothing at the line in sf1's video; d1 on the same frames above each sf1 row.*

Mostly the text is not wrong but faded. The frames where OCR finds no text at the line rise from 6% to 35% on the gas
pump and from 26% to 62% on the coffee machine, and by eye sf1 draws a smeared, ghostly price where d1 draws a crisp
one. The camera still moves (3.19 px per frame; d1 2.30; `results/scores/camera_motion_sf1.json`). My reading, not
tested: a per-block regression target on a memory that still holds the old text teaches an average of old and new.
Self-Forcing itself trains with a distribution-matching loss through whole multi-block rollouts, which needs score
networks and backpropagation through several blocks of a 14B model; that is the next step, not done here.
Per-scene numbers: `results/scores/sf1_eval_*_contains.json`.

**Run-time changes on top of d1 (no training).** Two ways to loosen the old text's hold on the memory at a typed
change, with d1's adapters merged, prompt only, same scenes, seeds and scoring:

- `N2`, `N4`: for the switch block and the next (and the first two blocks after a restart from the start image), the
  KV cache is rebuilt from the memory noised to timestep 200 or 400 and labelled with that timestep, as Krea's training
  code does with `context_noise` (`noised_context_frames`, configs `replay_N2_d1_*`, `replay_N4_d1_*`). No OCR, no tracker.
- `M`, a diagnostic: the old text's tokens hidden in each memory frame for two blocks after a change, where the tracker
  finds the text (section 2's mask with no paste and no attention bias; `live_mask_only`, configs `replay_M_d1_*`).

| Scene | d1 | N2 | N4 | M |
|---|---|---|---|---|
| door | 50% | 49% | 53% | 54% |
| gas pump | 93% | 92% | 93% | 73% |
| price tag | 70% | 72% | 75% | 50% |
| airport gate | 7% | 4% | 6% | 7% |
| coffee machine | 47% | 54% | 54% | 18% |
| **mean** | **53%** | **54%** | **56%** | **40%** |

The bar set before the run was 58% (d1 + 5 points; d1's seeds spread by up to about 20 points on a scene), with no
scene down more than 10 points. `N4` gains 3 points and loses at most 0.3 on a scene, inside the seed spread: softening the
memory did not measurably free the new text. Hiding the old text lost 20 to 29 points on three scenes. The camera
still moves (2.88, 2.72, 3.05 px per frame; `results/scores/camera_motion_p5.json`). Per-scene numbers:
`results/scores/p5_eval_*_contains.json`.

### Why the gate fails: the base model's own limit

To separate the memory from the drawing, each scene's typed values went into its scene's prompt with no start image and
no memory at all: Krea text-to-video, 4 blocks, seeds 101 and 102 (`prompts/make_t2v_codes_prompts.py`, configs
`t2v_base`, `t2v_d1`). The same test ran on the gate in Wan2.1-T2V-14B, the model Krea Realtime 14B is built from, at
Wan's own settings (50 steps, CFG 5; `runner/gen_wan.py`, config `wan_t2v_gate`). A blind vision-language reader
(Qwen3.8-27B, not told what text to expect; `runner/read_frames.py`, configs `read_t2v`, `read_wan_gate`) transcribed
every third frame. It reads angled and large text that OCR misses, and agreed with my own calls on 38 of 42 frames
checked by eye. A frame is right when the expected line is inside what it read.

| Scene | Krea, text only, no memory | Krea + adapters, text only | Wan 2.1 14B, text only | Krea + adapters, typing test (same reader) |
|---|---|---|---|---|
| door | 96% | 99% | | 74% |
| gas pump | 96% | 95% | | 98% |
| price tag | 100% | 99% | | 77% |
| airport gate | **23%** | 15% | **23%** | 11% |
| coffee machine | 63% | 61% | | 68% |

![Wan2.1-T2V-14B, the gate's codes in the prompt, no memory: one frame per code, seed 101.](media/wan_gate_no_memory.jpg)

*Wan2.1-T2V-14B, each gate code in the prompt, no memory; frame 15 of seed 101. Wanted, left to right: A10, A3, B1 /
B14, B6, B9 / C12, C2, C8 / D5, D7.*

With nothing to copy, both models draw the gate's letter right in 82% of frames and its number in 27% (Krea) and 23%
(Wan): B14 becomes B12, D7 becomes D1 or D4, C12 becomes "GATE 12", and the wrong code holds through the video. So the
gate is not a memory problem the adapters failed to solve: those digits are beyond what this model family draws from
the prompt. The teacher reaches the gate (92% by OCR) because it writes the glyphs as pixels. The adapters leave Krea's
own text-only drawing where it was (74% vs 75% mean); where the trained model still trails that level in the typing
test is the door sign and the price tag. Per-video numbers: `results/scores/reader_t2v.json`,
`results/scores/reader_wan_gate.json` (`scripts/score_reader_t2v.py`; the reader's answers are in `results/reader/`;
94 of Krea's 3024 answers did not parse and are left out).

## 2. The teacher: writing the text into the memory

![Same model, seed and typing. Left: the text in the prompt only. Right: also written into the model's memory.](media/before_after_stills.jpg)

*Same model (Krea + the same LoRA), noise seed and typing, five scenes the LoRA never saw. Left: the typed text in the
prompt only. Right: also written into the model's memory. Videos: [media/krea_text_before_after.mp4](media/krea_text_before_after.mp4)
(40 s, side by side), [media/krea_text_reel.mp4](media/krea_text_reel.mp4) (36 s).*

### Results

Share of frames where OCR finds the typed text (160 frames per scene, 10 typed changes, noise seed 101, camera moving;
[results/scores/](results/scores), `*_contains.json`):

| Scene | Prompt only, base Krea | Prompt only, + LoRA | Memory write, no LoRA | Memory write + LoRA |
|---|---|---|---|---|
| Door sign (words) | 5% | 4% | 61% | **99%** |
| Price tag | 4% | 4% | 57% | 53%* |
| Gas pump display | 31% | 4% | **100%** | 99% |
| Airport gate sign | 4% | 4% | 91% | **92%** |
| Coffee machine label | 11% | 12% | **78%** | 73% |
| **Mean** | **11%** | **5%** | **77%** | **83%** |

\*OCR often misses the small raised "$" Krea draws on the tag. Files: `before_eval_*`, `pairA_eval_*`, `ablate_eval_*`,
`fix5_eval_*` (price tag: `fix6_eval_price_tag`, the same method with the lock fix below).

- **The prompt alone does not change text already on screen** (5-11%): the old text stays (door: CLOSED in 100% of
  frames with the LoRA).
- **The memory write is the method** (77% without the LoRA). The LoRA adds 6 points on the mean, almost all on the door
  sign, where base Krea's camera also dives into the sign on this seed; on the price tag and coffee machine it is
  slightly lower.
- **Speed** (one RTX PRO 6000, per 12-frame block): 3.3 s for a plain block; a block where the text changes takes
  4.3 s plus the write (up to 1.8 s, 90th percentile); the lock adds about 0.15 s to every block. The merged LoRA costs
  nothing (3.31 vs 3.29 s).

### How it works

```mermaid
flowchart LR
    T["You type: OPEN"] --> P["Prompt: …It reads 'OPEN'…"]
    P --> CA
    T --> F["Plane: the surface's edges<br/>found once, tracked per frame"]
    F --> C["Copy of the memory with OPEN<br/>drawn on the surface's plane"]
    M["Memory: last 9 frames"] --> C
    C -- "denoising steps 1-2" --> SA
    M -- "steps 3-4, old text masked" --> SA
    subgraph B["Krea Realtime 14B, 4 denoising steps per block of 12 frames"]
        SA["Self-attention (+ LoRA)"] --> CA["Cross-attention"]
    end
    CA --> S["12 new frames"]
    S --> L["Lock: OCR reads the newest frame"]
    L -- "wrong: write again" --> C
    S -. "become the memory" .-> M
```

1. **Find the plane** (`textbench/paste_writer.py`, `PlaneWriter`). On the first frame OCR finds the text; the surface's
   own border edges (line segments near the text, with the surface's colour inside) give its plane, the text's height
   and font width. An ORB tracker follows the text, and the plane moves with it.
2. **Show the new text for the first steps only** (`runner/gen_krea.py`, `live_paste_mode: early`). Krea draws each
   block from a memory of its last frames. When the text changes, the first 2 of the 4 denoising steps run on a copy of
   the memory with the old text erased and the new text drawn on the plane; the last 2 run on the real memory, its
   key-value cache rebuilt, with the old text's tokens masked in each frame. The memory itself is not edited: the model
   draws the letters in the scene's light and perspective. After feature injection in image editing (Plug-and-Play,
   Tumanyan et al. 2023).
3. **Lock.** OCR reads every new block; if the text is wrong, the next block is written again.
4. **LoRA** (optional, +6 points): rank 16 on self-attention, 0.14% of the weights, trained on Krea's own frames to keep
   what its memory shows, merged into the weights.

### Limits

- One noise seed for these tables, scored by OCR (it misreads some fonts and the small "$").
- **Text stays where it is on screen.** On a long pan the price tag moves on and the number lags behind it, then slips
  off the tag (the videos show the stretches where it holds). Erasing the copies left on the background
  (`live_paste_strays`, tried) did not fix it.
- Krea restarts from the first frame every 13 blocks (it drifts away from the scene after ~30 blocks).
- Flat surfaces with one line of text. One model and one GPU type; not real-time on that GPU (3.3 s per 0.75 s of video).

## Earlier findings (first writer, 17 Nov)

The first version pasted the text into the memory in a plain font (it held, but looked pasted). These
findings are from that version.

### Where the digit lives inside the model

A linear probe on the hidden state at each digit's position on a calculator display. It was tested on numbers the probe
never saw; chance is 2% ([results/scores/probe_digits.json](results/scores/probe_digits.json)).

| | t = 1000 (noise) | 909 | 714 | 0 |
|---|---|---|---|---|
| block 10 | 23% | 52% | 73% | **81%** |
| block 20 | **45%** | 61% | 70% | 68% |
| block 30 | 30% | 46% | 56% | 54% |
| block 39 | 31% | 43% | 52% | 51% |

- **It's local.** The same probe on the keypad below the display reads 4–6%.
- **It's strongest in blocks 10–20**, and already present at the first denoising step, while the frame is still pure
  noise. It comes from the memory and the prompt.
- **One code is shared across positions.** A probe trained on the left three digits reads the right two at 82%.
- **Errors happen inside the model.** When Krea drew a wrong digit, the hidden state held the drawn digit (57%), not the
  typed one (25%), before decoding.

### The LoRA

- **Size:** rank 16, on self-attention's fused q/k/v and output projections in all 40 blocks: 19.7M parameters, 0.14%
  of the model.
- **Training:** on Krea's own frames. Where some frames of a block drew the number right, their display was copied onto
  the wrong frames, and the model learned to produce that. The display counts fully in the loss, the rest of the frame
  at 0.1.
- **Two rounds:** the pilot (3000 steps), then v2, trained on the pilot's own remaining mistakes (1500 steps, without the
  final denoising step, which teaches nothing).
- **Speed:** merged into the bf16 weights (98% of the update survives rounding), it costs no time: 3.45–3.65 s per
  12-frame block vs 3.75–3.86 s for base, on one RTX PRO 6000.

Calculators, typed numbers never trained on, 3 noise seeds. Share of frames right by OCR / a 7-segment reader:

| Start image | Base | v2 |
|---|---|---|
| s1 (trained on) | 56 / 61% | 86 / 94% |
| s0 (never trained on) | 52 / 60% | 87 / 93% |
| s2 (added in round 2) | 49 / 30% | 77 / 65% |

([results/scores/lora_eval*.json](results/scores))

### Letters and other surfaces

The same loop with the general writer, on five surfaces the LoRA never saw. The LoRA was trained only on calculator
digits. Share of frames right by OCR, 2 noise seeds, 10 typed values each
([results/scores/tscene_*.json](results/scores)):

| Surface | Typed | Base | v2 |
|---|---|---|---|
| Car dashboard screen | numbers | 95% | 94% |
| Bus LED route sign | numbers | 82% | 94% |
| Hanging door sign | words | 52% | **100%** |
| Taxi roof light | words | 82% | 91% |
| Sticky note | names | 100% | 100% |
| **Mean** | | **82%** | **96%** |

With the text written into memory, base Krea already keeps it on most surfaces. v2 adds on three of five and holds the
scene steadier. On the door sign, base's camera dives into the sign and the scene breaks up, while v2 keeps it in view
with every word right.

### What did not work

- **The prompt alone.** With nothing written into memory, neither base nor v2 writes the typed number (4–5% right on five
  scenes). v2 holds the old number more than base: 27–57% of frames vs 4–28%
  ([results/scores/pscene_*.json](results/scores)). The LoRA learned "keep what the memory shows", not "read the prompt".
- **A klein-styled memory** and a frame-by-frame font paste were earlier steps. The first gave natural digits that the
  model still changed; the second gave correct digits that looked pasted.

### Motion

The LoRA costs some motion. It pans when asked, but it resists zooming, and on the simplest scene it holds the frame
still ([results/scores/motion_*.json](results/scores), [mscene_*.json](results/scores)):

| Scene, camera prompt | Zoom per 13-block segment: base / v2 | Frame-to-frame change: base / v2 | Text right: base / v2 |
|---|---|---|---|
| Taxi, "slowly pushes in" | 1.06 / 1.01 | 3.0 / 2.5 | 83 / 80% |
| Sticky note, "slowly pushes in" | 1.08 / 1.00 | 4.5 / **0.4** | 62 / 100% |
| Bus, "slowly pushes in towards it" | 1.12 / 1.03 | 4.9 / 4.8 | 82 / 94% |
| Door sign, "slowly pans to the right" | sideways 12 / 99 px | 8.2 / 4.6 | 52 / 100% |

On the sticky note, v2's 100% comes with a frozen frame. The training shots were static calculator scenes with "steady
shot" prompts, and the loss held the rest of the frame close to Krea's own output; the next round needs moving-camera
examples.

## Reproduce the trained result

Inside Krea's environment (see below), with its weights in `$MODELS`. Each name is a config in `runner/configs.yaml`.

```bash
# 1. Teacher data: the memory-write method on 25 training scenes, saving (memory, prompt, teacher output) per block
python runner/gen_krea.py --live distill_collect  --models $MODELS
python runner/gen_krea.py --live distill_collect2 --models $MODELS
# 2. Train the adapters (lora_d1's arguments)
python runner/lora_train.py --data logs/live/<run1>/lora_samples logs/live/<run2>/lora_samples --models $MODELS \
  --out data/lora/d1 --steps 2000 --save 500 --sources distill --targets cross,text --rank 64 --alpha 64 --lr 1e-4 \
  --layers 0-39 --skip-last --k0-prob 0.5 --switch-repeat 3
# 3. Evaluate: prompt only, adapters merged, held-out scene, seeds 101-103 (and the other four scenes)
python runner/gen_krea.py --live d1_eval_door --models $MODELS
# 4. Score
python scripts/score_text.py --run logs/live/<run>/d1_eval_door --config d1_eval_door --out d1_eval_door_fb.json --fallback-full
python scripts/contains_rate.py d1_eval_door_fb.json
```

Training took 1.65 hours for 2000 steps on one RTX PRO 6000 (median 2.97 s per step, 79.5 GB peak; from the run's training log).

## Repository

| Path | What |
|---|---|
| `textbench/paste_writer.py` | the writer: OCR find, ORB tracking, the surface plane (`PlaneWriter`), erase and inpaint |
| `textbench/write_lcd.py`, `seg7.py` | the 7-segment writer and reader for calculator LCDs |
| `textbench/lora_targets.py` | training targets: a block's wrong frames get the display of its right frames |
| `runner/gen_krea.py` | the live loop (writers, early-steps write, lock, LoRA attach or merge, distillation sample collection, glyph rows, probe hooks) |
| `runner/lora_train.py` | the trainer: adapters on any module (`--targets self,cross,text`), distillation samples, `--glyph-hidden`, `--ocr-weight` |
| `runner/glyph.py`, `runner/ocr_loss.py` | the glyph branch and the text-recognition loss (the follow-ups that did not help) |
| `scripts/camera_motion.py` | camera motion by phase correlation |
| `runner/gen_wan.py`, `runner/read_frames.py`, `scripts/score_reader_t2v.py` | the no-memory test: Wan text-to-video, the blind reader, its scoring |
| `runner/feature_probe.py`, `scripts/probe_digits.py` | the hidden-state probe |
| `runner/live_server.py`, `live_page.html` | the live typing page |
| `runner/configs.yaml` | every run's settings (e.g. `lora_d1`, `d1_eval_door`, `replay_D_base_bus`, `fix5_eval_door`, `before_eval_door`) |
| `scripts/score_text.py`, `contains_rate.py`, `score_replay.py`, `motion_check.py` | scoring |
| `scripts/scene_reel.py`, `before_after.py` | the videos |
| `results/scores/` | the numbers in this README |
| `results/reader/` | the blind reader's answers for the no-memory test |
| `docs/` | the diagram |

The code runs inside Krea's environment: clone [krea-ai/realtime-video](https://github.com/krea-ai/realtime-video) into
`third_party/krea-realtime` and download its weights. Krea's code and weights carry their own licence (CC BY-NC-SA 4.0
for the code); this repo contains none of them. Runs used one spot RTX PRO 6000 on Google Cloud; the cloud scripts are
not included.

This repo is licensed under CC BY-NC-SA 4.0 ([LICENSE.md](LICENSE.md)), matching Krea's code. Fonts: DSEG7 Classic
(SIL Open Font License) and DejaVu Sans (DejaVu Fonts licence), in `assets/fonts`, under their own licences.
