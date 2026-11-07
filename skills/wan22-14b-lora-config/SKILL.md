---
name: wan22-14b-lora-config
description: >-
  Generate a Wan 2.2 14B LoRA training config (YAML) with Wan22-specific defaults, plus
  diagnose Wan22-specific failure modes. Use when: (1) user asks for a Wan 2.2 LoRA config,
  "train a video LoRA on Wan", "Wan22 config", (2) user picks Wan 2.2 14B as the base model
  for a video LoRA (style, motion, style+motion, I2V, or a 24GB image-mode
  fallback), (3) a Wan 2.2 run OOMs, bleeds, or its motion won't generalize.
---

# Wan 2.2 14B LoRA Config Generator

Generate a Wan22-tuned training config. Wan 2.2 14B is the dominant
open-weights video model with strong motion + reasonable visual quality
at 5s @ 16fps. This skill encodes the invariants you shouldn't have to
re-derive every time and the sub-mode-specific knobs that actually vary.

## Step 0 — IS Wan 2.2 the right base?

Before generating a Wan22 config, verify Wan22 is the right tool.

| Goal | Right base | Why |
|------|-----------|-----|
| Video LoRA — motion or style | **Wan 2.2 14B** | Strongest open-weights motion + style training |
| Image LoRA — photographic / cinematic | Klein 9B (use `flux2-klein-lora-config`) | Klein's image quality far exceeds Wan22 in image mode |
| Image LoRA — illustrated / hand-drawn | Z-Image Turbo (use `ai-toolkit-lora-config`) | Z-Image's illustrated prior |
| Video LoRA — long-form > 5s | LTX-2 (different config, not this skill) | Wan22's 81-frame max @ 16fps caps at 5s output |
| Stuck on 24GB GPU + need video | Probably need to drop to image mode | Real video training (81 frames) needs 80+GB |

If the user wants image LoRA, redirect to the Klein or Z-Image skills.
Wan22 in image mode (single-frame) is usable as a 24GB fallback but
isn't the right tool when you have an alternative.

If Wan22 is right, continue.

## Step 1 — Pick the sub-mode

| Mode | Use when | Reference |
|------|----------|-----------|
| **video-style** | Teaching Wan22 a visual aesthetic that should fire on any subject + any motion. Captions describe content, omit style. Default rank 64. | `references/video-style-config.yaml` |
| **motion-only** | Teaching Wan22 a specific motion that should fire on any subject. Captions describe subject (variable), omit motion (binds to trigger). Use **lower rank 32** (forces commitment to motion vs subject memorization). | `references/motion-only-config.yaml` |
| **style-and-motion** | One LoRA learning a recurring motion AND its visual signature on a single dataset. Inverse caption discipline from motion-only — minimal captions, trigger encodes everything. Rank 64. | `references/style-and-motion-config.yaml` |
| **i2v** | Image-to-video variant. Same dataset/captions as a video-style run, but `arch: wan22_14b_i2v` and a different model checkpoint. AI Toolkit auto-extracts first frames as conditioning input — no separate dataset needed. | `references/i2v-config.yaml` |
| **image-mode-24gb** | 24GB GPU fallback. Trains on single frames only (`num_frames: 1`). Uses uint4 quantize + ARA adapter. Useful for testing prompts/captioning before committing to a real video run on bigger hardware. | `references/image-mode-24gb-config.yaml` |

If the user has both a recurring motion AND a recurring subject style and
wants both bound to the trigger → **style-and-motion**. If they want only
the motion to bind (subject stays user-promptable) → **motion-only**.

## Step 2 — Wan22 invariants (do NOT change)

Every Wan22 config gets these. They are documented as Wan22-specific in
the existing repo configs and shouldn't drift.

```yaml
model:
  arch: "wan22_14b"          # or "wan22_14b_i2v" for I2V variant
  name_or_path: "ai-toolkit/Wan2.2-T2V-A14B-Diffusers-bf16"   # or I2V variant
  qtype: "qfloat8"           # or uint4|...ARA for 24GB
  qtype_te: "qfloat8"
  model_kwargs:
    train_high_noise: true   # Wan22 MOE: both transformers
    train_low_noise: true    # required — alternated by switch_boundary_every

train:
  noise_scheduler: "flowmatch"
  timestep_type: "linear"    # Wan22-specific — NOT "weighted" (that's Klein)
  optimizer: "adamw8bit"
  optimizer_params:
    weight_decay: 1e-4       # Wan22-specific addition vs Klein
  train_unet: true
  train_text_encoder: false  # text encoder training broken on Wan22
  gradient_checkpointing: true   # REQUIRED for video, not optional even at 95GB
  cache_text_embeddings: true    # required to fit TE out of training-loop VRAM
  switch_boundary_every: 10  # Wan22 MOE high/low-noise alternation
  dtype: bf16

datasets:
  - caption_dropout_rate: 0.0   # always 0.0 for production — see note below
  - num_frames: 81              # video mode; satisfies (n-1)%4==0
  - resolution: [512, 720]      # video buckets, 16:9. See VRAM table for exceptions.

sample:
  sampler: "flowmatch"
  width: 832
  height: 480
  num_frames: 81
  fps: 16
  guidance_scale: 3.5
  sample_steps: 25
  seed: 42
  walk_seed: true

batch_size: 1   # always — high frame count = high memory
gradient_accumulation: 1
```

Save block defaults: `dtype: float16`, `save_every: 250`,
`max_step_saves_to_keep: 6`.

### Important notes on the invariants

- **`caption_dropout_rate: 0.0`** is mandatory in production runs. With
  `cache_text_embeddings: true`, dropout is silently disabled in the
  data loader anyway (see `ai-toolkit-dataset-diagnostics` cache-and-state).
  Setting `caption_dropout_rate: 0.05` here is a no-op AND makes the YAML
  misleading. Always 0.0 for Wan22.
- **`gradient_checkpointing: true` is not optional.** Activation memory
  for 81-frame video at any rank exceeds available VRAM without it, even
  on 95GB hardware. The 24GB fallback config is the only Wan22 config
  that drops to single-frame image mode where this could be relaxed.
- **`unload_text_encoder` vs `cache_text_embeddings` are mutually
  exclusive.** Pick one. Production configs use `cache_text_embeddings:
  true`. The 24GB starter config has comments about both options.

## Step 3 — Pick the variable knobs

These vary by sub-mode AND VRAM budget. Read the table top to bottom for
your sub-mode.

### Knobs per sub-mode

| Knob | video-style | motion-only | style-and-motion | i2v | image-mode-24gb |
|------|-------------|-------------|------------------|-----|-----------------|
| `arch` | `wan22_14b` | `wan22_14b` | `wan22_14b` | `wan22_14b_i2v` | `wan22_14b` |
| `name_or_path` | `Wan2.2-T2V-A14B-Diffusers-bf16` | `Wan2.2-T2V-A14B-Diffusers-bf16` | `Wan2.2-T2V-A14B-Diffusers-bf16` | `Wan2.2-I2V-A14B-Diffusers-bf16` | `Wan2.2-T2V-A14B-Diffusers-bf16` |
| `network.linear` (= alpha) | 64 | **32** (lower!) | 64 | 64 | 32 |
| `train.steps` | 5000 | 5000 | **5500** | 5000 | 2000 |
| `train.lr` | 1e-4 | 1e-4 | 1e-4 | 1e-4 | 1e-4 |
| `num_frames` | 81 | 81 | 81 | 81 | **1** (image mode) |
| `quantize` (T) | depends on bucket — see VRAM table | true | true | depends — see VRAM table | true |
| `qtype` | qfloat8 | qfloat8 | qfloat8 | qfloat8 | **uint4 + ARA adapter** |
| `low_vram` | false | false | false | false | true |
| `resolution` | [512, 720] | [512, 720] | [512] (single bucket — 720 OOM'd at rank 64) | [512, 720] | [512, 768, 1024] |

### The motion-only rank rule (counterintuitive)

For motion-only LoRAs on monolithic-content datasets (every clip shows
the same subject doing the same motion), use **rank 32, not 64**.

Higher rank gives the LoRA capacity to memorize subject specifics — which
is exactly what you want to AVOID for a motion LoRA. Lower rank forces
the LoRA to commit to the most invariant signal across the dataset (the
motion).

A melt-motion dataset showed this: rank 32 gave the trigger encoding
just the melt-merge motion + color drift; rank 64 would have included
rock-formation subject specifics and locked the trigger to that subject.

### Anti-OOM rules (read `references/vram-and-bucket-decision.md` for full)

The OOM landscape on Wan22 is more complex than on Klein because of
batch_size=1 + 81 frames + MOE + bucket variation. Quick reference:

| VRAM | Buckets | quantize? | Notes |
|------|---------|-----------|-------|
| 95GB | [512, 720] @ rank 64, video-style | false | Default — fits |
| 95GB | [512, 720] @ rank 64, motion-only or style-and-motion | **true** | v1 OOM'd unquantized; quantize qfloat8 cuts ~50% memory |
| 95GB | [512] only @ rank 64, style-and-motion v2 | true | 720 OOM'd even quantized at this rank — drop to single bucket |
| 80GB | [512, 720] @ rank 64 | true | Always quantize at 80GB |
| 48GB | [512] @ rank 32, video | true (uint4 ARA) | Marginal; expect crashes |
| 24GB | [512, 768, 1024] @ rank 32 | true (uint4 ARA) + low_vram=true | Image mode only (`num_frames: 1`) |

## Step 4 — Trigger word + caption discipline

Same conventions as Klein:

- Always **leetspeak**, no real-word collisions. Video examples:
  `m3ltf0rm`, `m0rphst1le`.
- Captions in `.txt` files use the **literal trigger token**, NOT
  `[trigger]`. The substitution only fires in `sample.prompts`.
- `caption_dropout_rate: 0.0` always (see invariants).

For **motion-only** mode, captions describe the SUBJECT (count,
arrangement, position, surface texture, color, framing) and OMIT the
motion. Defer to **`ai-toolkit-gemini-captioner`** with the
`motion-first-frame` mode — its avoid list specifically covers motion
verbs / time-evolution words / anticipatory language.

For **style** and **style-and-motion** modes, captions describe minimal
content (count + arrangement) and omit visual style. The combined trigger
encodes everything else.

For **I2V** mode, captions are the same as the corresponding T2V mode —
no special I2V caption discipline. AI Toolkit auto-extracts first frames
as conditioning input from the same dataset.

## Step 5 — Sample matrix

Sample matrix is mode-specific. Read
`references/sample-matrix-cookbook.md` for the full recipes.

### Quick reference

| Mode | Sample matrix structure |
|------|------------------------|
| **video-style** | 4 in-distribution prompts (subject + motion that match training) + 4 out-of-distribution subjects (test if style transfers) + 2 no-trigger baselines (bleed detector). |
| **motion-only** | 3 in-distribution + 3 adjacent-OOD (similar shape language) + 3 far-OOD (dissimilar subjects — diagnostic for what the LoRA can/can't do) + 2 no-trigger baselines. |
| **style-and-motion** | Trigger-only and minimal-prompt (count + position) + 3 OOD subjects (likely overridden by trigger — diagnostic for how locked-in the visual is) + 2 no-trigger baselines. |
| **i2v** | 2 in-distribution `ctrl_img:` (first frames from training clips — should reconstruct trained motion+style) + 2 OOD `ctrl_img:` (real-world photos — does style transfer?) + 1 no-trigger ctrl_img (bleed detector). |
| **image-mode-24gb** | Generic Wan22 prompt list — useful as a smoke test, not a production diagnostic. |

The negative controls (no-trigger baselines, no-trigger ctrl_img) are
non-negotiable. Without them you can't tell if the LoRA is bleeding into
base behavior.

## Step 6 — Output the config

Write to `config/examples/train_lora_wan22_14b_<name>_<mode>.yaml`
(paths in this step are relative to the repo root). For worked examples,
see `config/examples/train_lora_wan22_14b_24gb.yaml` and
`config/examples/train_lora_wan22_14b_morph_style_i2v.yaml`.

Then output:

1. The config path
2. Trigger word and caption requirements:
   - Trigger word: `<token>`
   - Captioner: route to **ai-toolkit-gemini-captioner** with the right
     mode (motion-first-frame for motion LoRAs; style for video-style;
     filename-template if pre-labeled). If video isn't prepared yet,
     route to **video-lora-dataset-prep** first.
3. Run command:
   ```bash
   # from the ai-toolkit repo root, in the training venv
   source venv/bin/activate
   python run.py config/examples/train_lora_wan22_14b_<name>_<mode>.yaml
   ```
4. **What to watch during training:**
   - Motion LoRAs often peak around 60-80% through the run (not at the
     final step). For 5000 steps, check 3000-4000 saves.
   - Style+motion LoRAs lock in the visual signature around step
     3500-4500. Earlier checkpoints are motion-only.
   - The 250-step save cadence is for this reason — pick checkpoints
     manually based on samples, not the final step.

## Wan22-specific failure modes

Read `references/failure-mode-diagnosis.md` for the full decision tree.
Quick reference:

### "OOM at first batch — 95GB VRAM, video-style or motion config"

**Root cause:** unquantized at 720 buckets exceeds memory. `gradient_checkpointing`
is on, but transformer + activations at 720 res still don't fit.

**Fix:** `quantize: true` with `qtype: qfloat8`. Cuts transformer memory
~50% with negligible quality cost for LoRA training. The melt-motion v1
config OOM'd unquantized; v2 fixed it with quantize.

### "OOM at first batch — even with quantize:true at rank 64"

**Root cause:** at higher ranks, even quantized 720 buckets can OOM.

**Fix:** drop to single bucket `resolution: [512]`. The melt-motion
style-and-motion v2 hit this — bumped rank from 32 → 64 for combined
style+motion, and the 720 bucket OOM'd. Single-512 bucket trains everything
at lower res but fits.

### "Motion LoRA generalizes weakly to dissimilar subjects"

**Root cause:** monolithic-content dataset. If every clip shows the same
SUBJECT doing the same MOTION, the LoRA learns motion-on-that-subject,
not motion-as-abstract-pattern.

**Fix:** this is a data variety limit, not a hyperparameter limit. To
get strong generalization, you need clips of the motion applied to
multiple subjects. Adding clips of dissimilar subjects with the same
motion is the only fix. Don't blame rank or lr.

(For a monolithic-content dataset, this is sometimes the desired
behavior — "the LoRA does this exact motion on this exact subject family.")

### "Training fails at first batch with shape mismatch"

**Root cause:** `(num_frames - 1) % 4 == 0` violation. Wan22 has a
4-frame VAE temporal stride.

**Fix:** valid values are `5, 9, 13, ..., 77, 81, 85, ...`. The default
is 81 (5s @ 16fps). 80 is invalid. See `ai-toolkit-dataset-diagnostics`
§9 for the full diagnosis.

### "I2V config crashes with conditioning shape error"

**Root cause:** `arch:` and `name_or_path:` mismatch. T2V arch with I2V
checkpoint (or vice versa) produces shape errors in the conditioning
path.

**Fix:** verify both:
```yaml
model:
  arch: "wan22_14b_i2v"
  name_or_path: "ai-toolkit/Wan2.2-I2V-A14B-Diffusers-bf16"
```

Both must match. See the I2V config template.

### "uint4 quantize fails to load — 24GB config"

**Root cause:** the uint4 path requires the Accuracy Recovery Adapter
(ARA) to be downloaded. AI Toolkit pulls it automatically if you specify:
```yaml
qtype: "uint4|ostris/accuracy_recovery_adapters/wan22_14b_t2i_torchao_uint4.safetensors"
```

If this ARA path is broken or HuggingFace is unreachable, training fails
at model load.

**Fix:** check HF_TOKEN is set, network is up, and the ARA path string
is exactly correct (it includes a pipe `|`, the model name, and the
`.safetensors` extension).

## Common mistakes

- **Don't use `timestep_type: weighted`** — that's Klein's. Wan22 is
  `linear`.
- **Don't omit `weight_decay: 1e-4`** — Wan22 configs include it; Klein
  configs don't. Different optimizer recipe.
- **Don't set `gradient_checkpointing: false`** for video. Required even
  at 95GB.
- **Don't set `cache_text_embeddings: false`** for video — text encoder
  in VRAM during loop is too expensive.
- **Don't enable both `unload_text_encoder` and `cache_text_embeddings`**.
  They're mutually exclusive (24GB starter config has comments to this
  effect).
- **Don't use `caption_dropout_rate: 0.05`** — silently disabled by
  `cache_text_embeddings: true`, makes YAML misleading.
- **Don't write `[trigger]` in caption files.** Use the literal token.
- **Don't pick rank 64 for motion-only** on monolithic-content data.
  Rank 32 is intentional — forces commitment to motion vs subject
  memorization.
- **Don't pick the final-step checkpoint by default.** Motion peaks
  around step 3000-4000 for a 5000-step run; combined style+motion
  around 3500-4500 for a 5500-step run.
- **Don't expect motion LoRAs to generalize to far-OOD subjects** —
  that's a data variety limit. Don't blame the LoRA hyperparameters.

## When NOT to use this skill

- User has image data, not video → use `flux2-klein-lora-config` or
  `ai-toolkit-lora-config` for the right base model.
- User wants long-form video > 5s → Wan22 caps at 81 frames @ 16fps.
  LTX-2 supports longer; needs a different config (not yet covered by
  a skill).
- User hasn't prepped video data yet → route to
  `video-lora-dataset-prep` first; come back here for the config.
- User hasn't captioned yet → route to
  `ai-toolkit-gemini-captioner` first.
- User has a Wan22 config that's training, just diagnosing a problem →
  start with `ai-toolkit-dataset-diagnostics` for generic dataset
  failures, then come back here for Wan22-specific diagnoses.

## Reference files

- `references/video-style-config.yaml` — morph-style T2V pattern (rank 64,
  encoded full visual signature, 5000 steps)
- `references/motion-only-config.yaml` — melt-motion v1 pattern (rank 32,
  motion-only via caption omission)
- `references/style-and-motion-config.yaml` — melt-motion v2 pattern (rank
  64, combined; uses single [512] bucket due to OOM at 720)
- `references/i2v-config.yaml` — morph-style I2V pattern (`arch: wan22_14b_i2v`,
  ctrl_img sample matrix)
- `references/image-mode-24gb-config.yaml` — single-frame fallback for
  24GB GPUs (uint4 ARA + low_vram + image-mode buckets)
- `references/vram-and-bucket-decision.md` — anti-OOM decision tree by
  VRAM × bucket × rank × sub-mode
- `references/sample-matrix-cookbook.md` — sample.prompts patterns per
  mode with negative controls
- `references/failure-mode-diagnosis.md` — Wan22-specific failure
  diagnoses (complementing `ai-toolkit-dataset-diagnostics`)
