---
name: flux2-klein-lora-config
description: >-
  Generate a FLUX.2 Klein 9B LoRA training config (YAML) with Klein-specific defaults, plus
  diagnose Klein-specific failure modes. Use when: (1) user asks for a Klein LoRA config,
  "train a LoRA on Klein", "Flux 2 Klein config", (2) a Klein run shows style bleed, weak
  style commitment, edit-only behavior, or mode collapse.
---

# FLUX.2 Klein 9B LoRA Config Generator

Generate a Klein-tuned training config. Klein is FLUX.2's distilled-friendly
9B sibling — strong photographic prior, native t2i + edit unified, runs at
1024 with 95GB headroom unquantized. This skill encodes the invariants you
shouldn't have to re-derive every time and the sub-mode-specific knobs that
actually vary per dataset.

## Step 0 — IS Klein the right base?

Before generating a Klein config, verify Klein is actually the right tool.
Klein's strong photographic prior is an asset for some styles and a liability
for others.

| Style direction | Right base | Why |
|----------------|-----------|-----|
| Photographic / cinematic / realistic with stylistic touches | **Klein** | Klein's prior amplifies the LoRA |
| Chemistry-heavy textural (darkroom chemistry prints, photogram, etc.) | **Klein, stubborn-style mode** | At the edge of what Klein bends to — needs rank 128, lr 2e-4, EMA off |
| Hand-drawn / illustrated / crayon / stylized child-like | **Z-Image Turbo or Z-Image Base** — NOT Klein | Klein's photographic prior actively fights hand-drawn, requires rank 192+ to even approach what Z-Image gives natively |
| Video / morphing / temporal | **Wan 2.2 14B** — NOT Klein | Klein is image-only |

If the style is hand-drawn / illustrated, **redirect the user away from Klein**
and recommend Z-Image Turbo (use ai-toolkit-lora-config for that). The
general rule: match the base model's prior to the artist's style direction,
not the model's capacity to the project's ambition.

If Klein is right, continue.

## Step 1 — Pick the sub-mode

| Mode | Use when | Reference |
|------|----------|-----------|
| **style** | Teaching Klein a visual style. Captions describe content, omit style. Trigger is a comma-appended suffix. Default rank 32. | `references/style-config.yaml` |
| **character** | Teaching Klein an identity. Trigger is the first word of every caption. Rank 16, DOP class="person", 1500 steps. | `references/character-config.yaml` |
| **combined** | One LoRA learning a recurring figure archetype + its visual style on a single dataset. Two trigger tokens — style trigger as `trigger_word`, character trigger embedded in captions. | `references/combined-config.yaml` |
| **stubborn-style** | Style is far from Klein's photographic prior (photogram-like, chemistry-heavy, dense textural). Needs rank 128, lr 2e-4, EMA off, higher-resolution buckets, 5000+ steps. | `references/stubborn-style-config.yaml` |

If the user says "the style isn't committing on Klein at rank 32 / 64,"
upgrade to stubborn-style mode.

**Before picking stubborn-style, check subject diversity within the
dataset.** Stubborn-style mode (rank 128) only works when training images
share subjects with varying treatment (e.g. one photogram style dataset = 39 images all
of leaves, chemistry varies). If every training image is a UNIQUE subject
with shared style (e.g. 89 different glyph forms, all chrome), rank 128
will memorize the N specific subjects instead of abstracting the style —
the LoRA learns "trigger → produce one of these N shapes" rather than
"trigger → render any subject in this style." At inference, prompts get
replaced by training shapes. This is the **§4b "subject substitution"**
failure mode in `references/failure-mode-diagnosis.md`. For unique-subject
datasets, start at rank 16–32 even with multiple material modes to encode,
and add `caption_dropout_rate: 0.1`. Subject-uniformity makes high rank
safe; subject-heterogeneity makes high rank fatal.

## Step 2 — Klein invariants (do NOT change)

Every Klein config gets these. They are documented as Klein-specific in
the existing repo configs and shouldn't drift.

```yaml
model:
  name_or_path: "black-forest-labs/FLUX.2-klein-base-9B"
  arch: "flux2_klein_9b"
  quantize: false        # 95GB headroom — leave off
  quantize_te: false
  qtype: "qfloat8"       # only relevant if quantize were true
  model_kwargs:
    match_target_res: false  # Klein-specific

train:
  noise_scheduler: "flowmatch"
  timestep_type: "weighted"  # Klein-specific — NOT "linear" (that's Wan22)
  optimizer: "adamw8bit"
  train_unet: true
  train_text_encoder: false
  gradient_checkpointing: true
  dtype: bf16

sample:
  sampler: "flowmatch"
  guidance_scale: 4
  sample_steps: 20
  width: 1024
  height: 1024
  seed: 42
  walk_seed: true
```

Save block defaults: `dtype: float16`, `save_every: 250`, `max_step_saves_to_keep: 4`
(or 8 for long stubborn-style runs).

## Step 3 — Pick the variable knobs

These vary by sub-mode AND by dataset characteristics. Read the table top to
bottom for your sub-mode. Read `references/sample-matrix-cookbook.md` for
the `sample.samples` block which is mode-specific.

### Knobs per sub-mode

| Knob | character | style (default) | combined (small dataset) | stubborn-style |
|------|-----------|----------------|-------------------------|----------------|
| `network.linear` (= alpha) | 16 | 32 | 32 | **128** |
| `train.steps` | 1500 | 2500 | 3500 | 5000 |
| `train.lr` | 1e-4 | 1e-4 | **5e-5** (anti-bleed) | **2e-4** (commit harder) |
| `train.batch_size` | 4 | 4 | 2 (small dataset) | 2 (small dataset) |
| `caption_dropout_rate` | 0.05 | 0.05 | **0.0** (anti-bleed) | **0.0** (anti-bleed) |
| `diff_output_preservation` | true | false | true | false |
| `diff_output_preservation_class` | "person" | — | "photograph" | — |
| `diff_output_preservation_multiplier` | 1.0 | — | **0.5** (gentle anchor) | — |
| `ema_config.use_ema` | true (decay 0.99) | true (decay 0.99) | true (decay 0.99) | **false** (hard commit) |
| `resolution` buckets | [512, 768, 1024, 1280] | [512, 768, 1024, 1280] | [512, 768, 1024, 1280] | **[768, 1024, 1280, 1440]** if source >= 1440 |

### Dataset-size adjustments

- **<40 images**: `batch_size: 2` (not 4). Larger batches cycle through too
  fast and accelerate overfitting on small datasets.
- **<60 images with character + style combined**: `caption_dropout_rate: 0.0`
  + `lr: 5e-5` + DOP photograph 0.5 (the anti-bleed package).
- **High-frequency texture in source >= 1440px**: bump resolution buckets to
  `[768, 1024, 1280, 1440]` so the source isn't aggressively downsampled
  away from the texture you're trying to learn.

### DOP class selection

Defer to **dop-class-advisor** for non-trivial cases. The defaults above are:

- character mode → `person`
- combined mode (anti-bleed) → `photograph` at multiplier 0.5
- style and stubborn-style → DOP off (a narrow class would actively fight
  the style signal)

If the user has DOP-class-advisor available, route the dataset to it for
the class word. Don't invent a class — wrong class is worse than no DOP.

## Step 4 — Trigger word

- Always **leetspeak**, no collisions with real English words. Examples:
  `st9le`, `p3r5on`, `t3xtur4`, `m0d3l_char`, `gl0wf1lm`.
- Captions in `.txt` files use the **literal trigger token**, NOT the
  string `[trigger]`. The `[trigger]` substitution only fires in the
  YAML `sample.samples` prompts.
- For stubborn styles, prefer an **anchored trigger**: real-word + leetspeak,
  comma-separated, e.g. `<technique> print, t3xtur4`. The real word gives
  Klein a semantic prior; the leetspeak is the LoRA-specific lock-in. Both
  must appear at inference. In `trigger_word:` use only the leetspeak;
  the real word goes in captions and sample prompts.
- For combined LoRAs (style + character), use **two triggers**: style
  trigger as `trigger_word:` (substituted into samples), character trigger
  hand-written into caption files (the LoRA learns both because both
  appear in training captions).

## Step 5 — Sample.samples block

This is the most-overlooked part of a Klein config. The sample matrix is
where you catch problems early. **Read `references/sample-matrix-cookbook.md`**
for the full mode-specific recipes. Quick summary:

| Mode | Sample matrix structure |
|------|------------------------|
| character | 10 prompts, varied style/medium descriptors after `[trigger]`. Tests cross-style generalization. |
| style | 4 t2i + 4 ctrl_img edit-mode prompts (strict / loose / photographic-source) + 1 negative-control ctrl_img with no trigger + 1 t2i baseline with no trigger. |
| combined | Archetype-feature binding tests (3) + diversity tests (5, e.g. skin-color or feature variety) + multi-subject (3) + style-only-no-character (3) + control-no-triggers (3). |
| stubborn-style | Diverse subjects with anchored trigger (8) + 1 explicit-subject test ("can it still do leaves") + anchored-word-only-no-leetspeak (1, isolation test) + plain-no-trigger baselines (3, drift detector). |

The negative controls (no trigger / no anchored word) are non-negotiable.
Without them you can't tell if the LoRA is bleeding into base behavior.

## Step 6 — Output the config

Write to `config/examples/train_lora_flux2_klein_9b_<name>_<mode>.yaml`
(paths in this step are relative to the repo root). For a worked example,
see `config/examples/train_lora_flux2_klein_9b_style.yaml`.

Then output:

1. The config path
2. Caption requirements summary:
   - Trigger word: `<token>`
   - Anchored trigger if applicable: `<anchor>, <token>`
   - Captioner: route to **ai-toolkit-gemini-captioner** if user hasn't
     captioned yet
3. Run command:
   ```bash
   # from the ai-toolkit repo root, in the training venv
   source venv/bin/activate
   python run.py config/examples/train_lora_flux2_klein_9b_<name>_<mode>.yaml
   ```
4. **What to watch during training**: the 1500 / 2500 / 3500 / 4000 saves
   for stubborn-style runs — strongest commitment usually peaks mid-run,
   not at the very end. The 250-interval save cadence is for this reason.

## Klein-specific failure modes

When the user reports a problem, check `references/failure-mode-diagnosis.md`
for the full decision tree. Quick reference:

### "Edit mode (ctrl_img) works great, t2i is weak"

**Root cause:** content-uniform training set. If every training image has
the same composition (e.g. isolated objects on white), Klein's edit-mode
adapter still gets the source composition from `ctrl_img`, so the LoRA
appears to work. But t2i with no `ctrl_img` requires the LoRA to have
learned varied composition as a *content variable* — and it can't, because
captions never described composition diversity.

**Fix:**
1. Audit captions: were composition variations described? If every caption
   says "centered on white background," composition is bound to the trigger.
2. If feasible, recaption with explicit composition variables (centered /
   off-center / edge-cropped / two-subject / scattered / etc.).
3. If not feasible, accept Klein-as-edit-LoRA and tell users to always
   provide a `ctrl_img` at inference.

### "Style bleeds into untriggered samples by step 500"

**Root cause:** caption dropout was teaching "this style ↔ empty prompt."
Plus aggressive lr on small dataset.

**Fix (the "anti-bleed package"):**
- `caption_dropout_rate: 0.0`
- `lr: 5e-5` (down from 1e-4)
- `diff_output_preservation: true`
- `diff_output_preservation_class: "photograph"`
- `diff_output_preservation_multiplier: 0.5`
- (rerun, watch the no-trigger control samples)

### "Style isn't committing — outputs drift back toward photographic"

**Root cause:** Klein's photographic prior is winning. Either the style is
too far from prior (consider Z-Image instead) or the LoRA needs more
capacity / commitment.

**Fix (the "stubborn-style package"):**
- `network.linear: 128` (up from 32 or 64)
- `train.lr: 2e-4` (up from 1e-4)
- `ema_config.use_ema: false` (hard commit, no smoothing)
- `train.steps: 5000+`
- `resolution: [768, 1024, 1280, 1440]` if source >= 1440 (preserve detail)
- Use anchored trigger (real-word + leetspeak)
- Pick a mid-run checkpoint (1500 / 2500 / 3500), not the final step

### "On a small (<60 image) dataset, modes collapse — every output looks the same"

**Root cause:** dataset diversity is too thin for the rank, or DOP is
clamping outputs too hard.

**Fix:**
- Increase rank (32 → 64 — but cap at 64 on <60 images, more risks
  overfitting)
- Reduce DOP multiplier to 0.5 if it's currently 1.0
- Add diversity to captions: explicitly describe what should be variable
  (skin color, count, subject type) so the LoRA sees those traits as
  prompt-controllable

## Common mistakes to avoid

- **Don't use `timestep_type: linear`** — that's Wan22's. Klein is
  `weighted`.
- **Don't set `match_target_res: true`** — Klein-specific quirk, must be
  `false`.
- **Don't quantize Klein** if you have 80GB+ VRAM. Klein at full precision
  is the configuration the existing configs are tuned against.
- **Don't write `[trigger]` in caption files.** That substitution only
  works in the YAML `sample.samples` block. Caption files use the literal
  token.
- **Don't skip the negative-control samples.** A config without
  no-trigger baselines can't tell you whether bleed is happening.
- **Don't pick the final-step checkpoint by default.** Watch the 250-step
  save cadence. Strongest style commitment usually peaks mid-run for
  stubborn styles.
- **Don't apply stubborn-style settings to a normal style by default.**
  Rank 128 + lr 2e-4 + EMA off on a style that Klein already handles
  well will overfit. Start at rank 32 / lr 1e-4 / EMA on. Escalate only
  when the diagnostic samples show weak commitment.

## When NOT to use this skill

- Style is hand-drawn / illustrated → use Z-Image Turbo via
  `ai-toolkit-lora-config`.
- Video LoRA → use Wan 2.2 14B via `wan22-14b-lora-config` or
  `ai-toolkit-lora-config`.
- User just wants the captioner script → route to
  `ai-toolkit-gemini-captioner`.
- User just wants a DOP class word → route to `dop-class-advisor`.
- Pre-existing config that's training fine — don't regenerate, just
  diagnose if there's a problem.

## Reference files

- `references/style-config.yaml` — default Klein style preset
- `references/character-config.yaml` — character preset with DOP=person
- `references/combined-config.yaml` — character + style on one dataset
  (with anti-bleed package)
- `references/stubborn-style-config.yaml` — high-rank / high-lr / EMA-off
  (photogram pattern)
- `references/sample-matrix-cookbook.md` — building the `sample.samples`
  block per mode, with the negative-control patterns
- `references/failure-mode-diagnosis.md` — decision tree from observed
  symptom to config change
