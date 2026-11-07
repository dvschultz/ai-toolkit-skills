# Wan22 sample matrix cookbook

The `sample.prompts` (or `sample.samples` for I2V) block is where you
catch problems early. Wan22 video samples take 1–3 minutes each at
sample_every=500, so cap total samples at ~12 to keep training time
reasonable.

The core principle is the same as for Klein:

> Every sample suite must include negative controls (no-trigger
> baselines). Without them you can't tell if the LoRA is bleeding into
> base behavior.

But Wan22's video output adds a second dimension: subject generalization.
Motion LoRAs especially need OOD subjects to diagnose what the LoRA
actually learned.

## What samples test

| Sample type | Tests |
|-------------|-------|
| In-distribution (subject + motion match training) | Did training work at all? Should be the cleanest output. |
| Adjacent OOD (similar shape language) | Does the trigger generalize within the subject family? |
| Far OOD (dissimilar subjects) | Does the trigger fire on truly different subjects? Diagnostic for what the LoRA can/can't do. |
| No-trigger baseline | Bleed detector. Should look like base Wan22. |
| ctrl_img + trigger (I2V only) | Edit-mode with style transfer onto a real-world image. |
| ctrl_img WITHOUT trigger (I2V only) | Edit-mode bleed detector. |

## Mode-specific recipes

### video-style (10 prompts)

Tests whether the trained visual signature transfers to subjects unlike
the training distribution.

```yaml
prompts:
  # ── in-distribution: subjects + motions matching training ──
  - "<TRAINED_SUBJECT> <TRAINED_MOTION>, [trigger]"
  - "<ANOTHER_TRAINED_SUBJECT> <TRAINED_MOTION>, [trigger]"
  - "<VARIATION_OF_TRAINED_SUBJECT>, [trigger]"
  - "<MOTION_ONLY_PROMPT>, [trigger]"

  # ── out-of-distribution: dissimilar subjects ──
  # No prompt mentions setting/color/texture/style. Output should still
  # produce the trained visual aesthetic on these subjects.
  - "a dog running, [trigger]"
  - "a fish swimming in place, [trigger]"
  - "a tree growing from the ground, [trigger]"
  - "a car driving forward, [trigger]"

  # ── no-trigger baseline ──
  - "<TRAINED_SUBJECT> <TRAINED_MOTION>"
  - "a dog running"
```

**What to watch:**
- In-distribution should show the full trained aesthetic (texture,
  palette, etc.) by step 1500-2500.
- OOD subjects should show the trained aesthetic but with the prompted
  subject. If OOD subjects look unstyled, the trigger didn't bind the
  visual signature — only the training-distribution subjects.
- Baseline samples should look like normal Wan22. Drift toward your
  trained style here = bleed.

### motion-only (11 prompts)

Tests whether the motion fires across subject types. Far-OOD is
diagnostic — limited generalization is the expected outcome on
monolithic-content data.

```yaml
prompts:
  # ── in-distribution: subjects matching training ──
  - "<TRAINED_SUBJECT_DESCRIPTION>, [trigger]"
  - "<VARIATION_1>, [trigger]"
  - "<VARIATION_2>, [trigger]"

  # ── adjacent OOD: similar shape language ──
  - "<ADJACENT_SUBJECT_1>, [trigger]"
  - "<ADJACENT_SUBJECT_2>, [trigger]"
  - "<ADJACENT_SUBJECT_3>, [trigger]"

  # ── far OOD: dissimilar subjects ──
  # If motion fires here at all, the LoRA generalized further than
  # expected. If these collapse to trained-subject shapes, the
  # subject-binding problem is winning (expected outcome on
  # monolithic-content data).
  - "a person standing on a cream background, [trigger]"
  - "a tall candle on a pale surface, [trigger]"
  - "an apple on a beige background, [trigger]"

  # ── no-trigger baseline ──
  - "<TRAINED_SUBJECT_DESCRIPTION>"
  - "a person standing on a cream background"
```

**What to watch:**
- In-distribution shows the motion clearly by step 2000-3000.
- Adjacent OOD shows the motion partially or imperfectly. This is the
  realistic generalization range.
- Far OOD typically shows weak motion or gets re-rendered as the
  trained subject. **This is normal for monolithic-content data.**
  Don't blame rank or lr — it's a data variety limit. To get better
  far-OOD generalization, you'd need clips of the motion applied to
  multiple subject types.
- Baseline samples should look like normal Wan22.

### style-and-motion (11 prompts)

Tests how locked-in the visual signature is. Trigger now encodes both
motion AND aesthetic, so OOD prompts often produce trained-aesthetic
versions of the prompt subject (or override the subject entirely).

```yaml
prompts:
  # ── trigger encodes everything: minimal prompts ──
  - "[trigger]"
  - "two forms, [trigger]"
  - "a single tall form, [trigger]"
  - "three clustered forms, [trigger]"
  - "two upright forms side-by-side, [trigger]"
  - "a wide compact form centered, [trigger]"

  # ── OOD prompts: how opinionated is the trigger? ──
  # Trigger has visual baked in, so these likely come back as
  # trained-aesthetic-rendered versions of the prompt subject.
  - "a person, [trigger]"
  - "a tree, [trigger]"
  - "a building, [trigger]"

  # ── no-trigger baseline ──
  - "two upright forms"
  - "a single tall form"
```

**What to watch:**
- `[trigger]` alone produces a trained-aesthetic subject doing the
  trained motion. This is the cleanest test that the LoRA learned the
  joint signal.
- Count-only prompts produce N trained-aesthetic subjects doing the
  motion. Tests whether count is a real promptable variable.
- OOD subjects diagnose how strong the visual override is. "a person,
  [trigger]" might produce a trained-aesthetic-rendered person, OR
  override "person" entirely with the trained subject.
- Baselines should look like normal Wan22.

### i2v (5 samples — fewer because each takes 1-3min)

Uses `samples:` block (not `prompts:`) because each sample needs both a
prompt AND a `ctrl_img` path.

```yaml
samples:
  # ── in-distribution: feed first frame of training clip back in ──
  # The LoRA should reconstruct the trained motion + aesthetic.
  - prompt: "<MOTION_DESCRIPTION>, [trigger]"
    ctrl_img: "<PATH_TO_FIRST_FRAME_OF_TRAINING_CLIP>"
  - prompt: "<DIFFERENT_MOTION>, [trigger]"
    ctrl_img: "<PATH_TO_DIFFERENT_FIRST_FRAME>"

  # ── out-of-distribution: real-world photos ──
  # Subjects unlike the training distribution. Apply trained motion +
  # aesthetic onto a real photo.
  - prompt: "a dog running, [trigger]"
    ctrl_img: "<PATH_TO_DOG_PHOTO>"
  - prompt: "a person walking, [trigger]"
    ctrl_img: "<PATH_TO_PORTRAIT_PHOTO>"

  # ── ctrl_img with NO trigger (baseline) ──
  # Measures how much style comes from the LoRA vs base model alone.
  - prompt: "<MOTION_DESCRIPTION>"
    ctrl_img: "<PATH_TO_FIRST_FRAME_OF_TRAINING_CLIP>"
```

**What to watch:**
- In-distribution `ctrl_img` produces the original motion at the
  original aesthetic. Sanity check that conditioning is working.
- OOD `ctrl_img` applies the trained style to a real photo. If the
  output looks like the input photo with trained-style overlay, the
  LoRA is doing what I2V LoRAs are supposed to do.
- No-trigger ctrl_img should resemble the source in plain Wan22 style.
  If it drifts toward your style anyway, the LoRA bled into base
  behavior.

### image-mode-24gb (10 prompts)

Generic Wan22 prompts for smoke testing. The 24gb config exists mainly
to verify training works at all on small VRAM, not as a production
pipeline. Use the same trigger word but don't expect serious results.

```yaml
prompts:
  - "[trigger] holding a sign"
  - "[trigger] in a coffee shop"
  - "[trigger] at the beach"
  # ... add more variations testing your trigger
  # The starter config has 10 generic Wan22 prompts; replace as needed.
```

## Picking checkpoints

After each save, look at the no-trigger samples first:
- **Drift toward LoRA aesthetic** → bleed detected. Don't deploy.
  Pick an earlier checkpoint or apply anti-bleed adjustments.
- **Looks like base Wan22** → bleed contained. Move on.

Then look at trigger samples:
- **In-distribution looks clean** + **OOD shows partial/weak transfer**
  + **baseline is clean** → typical successful training. Pick the
  checkpoint where in-distribution is cleanest (often around 60-80%
  through the run for motion LoRAs).
- **In-distribution looks weak** → undertrained. Wait for more steps.
- **In-distribution looks great** + **OOD also looks great** → the LoRA
  generalized well. Lucky outcome on monolithic data; usually means
  you had more variety than you thought.
- **OOD samples show trained-aesthetic but wrong-subject** (style+motion
  modes) → expected. The trigger is opinionated by design.

## Total sample budget

Wan22 video samples take 1–3 minutes each. At `sample_every: 500` over
5000 steps, that's 10 sample sweeps × 11 prompts × 1.5min = ~165min of
sampling overhead.

If training is taking forever, drop to `sample_every: 1000` (5 sweeps)
and cut prompts to 6-8.

If you just need a smoke test, drop `sample_every: 1500` and 4 prompts
gets you quick feedback in <30min total sampling time.
