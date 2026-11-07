# Sample-matrix cookbook

The `sample.samples` block is where you catch problems early. A bad sample
matrix means you don't notice failure modes until inference, which is too
late and expensive. This doc is the discipline for building one per mode.

## The core principle

> Every sample suite must include negative controls.

A "negative control" is a sample that should look like base Klein, NOT like
your LoRA's style. Without these, you can't tell if the LoRA is bleeding
into untriggered behavior. Without bleed detection, you'll deploy a LoRA
that breaks every prompt the user writes that doesn't include your trigger.

## What samples test

| Sample type | Tests |
|-------------|-------|
| t2i with trigger, varied subject | Did the style/identity learn at all? Does it generalize? |
| t2i with trigger, training-data-like subject | Sanity check — should always work |
| t2i WITHOUT trigger | Bleed detector. Should look like base Klein. |
| ctrl_img with trigger, strict preserve | Edit-mode use case (Klein's killer feature) |
| ctrl_img with trigger, photographic source | Hardest edit case |
| ctrl_img with trigger, loose preservation | Style-vs-source dominance test |
| ctrl_img WITHOUT trigger | Edit-mode bleed detector |
| Anchored-word ONLY (no LoRA trigger) | For stubborn styles with anchored triggers — measures baseline prior on the anchor word |
| Multi-feature variety prompts | For combined LoRAs — catches mode collapse |

## Mode-specific recipes

### Style mode (10 prompts, balanced)

```yaml
samples:
  # ── pure t2i: variety to test generalization ──
  - prompt: "a portrait of a woman in a garden, [trigger]"
  - prompt: "a city street at night with neon signs, [trigger]"
  - prompt: "a still life with fruit on a wooden table, [trigger]"
  - prompt: "a mountain landscape at sunrise, [trigger]"

  # ── t2i baseline (no trigger): bleed detector ──
  - prompt: "a portrait of a woman in a garden"

  # ── ctrl_img with trigger: edit mode tests ──
  - prompt: "restyle this image in [trigger], preserve composition and subject"
    ctrl_img: "<portrait_source.jpg>"
  - prompt: "restyle this image in [trigger], preserve composition and subject"
    ctrl_img: "<landscape_source.jpg>"
  - prompt: "restyle this photograph in [trigger], keep all subjects"
    ctrl_img: "<photo_source.jpg>"   # hardest case
  - prompt: "this scene reimagined in [trigger]"
    ctrl_img: "<loose_source.jpg>"   # loose preservation

  # ── ctrl_img WITHOUT trigger: edit-mode bleed detector ──
  - prompt: "restyle this image, preserve composition and subject"
    ctrl_img: "<portrait_source.jpg>"
```

**What to watch:**
- Trigger samples diverge clearly from the no-trigger baseline by step
  1500-2000. If they don't, style isn't committing — escalate to
  stubborn-style preset.
- ctrl_img with trigger preserves composition and applies style. The
  photographic source is the litmus test — if that works, others will.
- ctrl_img WITHOUT trigger looks like the source in plain Klein style.
  Drift toward your LoRA style here = bleed.

### Character mode (10 prompts, cross-style)

```yaml
prompts:
  - "[trigger] in a watercolor painting, sitting in a sunlit garden"
  - "[trigger] as a comic book character, bold outlines, dynamic pose"
  - "[trigger] photorealistic portrait, studio lighting, white background"
  - "[trigger] in an oil painting, renaissance style, dramatic lighting"
  - "[trigger] anime style, cherry blossoms in the background"
  - "[trigger] street photography, walking through a rainy city at night"
  - "[trigger] in a pencil sketch, cross-hatching, on aged paper"
  - "[trigger] pop art style, bright colors, halftone dots"
  - "[trigger] cyberpunk scene, neon lights, futuristic city"
  - "[trigger] in a pixar-style 3d render, soft lighting"
```

**What to watch:**
- Character is recognizable across all 10 styles. If two of the styles
  produce a different person, the LoRA hasn't fully bound identity to
  the trigger.
- DOP class working: prompts with "in a watercolor painting" actually
  produce watercolor, not photorealism. If everything looks photographic,
  the wrong DOP class is fighting the prompt's style direction.
- Note: character mode uses `prompts:` (not `samples:`) because there's
  no ctrl_img variation. Some Klein character configs do use `samples:`
  with the same content — both work.

### Combined mode

Five sub-sections, each testing a different priority:

```yaml
samples:
  # ── archetype-feature binding (3) ──
  # No prompt mentions the trigger-bound features.
  # Failure: figures appear without the omitted-from-captions traits.
  - prompt: "<CHARACTER_TRIGGER> standing in a soft-lit room, full body, [trigger]"
  - prompt: "<CHARACTER_TRIGGER> crouching on tiled floor, low angle, [trigger]"
  - prompt: "<CHARACTER_TRIGGER> with mouth open, close-up framing, [trigger]"

  # ── diversity preservation (5) ──
  # Captioner described these traits explicitly so they should be promptable.
  # Failure: mode collapse, all five produce the same variant.
  - prompt: "<CHARACTER_TRIGGER> with deep brown skin <SETTING>, [trigger]"
  - prompt: "<CHARACTER_TRIGGER> with silver skin <SETTING>, [trigger]"
  - prompt: "<CHARACTER_TRIGGER> with green skin <SETTING>, [trigger]"
  - prompt: "<CHARACTER_TRIGGER> with pale skin <SETTING>, [trigger]"
  - prompt: "<CHARACTER_TRIGGER> with pink skin <SETTING>, [trigger]"

  # ── multi-figure / variety (3) ──
  - prompt: "two <CHARACTER_TRIGGER> posing together <SETTING>, [trigger]"
  - prompt: "<CHARACTER_TRIGGER> in a different setting, [trigger]"
  - prompt: "<CHARACTER_TRIGGER> with a different prop, [trigger]"

  # ── style only, NO character (3) ──
  # Confirms style is independent of the character trigger.
  - prompt: "a coffee mug on a wooden table, [trigger]"
  - prompt: "a red bicycle against a brick wall, [trigger]"
  - prompt: "a still life of fruit on a cloth, [trigger]"

  # ── controls: NO triggers (3) ──
  # Should look like normal Klein. Bleed detector.
  - prompt: "a coffee mug on a wooden table"
  - prompt: "a portrait of a woman in a plain studio"
  - prompt: "a small creature on a tabletop"
```

**What to watch:**
- Section 1 produces archetype features without prompting them. If figures
  look generic, captioner leaked archetype traits — recaption.
- Section 2 produces all five variants distinctly. Mode collapse =
  rank too low or DOP too aggressive.
- Section 4 produces style without character — confirms separation.
- Section 5 looks like base Klein. Bleed = lower lr / higher dropout /
  bump DOP multiplier toward 1.0 (or pick earlier checkpoint).

### Stubborn-style mode (the photogram pattern)

Tests transfer to subjects UNLIKE training data:

```yaml
samples:
  # ── leaf-free subjects (8) — does the style transfer? ──
  - prompt: "a dog standing on a dark surface, <ANCHOR>, [trigger]"
  - prompt: "a dog in profile, <ANCHOR>, [trigger]"
  - prompt: "a red bicycle on a dark background, <ANCHOR>, [trigger]"
  - prompt: "a portrait of a woman, <ANCHOR>, [trigger]"
  - prompt: "a sleeping cat, <ANCHOR>, [trigger]"
  - prompt: "a hand reaching forward, <ANCHOR>, [trigger]"
  - prompt: "an old brass key, <ANCHOR>, [trigger]"
  - prompt: "a city skyline at night, <ANCHOR>, [trigger]"

  # ── training-subject sanity (1) ──
  - prompt: "<TRAINING_SUBJECT>, <ANCHOR>, [trigger]"

  # ── anchored-trigger isolation (1) ──
  # Anchor word only, NO LoRA trigger. Measures baseline prior on the
  # anchor. Should look like generic version, NOT specific LoRA look.
  - prompt: "a dog standing on a dark surface, <ANCHOR>"

  # ── plain baseline: NO trigger, NO anchor (3) ──
  - prompt: "a dog standing on a dark surface"
  - prompt: "a red bicycle on a dark background"
  - prompt: "<TRAINING_SUBJECT>"
```

**What to watch:**
- Section 1: dogs/cats/bikes render in the LoRA's chemistry/texture/palette.
  If they look like normal photos with mild texture overlay, the style
  isn't committing — bump rank, lr, or steps.
- Section 2: training-like subjects work. Trivial; just confirms training
  isn't broken.
- Section 3: anchor-word-only is clearly weaker than full-trigger output.
  If anchor-only looks identical to full-trigger, the LoRA is doing
  nothing on top of Klein's baseline prior — the anchor word is carrying
  all the signal. Pick a less-known anchor or rely solely on leetspeak.
- Section 4: plain baselines look like base Klein. Drift = bleed,
  prefer earlier checkpoint.

## What to do with the results

After each save, look at the no-trigger samples first:
- **Drift toward LoRA style** → bleed detected. Don't deploy this checkpoint.
  Either pick an earlier one or apply the anti-bleed package (see
  failure-mode-diagnosis.md).
- **Looks like base Klein** → bleed contained. Move on to checking
  trigger samples.

Then look at trigger samples:
- **Style/identity barely visible** → undertrained. Wait for more steps,
  or escalate config (rank up / lr up / EMA off).
- **Style is rich and the LoRA works** → check the diverse-subject samples
  to verify generalization, not just memorization of training data.

Then look at edit-mode samples (style and combined):
- **Edit works, t2i weak** → content-uniform training set diagnosis. See
  failure-mode-diagnosis.md.

Pick the checkpoint where: trigger samples are strongest AND no-trigger
samples still look like base Klein. This is rarely the final step.
