# Klein-specific failure-mode diagnosis

Decision tree from observed symptom → config change. Read this when
diagnosing a Klein run, not when starting one.

## Index

| Symptom | Section |
|---------|---------|
| Edit mode great, t2i weak | [§1](#1-edit-mode-great-t2i-weak) |
| Style bleeds into untriggered samples | [§2](#2-style-bleeds-into-untriggered-samples) |
| Style isn't committing | [§3](#3-style-isnt-committing) |
| Mode collapse on small dataset | [§4](#4-mode-collapse-on-small-dataset) |
| Character not recognizable across styles | [§5](#5-character-not-recognizable-across-styles) |
| Output looks noisy at later steps | [§6](#6-output-looks-noisy-at-later-steps) |
| Anchor-word-only sample looks identical to full-trigger | [§7](#7-anchor-word-only-sample-looks-identical-to-full-trigger) |
| Style is wrong base model entirely | [§8](#8-style-is-wrong-base-model-entirely) |

---

## §1 — Edit mode great, t2i weak

**Symptom:** ctrl_img sample prompts produce great output. Pure t2i prompts
(no ctrl_img) produce weak / wrong / generic output.

**Root cause:** content-uniform training set. If every training image has
the same composition (e.g. isolated objects centered on white), Klein's
edit adapter still gets composition from `ctrl_img` at inference, so the
LoRA *appears* to work. But t2i requires the LoRA to have learned varied
composition as a *content variable* — and it can't, because captions never
described composition diversity.

This is the most common Klein-specific failure. Klein's unified t2i+edit
architecture means edit mode often works even when t2i is broken, masking
the underlying problem.

**Diagnose:**
1. Look at training image folder. Are compositions all similar?
2. Look at caption files. Do captions describe composition (centered /
   off-center / two-subject / scattered) or only the subject?
3. If both above are "yes" — uniform images + thin captions — composition
   is bound to the trigger.

**Fix:**
1. **Best:** add composition variation to captions and recaption. Use
   `ai-toolkit-gemini-captioner` and instruct the captioner to describe
   composition explicitly in the ALWAYS-describe list.
2. **If captions can't be re-done but dataset can:** add 5-10 images with
   varied composition (off-center, edge-cropped, multi-subject, scattered).
   Caption them describing the new compositions. Retrain.
3. **If neither:** accept Klein-as-edit-LoRA. Tell users to always provide
   `ctrl_img` at inference and document the t2i limitation.

---

## §2 — Style bleeds into untriggered samples

**Symptom:** the no-trigger control samples in your sample.samples block
look like your LoRA's style. By step 500-1000, every prompt the user writes
gets the LoRA's style applied even when the trigger isn't present.

**Root cause:** caption_dropout was teaching "this style ↔ empty prompt."
Plus aggressive lr on a small dataset.

**Fix — the anti-bleed package:**
```yaml
datasets:
  - caption_dropout_rate: 0.0       # was 0.05
train:
  lr: 5e-5                           # was 1e-4
  diff_output_preservation: true
  diff_output_preservation_class: "photograph"
  diff_output_preservation_multiplier: 0.5
```

Then retrain from scratch (don't resume — bled weights stay bled). Watch
the no-trigger control samples by step 500. If still bleeding, bump
`diff_output_preservation_multiplier` to 1.0.

If "photograph" isn't the right class for your style direction, route to
**dop-class-advisor** for the right class.

---

## §3 — Style isn't committing

**Symptom:** trigger samples look like base Klein output with mild style
overlay. Style elements visible in training data don't appear in samples.
Outputs drift back toward "clean photographic rendering" by mid-training.

**Root cause:** Klein's photographic prior is winning. Either:
- The style is too far from Klein's prior (consider Z-Image instead — see §8).
- The LoRA needs more capacity / commitment.

**Fix — the stubborn-style package:**

```yaml
network:
  linear: 128                        # up from 32 or 64
  linear_alpha: 128
train:
  lr: 2e-4                           # up from 1e-4
  steps: 5000                        # up from 2500
  ema_config:
    use_ema: false                   # off — hard commit
datasets:
  - resolution: [768, 1024, 1280, 1440]   # bump if source >= 1440
    caption_dropout_rate: 0.0        # every step has trigger
```

Plus: prefer an **anchored trigger** (real-word + leetspeak). For photogram
styles, "<technique> print, t3xtur4" works when Klein knows the technique
name only weakly and the LoRA stacks specific commitment on top. Inference must
include both for full activation.

Pick a **mid-run checkpoint** (1500 / 2500 / 3500), not the final step.
Strongest commitment usually peaks mid-run. Save_every 250 with
max_step_saves_to_keep 8 lets you pick.

---

## §4 — Mode collapse on small dataset

**Symptom:** every sample looks the same — same skin color, same pose,
same composition, same subject variant. Diversity prompts don't produce
the variant they ask for.

**Root cause:** dataset diversity is too thin for the rank, OR DOP is
clamping outputs too hard, OR captions never described what should be
variable.

**Fix:**
1. **First check captions.** If every training caption is generic and
   doesn't describe what should be variable, the LoRA can't know. Recaption
   with explicit variable descriptions.
2. **Bump rank carefully.** 32 → 64 helps but cap at 64 on <60 images.
   Going higher overfits.
3. **Reduce DOP multiplier** to 0.5 if it's currently 1.0. The class
   prior may be over-clamping.
4. **Add diversity to dataset** if feasible — 5-10 images of underrepresented
   variants make a real difference at small dataset sizes.

---

## §4b — Subject substitution / prompt collapse to training shapes

**Symptom:** at low checkpoints prompts work but style is weak; at later
checkpoints style is correct but **any prompt produces one of the specific
training-set shapes** instead of the prompted subject. Example: trained on
89 unique glyph forms (a flower, a cross, a serpent, etc.), then "a dolphin
glyph, [trigger]" returns a chrome serpent or cross — the LoRA replaces
the prompt subject with a memorized training shape.

This is NOT the same as §4 mode collapse. Mode collapse = every sample
looks similar (one mode dominates). Subject substitution = each sample
looks like a *different* training image but never the prompted subject.

**Root cause:** rank is too high for a dataset where every image has a
unique subject. With enough rank, the LoRA's path of least resistance is
to memorize the N specific shapes rather than abstract the style as a
separable layer. The "subject is a variable" signal never gets learned
because no two training images share a subject.

**Distinguishing from stubborn-style (§3):**
- Stubborn-style: style won't commit even at high rank → need MORE rank
- Subject substitution: style is correct, prompts fail → need LESS rank

**The diagnostic question:** "do my training images share subjects, or
is every image a different subject?" If every image is unique-subject,
rank 128 is wrong even if you have multiple material modes to encode.

**Fix (the "rank-vs-diversity package"):**
1. **Drop rank dramatically.** 128 → 32 is the single biggest lever.
   With 89 images at rank 32, the LoRA cannot store every shape verbatim
   and is forced to learn abstract style features. If style under-commits
   at rank 32, try 48; only escalate to 64 if 48 is still under-committed.
   Do NOT return to 128.
2. **Add caption dropout.** `caption_dropout_rate: 0.1` — 10% of steps
   see the image with no caption, forcing the trigger to bind to the
   style alone rather than to "specific shape paired with this caption".
3. **Lower LR.** 2e-4 → 1e-4. Slower commit gives the optimizer more
   time in the generalizing basin before the LoRA overshoots into
   memorization. Stretch steps 4500 → 6000 to compensate.
4. **Keep captions as-is.** Captions are NOT the bottleneck here if they
   already describe form with geometric primitives. Recaptioning won't
   fix a rank-too-high problem.

**The general rule (worth saving):** for style LoRAs, **rank scales
inversely with subject diversity within the training set.** Datasets
where every image is a different subject (a glyph dataset: 89 unique
shapes) need LOW rank — start at 16–32. Datasets with uniform subject
and varying treatment (a photogram dataset: 39 images all of leaves;
different chemistries) tolerate HIGH rank (128) because the LoRA can memorize
specific leaves AND still generalize the style layer.

Subject-uniformity makes high rank safe. Subject-heterogeneity makes
high rank fatal.

---

## §5 — Character not recognizable across styles

**Symptom:** in the cross-style character samples, 2-3 of the 10 prompts
produce a different-looking person. Watercolor and pencil-sketch styles
in particular tend to look like a different character.

**Root cause:** captions described identity-relevant traits, so identity
isn't fully bound to the trigger. Or rank is too low.

**Fix:**
1. **Audit character captions.** Did they describe face, eyes, hair,
   skin, build? Those should be omitted (the character trigger carries
   them). If present, recaption.
2. **Bump rank** from 16 → 24 or 32 if recaptioning isn't the fix.
3. **Verify DOP class is right.** Wrong class word (e.g. "person" for a
   non-human character) prevents Klein's prior from helping. Route to
   **dop-class-advisor**.

---

## §6 — Output looks noisy at later steps

**Symptom:** training looks great around step 2000-3000, then later
checkpoints (4000+) start producing noisy / over-saturated / artifacted
output.

**Root cause:** style has fully committed and now the LoRA is starting to
overfit to specific training images.

**Fix:**
1. **Pick an earlier checkpoint.** This is the most common case. The save
   cadence exists for exactly this reason. Save_every 250 → 20 checkpoints
   for a 5000-step run; pick the 2500-3500 range typically.
2. **Reduce steps** for next run. If the style commits at 3000, train to
   3500 next time, not 5000.
3. **Don't enable EMA to "fix" this.** EMA smooths style commitment, which
   helps with noise but kills the commitment you wanted. Pick earlier
   checkpoint instead.

---

## §7 — Anchor-word-only sample looks identical to full-trigger

**Symptom:** in a stubborn-style config, the isolation test sample
("<dog>, <anchor word>" with NO leetspeak trigger) looks identical to
the full-trigger sample. The LoRA appears to be doing nothing.

**Root cause:** the anchor word is carrying all the signal. Klein already
knows the anchor word strongly enough that adding the LoRA doesn't change
much. The LoRA hasn't actually committed to anything specific.

**Diagnose:** compare both isolation samples to the plain-no-trigger
baseline. If the anchor-only sample also looks like base Klein, the
anchor is too weak — the LoRA is the actual signal source. If the
anchor-only sample matches full-trigger, the anchor is doing all the
work.

**Fix:**
1. **Pick a less-known anchor.** A niche technique name works because
   Klein knows it only weakly. "Photograph" wouldn't — it's too well-known. Find a word
   in the same semantic family that Klein only knows partially.
2. **Or drop the anchor entirely.** Use only leetspeak for the trigger
   and let the LoRA carry all the signal. Recaption to remove the anchor
   word from training captions.
3. **Or bump rank / lr** on the assumption that the LoRA simply hasn't
   committed yet. See §3.

---

## §8 — Style is wrong base model entirely

**Symptom:** style doesn't commit at rank 128 / lr 2e-4 / EMA off / 5000
steps. Or commits but produces low-quality output. Or training takes a
day+ for marginal results.

**Root cause:** the style direction is too far from Klein's photographic
prior. The LoRA is fighting the base model on every step.

**Diagnose:** describe the style in 6-10 words. Where does it sit on
the photographic ↔ illustrated spectrum?

| Style direction | Right base |
|----------------|-----------|
| Photographic / cinematic / realistic | Klein |
| Chemistry-heavy textural (photogram-ish) | Klein, stubborn-style |
| Hand-drawn / illustrated / crayon / child-like | **Z-Image Turbo or Z-Image Base** |
| Video / morphing / temporal | **Wan 2.2 14B** |

**Fix:**
- If hand-drawn / illustrated → **switch to Z-Image Turbo**. Use
  `ai-toolkit-lora-config` for the Z-Image config. Klein won't get there
  even at rank 192+.
- If video → use Wan 2.2 14B.
- If photographic but truly stubborn → continue with Klein stubborn-style,
  accept long training, pick checkpoints carefully.

The general principle: match the base model's prior to the artist's style
direction, not the model's capacity to the project's ambition.
