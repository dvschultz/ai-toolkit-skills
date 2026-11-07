# Wan22-specific failure-mode diagnosis

Decision tree from observed symptom → config change. Wan22-specific
issues only — for generic dataset-loading failures (no images found,
caption mismatches, AppleDouble, etc.) see
`ai-toolkit-dataset-diagnostics`.

## Index

| Symptom | Section |
|---------|---------|
| OOM at first batch on 95GB | [§1](#1-oom-at-first-batch-on-95gb) |
| OOM even with quantize:true at rank 64 | [§2](#2-oom-with-quantize-at-rank-64) |
| OOM specifically when first sample fires | [§3](#3-oom-when-sample-fires) |
| Motion LoRA doesn't generalize to dissimilar subjects | [§4](#4-motion-lora-doesnt-generalize) |
| Style+motion trigger overrides everything | [§5](#5-style-motion-trigger-overrides) |
| Training fails at first batch with shape mismatch | [§6](#6-shape-mismatch-at-first-batch) |
| I2V config crashes with conditioning shape error | [§7](#7-i2v-conditioning-shape-error) |
| uint4 quantize fails to load — 24GB config | [§8](#8-uint4-quantize-fails-to-load) |
| Training runs but trigger never fires at inference | [§9](#9-trigger-never-fires-at-inference) |
| Sample videos look like fast-forward / temporal coherence broken | [§10](#10-sample-videos-look-like-fast-forward) |
| `caption_dropout_rate: 0.05` set but behavior matches 0.0 | [§11](#11-caption-dropout-silently-disabled) |
| switch_boundary_every changes don't affect training | [§12](#12-switch-boundary-changes-no-effect) |

---

## §1 — OOM at first batch on 95GB

**Symptom:** training launches, model loads, then OOM at the first
forward pass. Hardware is 95GB.

**Root cause:** `quantize: false` with `[512, 720]` buckets at video-
training defaults exceeds memory for motion or style+motion sub-modes.
The morph-style T2V style config fits unquantized; the melt-motion motion-only
v1 OOM'd at the same bucket config.

The MOE doubling (two transformers loaded) is the difference. Style mode
fits because rank-64 + standard buckets just barely fit; motion mode at
rank 32 should fit easily but the v1 didn't. This is environmental noise
in memory accounting — sometimes it fits, sometimes doesn't.

**Fix:**
```yaml
model:
  quantize: true
  qtype: "qfloat8"
```

Cuts transformer memory ~50% with negligible quality cost. Default
choice for any motion / style+motion sub-mode at 95GB.

---

## §2 — OOM with quantize:true at rank 64

**Symptom:** even with `quantize: true`, training OOMs at first batch
on 95GB. Common at rank 64 + style+motion combined.

**Root cause:** at higher LoRA capacity (rank 64) plus combined
visual+motion training, even quantized 720 buckets exceed memory.

**Fix:** drop to single bucket:
```yaml
datasets:
  - resolution: [ 512 ]   # was [512, 720]
```

The melt-motion style+motion v2 hit this. Single 512 bucket trains all
clips at lower res but fits.

If your source clips are all the same resolution, single bucket has no
information cost — they all bucketed the same way anyway. If sources
are heterogeneous, you may want to pre-resize all clips to ≤720p before
training so the single 512 bucket isn't downsampling some too aggressively.

---

## §3 — OOM when sample fires

**Symptom:** training proceeds normally for the first 250-500 steps,
then OOMs when the first sample is generated.

**Root cause:** sampling loads the inference path which has different
memory characteristics than training. Specifically, sampling at 81
frames + 832×480 needs additional VRAM for the diffusion timestep
buffers.

**Fix:** the simple fix is to skip the first sample:
```yaml
train:
  skip_first_sample: true
```

Or reduce sample memory:
```yaml
sample:
  num_frames: 49   # half-length samples — smaller memory peak
  width: 640
  height: 384      # smaller resolution = less peak memory
```

Better to keep training resolution at production size and accept
smaller-resolution samples.

If sampling-OOM persists, consider `disable_sampling: true` for very
constrained hardware and rely on standalone inference scripts post-train.

---

## §4 — Motion LoRA doesn't generalize

**Symptom:** in samples, the motion fires beautifully on training-
distribution subjects (rocks, sculptures) but produces weak / no motion
on far-OOD subjects (people, cars, animals).

**Root cause:** monolithic-content dataset. If every training clip
shows the same SUBJECT FAMILY doing the same MOTION, the LoRA learns
motion-on-that-subject-family, not motion-as-abstract-pattern.

**This is NOT a hyperparameter problem.** Don't bump rank, lr, or
steps. The fix isn't there.

**Real fixes:**
1. **Accept the limitation.** Motion LoRAs on monolithic data work as
   "this exact motion on this exact subject family." That can be the
   desired behavior.
2. **Add subject variety to the dataset.** Clips of the motion applied
   to different subject types is the only way to get true generalization.
3. **Don't bump rank to "fix" this.** Higher rank gives the LoRA more
   capacity to memorize subject specifics, which makes the problem
   *worse*. Rank 32 (intentional low) is the right call for monolithic
   data.

For a melt-motion dataset (96 clips, all rock formations doing the same
melt-merge), motion fires strongly on adjacent organic forms but not on
people. That's the realistic ceiling.

---

## §5 — Style+motion trigger overrides

**Symptom:** in style+motion samples, "a person, [trigger]" produces a
trained-aesthetic subject (rock formation, etc.), not a person. The
trigger seems to override the subject prompt.

**Root cause:** **expected behavior.** Style+motion LoRAs are
deliberately opinionated. The trigger encodes the visual signature
plus motion plus subject family. Prompting a different subject doesn't
override the trigger — it just adds a weak signal that the strong
trigger ignores.

If you want subject to remain promptable, use **motion-only** mode
instead (lower rank, captions describe subject, trigger only encodes
motion). The two configs serve different purposes; pick based on what
you want at inference.

---

## §6 — Shape mismatch at first batch

**Symptom:** training launches, completes data loading, then crashes
at the first forward pass with a tensor shape mismatch.

**Root cause:** `(num_frames - 1) % 4 == 0` violation. Wan22 has a
4-frame VAE temporal stride.

**Fix:** snap to nearest valid value:
- 80 → 81 (most common)
- 60 → 61 or 57
- 100 → 101 or 97

See `ai-toolkit-dataset-diagnostics` §9 for the full diagnosis.

---

## §7 — I2V conditioning shape error

**Symptom:** I2V config crashes at first batch with a shape mismatch
in the conditioning input path.

**Root cause:** `arch:` and `name_or_path:` mismatch. T2V arch with
I2V checkpoint (or vice versa) produces shape errors because the
conditioning path is different between variants.

**Fix:** verify both:
```yaml
model:
  arch: "wan22_14b_i2v"
  name_or_path: "ai-toolkit/Wan2.2-I2V-A14B-Diffusers-bf16"
```

Both must match. The `arch: wan22_14b` (no `_i2v`) is for T2V only.

---

## §8 — uint4 quantize fails to load

**Symptom:** 24GB config crashes at model load with an error about the
quantization adapter or HuggingFace.

**Root cause:** the uint4 path requires the Accuracy Recovery Adapter
(ARA) to be downloaded. AI Toolkit pulls it given the qtype string,
but the pull can fail.

**Fix sequence:**

1. **Verify the qtype string is exactly correct.** The pipe `|`,
   model name, and `.safetensors` extension all matter:
   ```yaml
   qtype: "uint4|ostris/accuracy_recovery_adapters/wan22_14b_t2i_torchao_uint4.safetensors"
   ```

2. **Verify HF_TOKEN is set:**
   ```bash
   echo $HF_TOKEN | head -c 10
   ```

3. **Verify network is up** — try fetching the ARA manually:
   ```bash
   huggingface-cli download ostris/accuracy_recovery_adapters \
     wan22_14b_t2i_torchao_uint4.safetensors
   ```

4. **If still failing:** download the ARA file manually and use the
   local path:
   ```yaml
   qtype: "uint4|/local/path/to/wan22_14b_t2i_torchao_uint4.safetensors"
   ```

---

## §9 — Trigger never fires at inference

**Symptom:** training appeared to complete normally, but at inference
the trigger word produces base Wan22 output. The LoRA seems to have
learned nothing.

**Diagnose:** see `ai-toolkit-dataset-diagnostics` §12 for the full
decision tree (caption_ext mismatch / stale cache / leak). Wan22-specific
add-ons:

### Cause A: text encoder cache predates current captions

If you previously trained on this dataset with different captions and
`cache_text_embeddings: true`, the cached embeddings may be stale.
Wan22's heavy reliance on cached text embeddings makes this more
impactful than on Klein.

**Fix:** delete cache directories near the dataset:
```bash
find /your/dataset/path -type d -name '*cache*' -exec rm -rf {} +
find /your/dataset/path -type d -name '*embedding*' -exec rm -rf {} +
```

### Cause B: trained motion-only and prompted as if style+motion

If you trained a motion-only LoRA (which expects subject in the prompt)
but at inference are using minimal trigger-only prompts, you'll see
weak/empty results because the captions described subject — and the
trigger ALONE doesn't carry it.

**Fix:** at inference, motion-only LoRAs need subject in the prompt:
```
"<subject> <motion>, [trigger]"
```

For style+motion (which encodes subject family), trigger alone works:
```
"[trigger]"
```

Match inference prompt structure to the sub-mode you trained.

---

## §10 — Sample videos look like fast-forward

**Symptom:** sample videos play but motion looks unnaturally rushed,
choppy, or fast-forwarded.

**Root cause:** temporal compression mismatch between training and
inference. The LoRA was trained on source clips that were too long for
the 81-frame inference window, so it learned a sped-up version of the
motion.

**Fix:** see `video-lora-dataset-prep` and its frame-math cheatsheet.
Specifically: the temporal compression ratio should be ≤2× for abstract
motion, ≤1× for realistic motion. If you trained on 60s sources at
`num_frames: 81`, you compressed 12×, which produces fast-forward
output.

**Solution:** chunk source clips to match inference length (or use
ffmpeg `setpts=PTS/N` to speed up sources before training so motion fits
the 5s window naturally). Retrain.

---

## §11 — caption_dropout_rate silently disabled

**Symptom:** you set `caption_dropout_rate: 0.05` expecting some caption
dropout, but the LoRA's behavior matches what `caption_dropout_rate: 0.0`
would produce. No bleed mitigation, behavior identical.

**Root cause:** `cache_text_embeddings: true` silently disables
caption dropout in the data loader (see `data_loader_mixins.py:386`).
Wan22 production configs always use `cache_text_embeddings: true`, so
caption dropout has been silently disabled the whole time.

**Fix:** explicitly set `caption_dropout_rate: 0.0` in your config.
Makes the YAML match actual behavior, prevents future confusion.

If you genuinely want caption dropout on Wan22, you'd need to disable
text embedding caching, which requires more VRAM and may not fit. The
trade-off is rarely worth it; just set dropout to 0.0 and use other
anti-bleed mechanisms (lower lr, DOP if applicable, smaller dataset).

---

## §12 — switch_boundary_every changes no effect

**Symptom:** you adjusted `switch_boundary_every: 10` to a different
value (5 or 20) expecting changed training dynamics, but training
samples look identical.

**Root cause:** `switch_boundary_every` controls how often the MOE
alternates between the high-noise and low-noise transformers during
training. In practice, values from 5 to 20 produce nearly indistinguishable
output for typical LoRA training.

The default of 10 is empirically tuned. Don't tune this knob unless
you have a specific reason — it's not a meaningful lever for fixing
training problems.

**If you wanted to tune training dynamics:** lr, rank, steps, and
caption discipline are the real levers.
