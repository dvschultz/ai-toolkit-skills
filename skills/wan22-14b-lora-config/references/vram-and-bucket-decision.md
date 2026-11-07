# Wan 2.2 VRAM & bucket decision tree

The OOM landscape on Wan22 is more complex than image-only LoRAs because
of `batch_size: 1` + 81 frames + MOE (two transformers) + bucket variation.

This doc is the decision tree for which `quantize` / `resolution` /
`low_vram` settings fit a given VRAM budget.

## The variables

```
total_vram_used  ≈  base_model_weights
                  + activation_memory (frames × resolution × rank × MOE_load)
                  + optimizer_state (AdamW8bit at rank R is ~R × params)
                  + text_encoder (in VRAM unless cache_text_embeddings)
                  + buffer
```

Knobs that reduce memory:
- `quantize: true` (qfloat8) — cuts transformer weights ~50%
- `quantize: true` (uint4 + ARA) — cuts transformer weights ~75%, requires ARA adapter
- `quantize_te: true` (qfloat8) — cuts text encoder ~50%
- `cache_text_embeddings: true` — moves TE entirely out of training loop
- `low_vram: true` — alternates MOE transformer loading (slower but ~50% memory at MOE level)
- Smaller `resolution` buckets — quadratic activation memory savings
- Lower `network.linear` rank — linear savings on optimizer state
- Lower `num_frames` — linear savings on activation memory

Knobs that aren't optional:
- `gradient_checkpointing: true` — required for video at any VRAM
- `cache_text_embeddings: true` — required for video at any VRAM (unless
  using `unload_text_encoder`)

## Decision tree

### 95GB VRAM (H100, Colab G4-class)

```
                                     ┌─ rank ≤ 64
                                     │  → quantize: false
                                     │     resolution: [512, 720]
              ┌── video-style ───────┤     fits (morph-style T2V baseline)
              │                      │
              │                      └─ rank 96+ at 720
              │                         → quantize: true (qfloat8)
              │                            (untested, likely needed)
              │
   95GB ──────┼── motion or style+motion
              │     → quantize: true (qfloat8)   ← required at 720, v1 OOM'd unquantized
              │       resolution: [512, 720]
              │       fits at rank 32
              │
              ├── style+motion at rank 64
              │     → quantize: true (qfloat8)
              │       resolution: [512]   ← single bucket, 720 OOM'd at rank 64
              │       fits (melt-motion v2 pattern)
              │
              └── i2v
                    → same as video-style for the corresponding sub-mode
```

### 80GB VRAM (A100-80GB)

Always use `quantize: true` at 80GB.

```
              ┌── video-style at rank 64
              │     → quantize: true (qfloat8)
              │       resolution: [512, 720]
              │       fits comfortably
              │
              ├── motion-only at rank 32
   80GB ─────┤     → quantize: true (qfloat8)
              │       resolution: [512, 720]
              │       fits comfortably
              │
              └── style+motion at rank 64
                    → quantize: true (qfloat8)
                      resolution: [512]   ← single bucket
                      fits
```

### 48GB VRAM (A6000, etc.)

Marginal for video. Often crashes mid-run on memory spikes.

```
              ┌── single-frame image mode (num_frames: 1)
              │     → quantize: true (qfloat8) at rank 32
              │       resolution: [512, 768, 1024]
              │       fits
   48GB ─────┤
              └── video at 81 frames
                    → quantize: true (uint4 + ARA), low_vram: true
                      resolution: [512] only
                      rank 32 only
                      ⚠️ marginal — may crash on activation spike
                      Recommend renting 80GB+ hardware instead
```

### 24GB VRAM (3090, 4090)

Image mode only. Use the dedicated 24gb config template.

```
   24GB ─── single-frame image mode
              → quantize: true (uint4 + ARA)
                qtype_te: qfloat8
                low_vram: true
                cache_text_embeddings: true (or unload_text_encoder, mutually exclusive)
                resolution: [512, 768, 1024]
                rank 32
                fits (this is the 24gb starter config)
```

## Anti-OOM playbook

When you OOM, apply fixes in this order until it fits:

1. **`quantize: true` with `qfloat8`** — first, easiest, ~50% transformer
   memory savings, negligible quality cost.
2. **Drop the largest bucket** — if `[512, 720]` OOMs, try `[512]`.
   Trains everything at lower res but fits.
3. **`low_vram: true`** — alternates MOE transformer loading. Slower
   (more GPU↔CPU traffic) but cuts MOE memory in half.
4. **Lower rank** — drop from 64 to 32. Loses LoRA capacity but trains.
5. **Drop to `quantize: true` with uint4 + ARA** — biggest savings,
   requires the ARA adapter. Quality loss is real but still good for
   most LoRAs.
6. **Drop to image mode** (`num_frames: 1`) — last resort, you're no
   longer training a video LoRA.

## Why these specific defaults

### Why `quantize: false` for 95GB video-style at rank 64

The morph-style T2V config uses `quantize: false` at 95GB and fits. The
unquantized transformer has the highest fidelity, and at 95GB it fits
without quantization for moderate buckets (`[512, 720]`). Quantizing
when you don't need to costs quality for nothing.

### Why `quantize: true` for 95GB motion-only at rank 32

The melt-motion v1 config OOM'd at the same VRAM with quantize off, even
at rank 32. The MOE doubling (two transformers loaded) plus 81-frame
activation memory at 720 buckets pushed past 95GB. `quantize: true`
fixed it.

The motion config uses LOWER rank (32) but is on the same buckets. The
extra memory has to come from somewhere — the MOE is the difference,
and that's not a knob you can turn off (both transformers must train).

### Why `[512]` single bucket for 95GB style+motion at rank 64

Combined style+motion at rank 64 with quantize:true STILL OOM'd at the
720 bucket. The extra LoRA capacity (rank 64 vs 32) plus MOE plus 720
activations exceeded available memory. Dropping to single 512 bucket
trains all clips at one resolution and fits.

If your source clips are all the same resolution (e.g., all 1080p
chunked), they all bucket the same anyway — single bucket is no loss.
If your source is heterogeneous (480p, 720p, 1080p mixed), you may
prefer to pre-resize all clips to 720p or lower before training so a
single 512 bucket isn't downsampling some too aggressively.

### Why `low_vram: true` for 24GB only

At 24GB, every spare megabyte matters. low_vram trades training speed
for memory by alternating the MOE transformers in/out of VRAM. At 80GB+,
you have memory to spare and the speed cost isn't worth it.

## Verifying VRAM use

After training starts, watch:
```bash
nvidia-smi -l 5
```

Note the steady-state and peak VRAM during the first save (step 250) —
that's usually the VRAM peak. If you're under 90% of available, you can
relax constraints (e.g., bump rank, unquantize, larger buckets).

If you're at 95%+ and want headroom for safety, apply the next anti-OOM
step from the playbook.
