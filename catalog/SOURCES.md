# Where the catalog and pricing numbers come from

Every price or speed in `catalog/models.json`, and the Gemini prices behind the
captioning and review cost estimates, with its source and the date it was read. **Placeholder** means the number could not be confirmed
from a public source; the reason is given. Update the date when you re-check a
row.

## Gemini

- Source: Gemini Developer API pricing, paid tier, "Standard" tab.
  https://aistudio.google.com/docs/pricing, read 2026-11-04. The old URL,
  https://ai.google.dev/gemini-api/docs/pricing, 301-redirects there.
- The scripts call `generativelanguage.googleapis.com` with a direct API key,
  so these are the Developer API prices. Vertex AI pricing does not apply.
- All prices are USD per 1M tokens. Input is text/image/video; output includes
  thinking tokens.

| Model | Used by | Input | Output | Status |
|---|---|---|---|---|
| `gemini-3.1-pro-preview` | captioning, register judge, review quality mode (default everywhere) | $2.00 (prompt ≤200k tokens), $4.00 (>200k) | $12.00 (≤200k), $18.00 (>200k) | Verified. |
| `gemini-3.1-flash-lite` | review fast mode | $0.25 | $1.50 | Verified. |
| `gemini-3-flash-preview` | first fallback the captioner templates offer for `--model` | $0.50 | $3.00 | Verified. The page calls it "our legacy Flash model". |
| `gemini-4-argon` | not used by default; any model name can be passed with `--model` | $2.00 through 2026-11-30, **$4.00 from 2026-12-01** | $10.00, **$20.00 from 2026-12-01** | Verified. Listed at the December rate. |
| `gemini-2.5-pro`, `gemini-2.5-flash` | other template fallbacks | $1.25 / $10.00 (≤200k) and $0.30 / $2.50 | | Both are deprecated; from 2026-12-01 their requests route to `gemini-3.8-flash` and `gemini-3.5-flash-lite` and bill at those rates. |

Not counted in these rates:
- **Context-cache discounts.** `promptTokenCount` includes cached tokens, and
  they are billed at the full input rate, so an estimate over-counts.
- **Audio input rates** (higher on the flash models). The scripts send no audio.
- **Grounding with Google Search.** The scripts don't turn it on.

## RunPod GPU rates (`catalog/models.json` `gpus[].hourlyUsd`)

- `scripts/remote/pod.py` provisions with `cloud_type="SECURE"`, so the catalog
  uses the Secure Cloud on-demand rate.
- Source: https://www.runpod.io/pricing, the rendered pod list, read 2026-11-04.
  That list carries the Secure rates; Community rates appear only in the page's
  structured data.

| Alias | RunPod id (`pod.py`) | Secure $/h | Was | Status |
|---|---|---|---|---|
| `A6000` | NVIDIA RTX A6000 | 0.59 | 0.49 | Verified |
| `RTX 6000 ADA` | NVIDIA RTX 6000 Ada Generation | 0.99 | 0.77 | Verified |
| `L40S` | NVIDIA L40S | 1.09 | 0.82 | Verified |
| `A100` | NVIDIA A100 80GB PCIe | 1.79 | 1.39 | Verified |
| `A100 SXM` | NVIDIA A100-SXM4-80GB | 1.79 | 1.49 | Verified |
| `H100` | NVIDIA H100 80GB HBM3 (SXM) | 3.99 | 3.29 | Verified |
| `H200` | NVIDIA H200 | 5.29 | 3.79 | Verified |
| `MAXQ` | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | 2.49 | 0.50 | **Placeholder.** See below. |

Why MAXQ is still a placeholder:
- Neither runpod.io/pricing nor runpod.io/gpu-models/rtx-pro-6000 lists the
  Max-Q variant; `/gpu-models/rtx-pro-6000-max-q` is a 404.
- The RTX PRO 6000 page shows Secure $2.49/h and Community $1.69/h.
- A third-party tracker (computeprices.com/providers/runpod/gpus/rtx-pro-6000,
  2026-11-04) shows a Community listing linked as "RTX PRO 6000 MaxQ" at
  $1.64/h. I found no Secure Max-Q rate.
- The old $0.50 matches the remote-launch skill's "~$0.50/hr" (`skills/ai-toolkit-remote-launch/SKILL.md`).
  The only third-party $0.50 I found is listed under Vast.ai, not RunPod.
- The catalog uses $2.49, the family's Secure rate, as an upper bound so a
  cost estimate can't run low.
- To replace it: read the Secure rate for the Max-Q in the RunPod console's
  deploy page, which needs an account.

Fallback cards that are not catalog entries (`H100 NVL`, `H100 PCIE`, `L40`)
are only fallback ids; their rates are not in the catalog. For reference,
on 2026-11-04 they were $3.19, $2.89 and $0.82 Secure.

## Training speed (`secPerStepH100`, `gpus[].speedFactor`)

**All placeholders except the two MF-17 rows below.** On 2026-11-04 I ran three
web searches for public ai-toolkit seconds-per-step figures on H100 and the
other catalog cards. None returned one with a stated GPU, resolution and batch
for a catalog model on a catalog card. What the searches returned:
- *ai-toolkit LoRA training H100 s/it Flux 1024*: setup guides with no step
  timings (RunComfy's ai-toolkit guides; the Paperspace/DigitalOcean "fine-tune
  FLUX on an H100" tutorial). Civitai's Flux 1 recipe gives per-epoch time on an
  unstated GPU.
- *ostris ai-toolkit Qwen-Image LoRA speed H100/A100/RTX 6000*: RunComfy and
  Replicate trainer pages with no timings. One community post (kombitz.com,
  fetched) says "about 2 hours for 2000 steps on my RTX 5090", about 3.6 s/step,
  with resolution and batch not stated. That is not a catalog card.
- *ostris ai-toolkit "s/it" H100* on github.com: ostris/ai-toolkit issues about
  slowdowns, mostly from layer offloading or regressions (#758 LTX-2,
  #848 offloading, #1066 Chroma ~4–6 s/it on an unstated card, #504 spilling
  into shared RAM). Also consumer-card figures (RTX 5090, RTX 4090) from a
  tutorial and from a third-party fork. None is an H100 or a catalog card with
  a stated setup.

I did not read the ostris/ai-toolkit README or its Discord.

Speeds depend on resolution buckets, batch, rank, quantization, gradient
checkpointing and sampling cadence, so a number from a different setup would
not be better than the current guess. The way to verify is a short timed run
per model on an H100 with the proven template. That is a paid RunPod run, so
it was not done here.

| Model | secPerStepH100 | Status |
|---|---|---|
| `qwen-image-2.1` | 2.3 | Measured on H100 (`knowledge/training-lessons.md` MF-17) |
| `qwen-image-edit-2511` | 3.1 | Measured on H100 (MF-17) |
| `flux2-klein-9b` | 3.5 | Placeholder: no public H100 figure |
| `flux2-klein-4b` | 2.0 | Placeholder: no public H100 figure |
| `flux2-dev` | 5.0 | Placeholder: no public H100 figure |
| `qwen-image` | 3.0 | Placeholder: no public H100 figure (the 5090 anecdote above is a different card and setup) |
| `zimage-base` | 1.8 | Placeholder: no public H100 figure |
| `chroma` | 2.5 | Placeholder: no public H100 figure |
| `krea2` | 3.5 | Placeholder: no public H100 figure |
| `flux1-kontext-dev` | 3.0 | Placeholder: no public H100 figure |
| `wan22-14b-t2v` | 9.0 | Placeholder: no public H100 figure; video step time depends heavily on frame count |
| `sdxl` | 1.0 | Placeholder: no public H100 figure |

`speedFactor` (time multiplier relative to H100: MAXQ 1.3, A6000 2.2, RTX 6000
Ada 1.7, L40S 1.6, A100 1.6, A100 SXM 1.5, H100 1.0, H200 0.85) is a
**placeholder** for every card. The only public source is the remote-launch skill's
qualitative tiers (`skills/ai-toolkit-remote-launch/SKILL.md`: H100/H200
"~1.5–2× A100 training throughput"; MAXQ "the slowest of these"). The A100
factors fall inside that range. No per-card ai-toolkit benchmark was found.

`warmingHours` (0.75) comes from the skill ("plus up to 1h warming",
`skills/ai-toolkit-remote-launch/SKILL.md`). It was not re-measured.
