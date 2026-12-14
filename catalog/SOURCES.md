# Where the catalog and pricing numbers come from

Every price or speed the app uses for an estimate or a cap, with its source and
the date it was read. **Placeholder** means the number could not be confirmed
from a public source; the reason is given. Update the date when you re-check a
row.

## Gemini (`web/src/lib/gemini-pricing.ts`)

- Source: Gemini Developer API pricing, paid tier, "Standard" tab.
  https://aistudio.google.com/docs/pricing, read 2026-11-04. The old URL,
  https://ai.google.dev/gemini-api/docs/pricing, 301-redirects there.
- The gateway calls `generativelanguage.googleapis.com` (`GEMINI_UPSTREAM_URL`),
  so these are the Developer API prices. Vertex AI pricing does not apply.
- All prices are USD per 1M tokens. Input is text/image/video; output includes
  thinking tokens.

| Model | Used by | Input | Output | Status |
|---|---|---|---|---|
| `gemini-3.1-pro-preview` | captioning, register judge, review quality mode (default everywhere) | $2.00 (prompt ≤200k tokens), $4.00 (>200k) | $12.00 (≤200k), $18.00 (>200k) | Verified. Was the placeholder $2 / $12 with no long-context tier; the tier is now billed (D24). |
| `gemini-3.1-flash-lite` | review fast mode | $0.25 | $1.50 | Verified. **Changed** from the placeholder $0.10 / $0.40. |
| `gemini-3-flash-preview` | first fallback the captioner templates offer for `--model` | $0.50 | $3.00 | Verified, newly listed. The page calls it "our legacy Flash model". |
| `gemini-4-argon` | no stage; listed because the gateway forwards any model name | $2.00 through 2026-11-30, **$4.00 from 2026-12-01** | $10.00, **$20.00 from 2026-12-01** | Verified. Listed at the December rate. |
| `gemini-2.5-pro`, `gemini-2.5-flash` | other template fallbacks; CP-32's stall fallback | $1.50 / $10.00 ($2.50 / $15.00 over 200k) and $0.30 / $2.50 | | Listed at the higher of each model's own rate ($1.25 / $10.00 and $0.30 / $2.50) and the rate it routes to. Both are deprecated: from 2026-12-01 `gemini-2.5-pro` routes to `gemini-3.8-flash` ($0.75 / $3.75 through 2026-12-31, then $1.50 / $7.50) and `gemini-2.5-flash` to `gemini-3.5-flash-lite` ($0.30 / $2.50). The routed rates are from third-party write-ups (morphllm.com/gemini-api-pricing, datastudios.org, read 2026-11-07); confirm on Google's page. Before they were listed they billed at the $4 / $120 fallback, ~40x a real flash caption. |
| any other model | (`FALLBACK`) | $4.00 | $120.00 | The highest input rate and the highest output rate of any model on the page on 2026-11-04: $4 for long-context pro and argon, $120 for `gemini-3-pro-image` image output. |

Not modelled, and why each is safe for the cap:
- **Context-cache discounts.** `promptTokenCount` includes cached tokens, and
  they are billed at the full input rate. This over-counts.
- **Audio input rates** (higher on the flash models). No stage tool sends audio.
- **Grounding with Google Search.** No stage tool turns it on.

## Assistant model prices (`web/src/lib/llm-pricing.ts`)

Used only for the admin page's estimate of what the platform's own Anthropic and OpenAI keys
spend per account. They gate nothing. All prices are USD per 1M tokens, standard tier.

- Anthropic: the claude-api reference bundled with Claude Code, model table cached
  2026-11-03, read 2026-11-22. Cache writes cost 1.25x the input rate with the 5-minute
  lifetime and 2x with the 1-hour lifetime. The cache read rate is per model.
- OpenAI: https://developers.openai.com/api/docs/pricing (the old platform.openai.com URL
  301-redirects there), Standard table, read 2026-12-08 (first read 2026-11-22). Long context is
  ">272K input tokens": input and cache rates double and output is 1.5x, for the whole request
  (the model pages, e.g. https://developers.openai.com/api/docs/models/gpt-6.2-sol).
- OpenAI cache writes: https://developers.openai.com/api/docs/guides/prompt-caching, read
  2026-12-08. From GPT-5.6 on, a write costs 1.25x input with the default 30-minute lifetime
  and 2.5x with 12 hours (the "30m write" and "12h write" columns of the pricing table). The
  app never sets a lifetime, so it pays the 30-minute rate. The response reports written tokens
  as `input_tokens_details.cache_write_tokens`, inside `input_tokens`. The 2026-11-22 reading
  recorded no cache-write charge; that was wrong for every OpenAI model listed here.
- OpenAI ids and effort levels: https://developers.openai.com/api/docs/models and the model
  pages, read 2026-12-08. GPT-6.2 Astra and GPT-6.2 Sol take low, medium, high, xhigh and max
  and reject none; GPT-6 Luna takes none to max. No newer Luna is listed (the gpt-6.1-luna and
  gpt-6.2-luna pages are 404). No dated snapshot is listed for the 6.2 models. The
  deprecations page lists none of the GPT-6 models.

| Model | Input | Cache read | Output | Long context |
|---|---|---|---|---|
| `claude-fable-5-2` | $8.00 | $0.20 | $40.00 | none |
| `claude-opus-5-5` | $4.00 | $0.20 | $20.00 | none |
| `claude-sonnet-5-5` | $2.00 | $0.10 | $10.00 | none |
| `claude-haiku-5-5` | $0.10 | $0.01 (0.1x) | $0.50 | prompt over 100K tokens: $0.50 / $0.05 / $2.50 |
| `gpt-6.2-astra` | $8.00 | $0.40 (0.05x) | $40.00 | over 272K input: $16.00 / $0.80 / $60.00 |
| `gpt-6.2-sol` | $2.00 | $0.10 (0.05x) | $10.00 | over 272K input: $4.00 / $0.20 / $15.00 |
| `gpt-6-luna` | $0.10 | $0.01 (0.1x) | $0.50 | over 272K input: $0.20 / $0.02 / $0.75 |
| `gpt-6-astra` (retired, priced for old usage) | $10.00 | $1.00 (0.1x) | $50.00 | over 272K input: $20.00 / $2.00 / $75.00 |
| `gpt-6.1-sol` (retired, priced for old usage) | $2.00 | $0.10 (0.05x) | $10.00 | over 272K input: $4.00 / $0.20 / $15.00 |
| any other model (`FALLBACK_PRICE`) | $20.00 | $2.00 | $75.00 | The highest listed rates, so an estimate is never low; cache writes at 1.25x / 2.5x input, OpenAI's. The admin page counts these requests. |

The Haiku 5.5 cache read rate is not listed on its own in the reference; 0.1x input is the
general rule it states. Fast mode, the Batch API and data-residency surcharges are not
modelled: the app uses none of them.

## RunPod GPU rates (`catalog/models.json` `gpus[].hourlyUsd`)

- `scripts/remote/pod.py` provisions with `cloud_type="SECURE"`, so the catalog
  uses the Secure Cloud on-demand rate.
- Source: https://www.runpod.io/pricing ("Updated December 3, 2026") and each card's
  `/gpu-models/` page, read 2026-12-09; the two agreed on every card. Before that, read 2026-11-04.
  The 11-04 rates had gone stale: launch cards showed $1.79/h for an A100 SXM that billed $2.19/h.
  That list carries the Secure rates; Community rates appear only in the page's
  structured data.

| Alias | RunPod id (`pod.py`) | Secure $/h | Was (11-04) | Status |
|---|---|---|---|---|
| `A6000` | NVIDIA RTX A6000 | 0.69 | 0.59 | Verified |
| `RTX 6000 ADA` | NVIDIA RTX 6000 Ada Generation | 1.09 | 0.99 | Verified |
| `L40S` | NVIDIA L40S | 1.09 | 1.09 | Verified |
| `A100` | NVIDIA A100 80GB PCIe | 2.09 | 1.79 | Verified |
| `A100 SXM` | NVIDIA A100-SXM4-80GB | 2.19 | 1.79 | Verified; two prod pods were billed $2.19/h in Dec 2026 |
| `H100` | NVIDIA H100 80GB HBM3 (SXM) | 4.39 | 3.99 | Verified |
| `H200` | NVIDIA H200 | 5.29 | 5.29 | Verified |
| `MAXQ` | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | 2.69 | 2.49 | **Placeholder.** See below. |

Why MAXQ is still a placeholder:
- Neither runpod.io/pricing nor runpod.io/gpu-models/rtx-pro-6000 lists the
  Max-Q variant; `/gpu-models/rtx-pro-6000-max-q` is a 404.
- The RTX PRO 6000 page shows Secure $2.69/h and Community $1.69/h (2026-12-09; $2.49 on 11-04).
- A third-party tracker (computeprices.com/providers/runpod/gpus/rtx-pro-6000,
  2026-11-04) shows a Community listing linked as "RTX PRO 6000 MaxQ" at
  $1.64/h. I found no Secure Max-Q rate.
- The old $0.50 matches the vendored skill's "~$0.50/hr" (`ai-toolkit-remote-launch/SKILL.md:101`).
  The only third-party $0.50 I found is listed under Vast.ai, not RunPod.
- The catalog uses $2.69, the family's Secure rate, as an upper bound for this
  card (D24), and the launch gate shows its `placeholder` note next to the price.
  It bounds the MAXQ estimate only: a pod that falls back to a pricier card
  than the approved one is not checked against the approved rate (TASKS.md).
- To replace it: read the Secure rate for the Max-Q in the RunPod console's
  deploy page, which needs an account.

Fallback cards that are not catalog entries (`H100 NVL`, `H100 PCIE`, `L40`)
are only fallback ids; their rates are not used by the estimate. For reference,
on 2026-11-04 they were $3.19, $2.89 and $0.82 Secure.

`mocks/src/runpod.ts` keeps its own fixed `costPerHr` table. The cards the
catalog lists use the catalog's rates, so the gate and the mock's
`pod.provisioned` message agree in e2e; the other ids are mock values.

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
| `qwen-image-2.1` | 2.3 | Measured on H100 (`knowledge/training-lessons.md` MF-17, L2035) |
| `qwen-image-edit-2511` | 3.1 | Measured on H100 (MF-17, L2035) |
| `flux2-klein-9b` | 3.5 | Placeholder: no public H100 figure |
| `flux2-klein-4b` | 2.0 | Placeholder: no public H100 figure |
| `flux3-klein` | 1.2 | Measured on H100 SXM over several style runs (2026-11): 0.72-0.77 s/step of training, 1.15-1.24 s/step including samples every 250 steps (13-17 prompts), so 1.2 covers the samples the estimate has no term for. A 1536 px bucket roughly doubles it (1.6 s/step training). Memory (`minVramGb` 40/40): 26.7-27.8 GB peak at 1024 px unquantized on Colab G4 and A100 40 GB, where a full 3000-step run finished; never logged on RunPod. 8-bit only in 200-step L4 tests, so the quantized floor is not lowered further (D36). |
| `flux2-dev` | 5.0 | Placeholder: no public H100 figure |
| `qwen-image` | 3.0 | Placeholder: no public H100 figure (the 5090 anecdote above is a different card and setup) |
| `zimage-base` | 1.8 | Placeholder: no public H100 figure |
| `chroma` | 2.5 | Placeholder: no public H100 figure |
| `krea2` | 3.5 | Placeholder: no public H100 figure |
| `flux1-kontext-dev` | 3.0 | Placeholder: no public H100 figure |
| `wan22-14b-t2v` | 9.0 | Placeholder: no public H100 figure; video step time depends heavily on frame count |
| `minimax-h3` | 24.5 | Measured on an H200, not an H100 (2026-12-13, one run: 59 clips, 1024x576, 107 frames, batch 1): 20.8 s/step, divided by the H200's placeholder `speedFactor` 0.85. Was 21.0 from an earlier H200 run's ~18 s/step (training-lessons LA-15), which predicted 17.9 s/step for this run. Memory on the same run: 70.8 GB while training, 50.5 GB while sampling, one 94 GB reading during model load on the 143 GB card; `minVramGb` (80/80) is unchanged, and whether an 80 GB card gets through the load is not known. |
| `sdxl` | 1.0 | Placeholder: no public H100 figure |

`speedFactor` (time multiplier relative to H100: MAXQ 1.3, A6000 2.2, RTX 6000
Ada 1.7, L40S 1.6, A100 1.6, A100 SXM 1.5, H100 1.0, H200 0.85) is a
**placeholder** for every card. The only public source is the vendored skill's
qualitative tiers (`ai-toolkit-remote-launch/SKILL.md:98-102`: H100/H200
"~1.5–2× A100 training throughput"; MAXQ "the slowest of these"). The A100
factors fall inside that range. No per-card ai-toolkit benchmark was found.

## Sampling time and the assistant's reviews (D49)

Both are constants in `web/src/lib/estimate.ts`, measured on one real run
(2026-12-12: Qwen-Image-Edit 2511, 3,000 steps, A100 80 GB SXM, 1024 px, 5 samples of 25 steps every 250 steps).

- `SAMPLE_STEP_FACTOR` (0.45): one denoising step of a sample as a share of a training step. A sample took
  52.6 s (from the sample files' timestamps) while a training step took 4.4 s. The run made 13 batches, 57
  minutes in all, which the estimate left out. A placeholder for every other model, like the training speeds.
  With the term, that run's estimate is 5.57 h / $12.20 against 4.93 h / $10.83 billed (4.62 h / $10.13
  without it): `warmingHours` (0.75) was covering part of the sampling, and that run's start-up took about
  15 minutes. `warmingHours` was not lowered on one fast download.
  `runner/src/mcp/tools/config.ts` holds the same number for `gpu_options` (a test keeps them equal).
  A model can carry its own share in the catalog file (`sampleStepFactor`), which both estimates use
  in place of 0.45. `minimax-h3` has 0.13, measured on 2026-12-13 on an H200 (the run in the speed
  table above): a 107-frame 1024x576 test clip of 28 sample steps took 76 s (2.7 s a sample step)
  while a training step took 20.8 s. Its 7 batches of 7 clips took about 63 minutes; the estimate
  gives 62 on the H200. The 0.45 gave 184 minutes for that card and 324 for the A100 SXM: the
  launch card's sentence quotes the sampling time of the card it recommends (the cheapest total,
  here the A100 SXM), whichever card is then picked, and it said 324. Why H3's share is lower was
  not looked into. The other video model (`wan22-14b-t2v`) keeps the 0.45 placeholder.
- `REVIEW_USD_OPUS` (0.95): what one look at a new sample batch cost on Claude Opus 5.5 at High effort:
  11 reviews took the run's platform spend from $6.85 after two to $14.61 after eleven, $0.86 to $1.08 each.
  Other models are scaled by output price. Effort and the number of samples are not modelled.

`warmingHours` (0.75) comes from the skill ("plus up to 1h warming",
`ai-toolkit-remote-launch/SKILL.md:221`). It was not re-measured.
