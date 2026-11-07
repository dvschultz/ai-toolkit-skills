# Troubleshooting the sample review

Covers `scripts/review_samples_gemini.py` (the Gemini wide pass) and the misreads the SKILL.md hard constraints guard against. Run the script from the repo root with the captioning venv active (`source .venv-captioning/bin/activate`).

## Script exits before analyzing anything

| Message | Cause | Fix |
|---|---|---|
| `Set GEMINI_API_KEY (or GOOGLE_API_KEY) before running.` | Neither variable is set. | Export the key, or put `GEMINI_API_KEY=...` in the repo-root `.env` (loaded automatically when `python-dotenv` is installed in the venv). An exported value wins over `.env`. |
| `Config not found: <path>` | `--config` path is wrong. | Point it at the run's YAML, usually `output/<run>/<run>.yaml`. |
| `Ground-truth file not found` / `Ground-truth file is empty.` | `--ground-truth` is required and must have text. | Write the dataset spec first (SKILL.md Step 3), then pass it. |
| `Samples folder not found: <path>` | The default is `<training_folder>/<config.name>/samples`, with `training_folder` read from the config (default `output`) and resolved against the current directory. | Run from the repo root, or pass `--samples-dir` explicitly (needed when the run was synced to another drive). |
| `No parseable samples in <path>` | No file matched the ai-toolkit sample name pattern. | Files must be `.jpg`, `.jpeg`, `.png` or `.webp` and named `<digits>__<9-digit step>_<prompt index>.<ext>`, e.g. `1718000000000__000001250_3.jpg`. Dotfiles are skipped. Renamed or re-exported samples will not match. |
| `Nothing to do. (Use --overwrite to redo.)` | Every sample is already in `sample_review.json`. | Expected on a re-run. Pass `--overwrite` to re-analyze. |

## Some images fail during the run

Each image gets up to 4 attempts, with waits of 2, 4 and 8 seconds between them. Any exception triggers a retry: rate limits (HTTP 429 / quota), server errors, timeouts, or a response that is not parseable JSON. Each request has a 120-second timeout, so a stalled connection raises and is retried instead of hanging.

After the last attempt the image is skipped, not written to the JSON, and listed at the end as `N images failed:` (first 10 shown with the error text). Because the output is re-run safe, running the same command again analyzes only the missing images.

- **Rate limits / quota (429, `RESOURCE_EXHAUSTED`):** lower `--workers` (default 4), switch to `--mode fast`, or cap a pass with `--limit N` and re-run to fill in the rest. A per-day quota will not recover within the retry window; wait or use a key with more quota.
- **Model not found (404) on every image:** the model id is wrong or unavailable to your key. `--mode` maps to `gemini-3.1-pro-preview` (quality) or `gemini-3.1-flash-lite` (fast); use those or the current latest equivalents via `--model`. The script's help notes that `flash-preview` ids return 404 on the v1beta API.
- **Everything fails with an auth error:** the key is invalid or lacks Gemini API access. Check which variable is set; `GEMINI_API_KEY` is read before `GOOGLE_API_KEY`.

## Image size and cost

Before sending, each image is downscaled so its longest side is at most `--max-side` pixels (default 1024; `0` disables). Most ai-toolkit samples are already at or below 1024, so this mainly matters for upscaled or 2K samples. Raising it increases token cost per image.

## Odd values in `sample_review.json`

- Fields the model omits or fills with an unexpected value are replaced with defaults (`n/a`, or `weak` for `subject_match`). Many `n/a` values across a run usually mean the model ignored the schema; re-run those images with `--overwrite` or a stronger `--mode`.
- A sample whose prompt index is beyond the config's prompt list is analyzed with an empty prompt and treated as a control prompt. Check that `--config` is the config the run actually used.
- A prompt is a control when it contains neither `[trigger]` nor the literal trigger word. If `trigger_word` is empty in the config, every prompt without `[trigger]` is a control.

## Misreads that have produced wrong picks

These are the patterns SKILL.md refers to:

- **High scores on a mode-collapsed checkpoint.** The wide pass rates each image alone, so a checkpoint that renders the same composition for every prompt can still score "strong". Compare the `composition` field across different prompts at the same step; near-identical descriptors for different prompts mean memorization.
- **Summary framing hides collapse.** A subagent or JSON summary such as "densest composite" read as a strength once when it was collapse. Summaries locate the candidate band; the finalists and their adjacent checkpoints must be inspected directly across the full prompt set.
- **Gradual control bleed.** Control-prompt drift often builds over several saves. Compare control samples from an early step against the final step, not only neighbouring steps.

## Merging checkpoints

`scripts/merge_loras.py` imports `torch`, which `.venv-captioning` does not include. Run it from the training venv, or install `torch` into the venv that runs it.
