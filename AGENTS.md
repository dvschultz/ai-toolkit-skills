# AGENTS.md

Instructions for coding agents (Claude Code, Codex CLI, Hermes Agent) working in this repo.

## What this repo is

AI Toolkit by Ostris (upstream: https://github.com/ostris/ai-toolkit, MIT license): a training suite for diffusion models, image and video. It supports LoRA, DreamBooth, full fine-tuning and sliders, and runs as a CLI or a web UI.

This copy adds agent skills under `skills/` that take a user from a folder of images or clips to a reviewed LoRA checkpoint: dataset checks, a model brief, config generation, Gemini captioning, a caption audit, training on a rented RunPod GPU, sample review, test renders on fal.ai and teardown. Setup for the helper scripts, API keys and each harness is in `SETUP.md`.

If the user wants to train a LoRA and has not named a stage, start with the `ai-toolkit-train` skill. It runs the other skills in order with a go/no-go gate between stages.

## Skills

The real files are in `skills/<name>/`. `.claude/skills/<name>` and `.agents/skills/<name>` are symlinks to them; edit `skills/<name>/`, never the links.

| Skill | Use it for |
|---|---|
| `ai-toolkit-train` | Orchestrator. Walks the full lifecycle (dataset check, brief, config, captions, audit, launch, monitor, review, teardown) with gates between stages. |
| `ai-toolkit-model-brief` | Turns what the user wants the model to do into `briefs/<project>-brief.md` before any model or config choice. |
| `ai-toolkit-lora-config` | Writes the training YAML for any supported base model. |
| `flux2-klein-lora-config` | FLUX.2 Klein 9B configs and Klein-specific failure modes. |
| `wan22-14b-lora-config` | Wan 2.2 14B video configs (style, motion, I2V, 24 GB image mode) and Wan-specific failure modes. |
| `ai-toolkit-gemini-captioner` | Per-dataset Gemini captioning scripts (character, style, motion, filename templates). |
| `style-vs-content-caption-auditor` | Audits captions for words that leak what the trigger should carry. |
| `style-lora-content-uniformity-caption-inversion` | Captioning rule for style datasets dominated by one recurring motif. |
| `ai-toolkit-dataset-diagnostics` | "No images found", crashes before step 0, stale caches, corrupt or rotated files. |
| `video-lora-dataset-prep` | Splitting clips and frame math for video LoRAs. |
| `synthetic-control-pair-qa` | Building and checking synthetic control images for paired edit LoRAs. |
| `dop-class-advisor` | Choosing `train.diff_output_preservation_class`. |
| `ai-toolkit-remote-launch` | Preflight, provision a RunPod pod, sync, launch (including multi-GPU). |
| `ai-toolkit-remote-monitor` | Watch a remote run, pull samples and checkpoints, drive review. |
| `ai-toolkit-remote-teardown` | Stop and terminate pods; confirm nothing is still billing. |
| `ai-toolkit-sample-reviewer` | Review training samples and pick a checkpoint. |
| `ai-toolkit-fal-inference` | Render a trained LoRA on fal.ai's hosted endpoints against custom prompts. |

Model-specific prompting skills (for example a Klein prompter) are not included. Where a skill mentions one, write the prompt directly.

### Reference data

- `knowledge/training-lessons.md`: lessons from past training runs, grouped by pipeline stage. Load only the section for the current stage; the file is about 200 KB. If a lesson contradicts a skill, follow the skill.
- `catalog/models.json`: base models (repo, `arch`, license, minimum VRAM, fal deploy base) and RunPod GPU rates. `catalog/SOURCES.md` dates each number. `catalog/templates/` holds config templates built from repeated successful runs (currently one: a Krea 2 style recipe from 12 runs).
- `config/examples/`: upstream example configs plus the exemplars the skills cite.

## Paths and how to run scripts

- Run every command from the repo root. Script paths such as `scripts/remote/cli.py` are relative to the repo root.
- Inside a skill, `references/...` and other relative file paths are relative to that skill's folder (`skills/<name>/`). Read them from there.
- Helper scripts run in the laptop venv: `.venv-captioning/bin/python <script>`. Don't use the system `python3`; it lacks the packages. If the venv is missing, point the user to `SETUP.md` §2.
- `scripts/merge_loras.py` needs `torch` and `safetensors` (`SETUP.md` §2).
- Secrets come from `.env` in the repo root (template: `.env.example`). Never print, log or commit key values. Check that a key is set with a presence test, not by echoing it.
- Working folders created on use and gitignored: `briefs/`, `runs/<run>/` (remote manifests), `output/<run>/` (checkpoints and samples).
- User configs go in `config/` or `config/examples/`. `config/examples/*` is gitignored except the listed upstream examples and exemplars, so a user's configs stay private by default.

## Actions that cost money

These bill the user's own accounts. State what will run and a cost estimate, then wait for the user to confirm before each one. Approval of one run does not cover a different one.

- RunPod: `scripts/remote/cli.py provision`, `up`, `launch`, `rescue`, or any pod creation. Pods bill per hour until terminated; a stopped pod still bills for storage. After a run, use `ai-toolkit-remote-teardown` and confirm nothing is left billing.
- Gemini: captioning batches (including `scripts/caption_videos_gemini.py` without `--dry-run`), caption audits that call the API, `scripts/review_samples_gemini.py`, `scripts/register_judge_gemini.py`, `scripts/make_controls_example.py --run` (Gemini image edits). Billed per token; a large dataset or a pro model adds up.
- fal.ai: `scripts/fal/inference.py`, `scripts/fal/h3_video_inference.py`. Billed per image or per second of video.

Free and safe to run without asking: `--help`, `preflight`, `status`, `watch --once`, dry runs, local dataset and caption checks.

Also confirm before anything destructive: `down --force`, deleting checkpoints or datasets, overwriting captions.

## Running AI Toolkit

```bash
python run.py config/my_config.yml
python run.py config/a.yml config/b.yml        # several configs in sequence
python run.py -r config/a.yml config/b.yml     # continue past failures
python run.py -n my_run config/my_config.yml   # replace the [name] tag
```

Web UI: `cd ui && npm run build_and_start` (port 8675; protect it with `AI_TOOLKIT_AUTH=<password>`). UI development: `cd ui && npm run dev`. Gradio LoRA trainer: `python flux_train_ui.py`.

Local training install (NVIDIA GPU only):

```bash
python3 -m venv venv && source venv/bin/activate
pip3 install --no-cache-dir torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu126
pip3 install -r requirements.txt
```

With the skills, training normally runs on a RunPod pod using the `ostris/aitoolkit` image, so the local install is optional.

Set `DEBUG_TOOLKIT=1` to enable `torch.autograd.set_detect_anomaly(True)`.

## Architecture

### Job system (`run.py` → `toolkit/job.py`)

Every run starts from a YAML or JSON config. The `job` key picks the class:

| `job` | Class | Purpose |
|---|---|---|
| `extension` | `ExtensionJob` | Main path; delegates to an extension named by `type` |
| `train` | `TrainJob` | Legacy training (sliders, VAE, ESRGAN) |
| `extract` | `ExtractJob` | Extract LoRA/LoCon from model diffs |
| `generate` | `GenerateJob` | Image generation |
| `mod` | `ModJob` | Modify or rescale models |

Most training uses `job: extension` with `type: "sd_trainer"`.

### Configs (`toolkit/config.py`)

- JSON, JSONC or YAML. Looked up in `config/` first, then as a path.
- `${ENV_VAR}` substitution and `[name]` tag replacement.
- Shape: `{ job: ..., config: { name: ..., process: [...] } }`.
- Process sections: `network` (type, rank, alpha), `train` (steps, lr, optimizer, dtype, batch size, gradient checkpointing), `model` (`name_or_path`, `arch`, quantization), `datasets` (folders, captions, resolution, caching), `save` (frequency, format), `sample` (prompts and cadence for progress samples).

### Extensions and models

- Extensions are discovered in `extensions/` (user) and `extensions_built_in/`. Each package exposes `AI_TOOLKIT_EXTENSIONS`; an extension's `uid` is the config `type`.
- Main trainer: `extensions_built_in/sd_trainer/SDTrainer.py`, built on `jobs/process/BaseSDTrainProcess.py` (dataset loading, optimizer, training loop, sampling, checkpoints).
- Models register through `AI_TOOLKIT_MODELS`; `ModelConfig.arch` selects the class, with `toolkit/stable_diffusion_model.py` as the fallback. Newer models live in `extensions_built_in/diffusion_models/` (Flux2, Wan2.2, Qwen, Chroma, HiDream, LTX2 and others), each with a README for arch flags.

### Key modules in `toolkit/`

- `config_modules.py`: config dataclasses (`ModelConfig`, `TrainConfig`, `NetworkConfig`, `SaveConfig`, `SampleConfig`, `DatasetConfig`).
- `data_loader.py`, `dataloader_mixins.py`: bucketing, latent caching, captions.
- `lora_special.py`, `lycoris_special.py`: network implementations.
- `optimizer.py`, `sampler.py`, `saving.py`, `accelerator.py`, `ema.py`.

### Other parts

- `ui/`: Next.js app (TypeScript, Tailwind, Prisma) that manages jobs through the same config system.
- `docker-compose.yml`: mounts the HF cache, datasets, output and config; exposes port 8675.
- `scripts/remote/`: the RunPod control plane the remote skills wrap. Its `README.md` is the reference for subcommands, exit codes and the agent polling loop.
- `scripts/fal/`: fal.ai inference helpers.
- `testing/`: script-based checks (`testing/test_*.py`).

## Environment variables

- `HF_TOKEN`: Hugging Face token for gated models.
- `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), `FAL_KEY`, `RUNPOD_API_KEY`, `RUNPOD_STOP_API_KEY`: see `SETUP.md` §3.
- `AITK_OUTPUT_BASE`, `AITK_REMOTE_IMAGE`, `AITK_ACCELERATE_ARGS`: optional remote-run settings.
- `DEBUG_TOOLKIT=1`, `MODELS_PATH`, `COMFY_PATH`, `AI_TOOLKIT_AUTH`: trainer and UI settings.

## Code conventions

- Python: 4-space indents, `snake_case.py` modules and functions, `PascalCase` classes. Follow the patterns of the module you edit.
- Config filenames: lowercase and descriptive, for example `train_lora_flux_24gb.yaml`.
- `ui/`: TypeScript, functional React components, existing Tailwind patterns. Run `npm run lint` and `npm run format` in `ui/` before a PR.
- Tests: add focused scripts as `testing/test_*.py` with explicit CLI arguments, and say what you ran in the PR.
- Commits: short, imperative, one logical change each.
- Skills: keep `name` in `SKILL.md` frontmatter equal to the folder name (lowercase, hyphens, 64 chars max) and the description under 1024 characters. When you add a skill, add both symlinks:

  ```bash
  ln -s "../../skills/<name>" ".claude/skills/<name>"
  ln -s "../../skills/<name>" ".agents/skills/<name>"
  ```
