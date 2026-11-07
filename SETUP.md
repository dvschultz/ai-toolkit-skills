# Setup

This repo is [ostris/ai-toolkit](https://github.com/ostris/ai-toolkit) plus a set of agent skills that walk you through training a LoRA: dataset checks, model choice, config, captioning, a caption audit, training on a rented RunPod GPU, sample review and teardown. The skills run in Claude Code, Codex CLI or Hermes Agent. Training runs on the GPU pod; your laptop only needs the helper scripts below.

## Start here

After the setup steps, open the repo in your agent and ask it to run the `ai-toolkit-train` skill, for example: "Use the ai-toolkit-train skill to walk me through training a style LoRA on the images in /path/to/dataset." It runs the other skills in order and stops for your approval before each step that costs money.

## 0. Get the repo

```bash
git clone https://github.com/dvschultz/ai-toolkit-skills.git
cd ai-toolkit-skills
```

The commands below run from the repo root.

## 1. System tools

| Tool | Used for | macOS (Homebrew) | Debian/Ubuntu |
|---|---|---|---|
| Python 3.11 or newer | helper scripts | `brew install python@3.13` | `apt install python3 python3-venv` |
| ffmpeg, ffprobe | video datasets, frame checks | `brew install ffmpeg` | `apt install ffmpeg` |
| exiftool | EXIF orientation checks | `brew install exiftool` | `apt install libimage-exiftool-perl` |
| jpegtran | JPEG integrity checks | `brew install jpeg-turbo` | `apt install libjpeg-turbo-progs` |
| ImageMagick (`magick` or `identify`) | real-format checks | `brew install imagemagick` | `apt install imagemagick` |
| ssh, rsync | remote training | preinstalled | `apt install openssh-client rsync` |

## 2. Helper-script venv

Run from the repo root:

```bash
python3 -m venv .venv-captioning
.venv-captioning/bin/pip install -r requirements-captioning.txt -r scripts/remote/requirements.txt
```

The skills call `.venv-captioning/bin/python` for captioning, sample review, diagnostics, fal inference and the RunPod CLI.

`scripts/merge_loras.py` (merging two checkpoints) also needs PyTorch and safetensors. The CPU build is enough:

```bash
.venv-captioning/bin/pip install torch safetensors
```

You don't need the full training install (CUDA PyTorch plus `requirements.txt`) unless you train on a local NVIDIA GPU instead of RunPod. For that, follow the installation steps in `README.md`.

## 3. API keys

```bash
cp .env.example .env
```

Fill in the keys you need. `.env` is gitignored; never commit it. The scripts load it automatically, and a variable you export in your shell takes precedence.

| Variable | Needed for |
|---|---|
| `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | captioning, caption audits, sample review, dataset diagnostics |
| `RUNPOD_API_KEY` | creating and stopping training pods |
| `RUNPOD_STOP_API_KEY` | a restricted key the pod uses to stop itself (recommended; see `scripts/remote/README.md` §1) |
| `HF_TOKEN` | gated base models such as FLUX; accept the model license on Hugging Face first |
| `FAL_KEY` | test renders of a trained LoRA on fal.ai |
| `WANDB_API_KEY` | optional, only if a config sets `use_wandb: true` |

Optional settings: `AITK_OUTPUT_BASE` (where pulled checkpoints go; default `./output`), `AITK_REMOTE_IMAGE` (pod image; default `ostris/aitoolkit:latest`), `AITK_ACCELERATE_ARGS` (multi-GPU launch flags).

## 4. SSH key for the pods

The remote scripts connect to pods with a dedicated key that has no passphrase:

```bash
ssh-keygen -t ed25519 -N "" -f ~/.ssh/aitk_remote_ed25519 -C "aitk-remote-pipeline"
```

If that key is missing, the scripts fall back to `~/.ssh/id_ed25519.pub`, then `~/.ssh/id_rsa.pub`. RunPod account setup, billing and the restricted stop key are covered in `scripts/remote/README.md` §1.

## 5. Open the repo in your agent

Each harness reads skills from a different folder. The real files live in `skills/<name>/`; `.claude/skills/` and `.agents/skills/` hold per-skill symlinks to them.

**Claude Code**

```bash
cd ai-toolkit-skills && claude
```

Accept the workspace-trust prompt. Skills load from `.claude/skills/`, and `CLAUDE.md` loads `AGENTS.md`. Type `/skills` to list them, or ask for one by name.

**Codex CLI**

```bash
cd ai-toolkit-skills && codex
```

Skills load from `.agents/skills/` with no extra setup, and Codex reads `AGENTS.md`. Run `/skills` to list them, or invoke one with `$ai-toolkit-train`.

**Hermes Agent**

```bash
cd ai-toolkit-skills && hermes skills trust
hermes
```

Hermes loads project skills from `.agents/skills/` only after you trust the repo. It reads `AGENTS.md`. Check the startup banner and `/context` for skills it quarantined or files it blocked.

**Windows:** git checks symlinks out as plain text unless `core.symlinks=true` is set and Developer Mode is on. Without that, copy `skills/*` into `.claude/skills/` and `.agents/skills/`.

## 6. Check the setup

```bash
.venv-captioning/bin/python scripts/remote/cli.py --help
.venv-captioning/bin/python scripts/review_samples_gemini.py --help
ffmpeg -version | head -1
```

Once you have a config and a dataset, `scripts/remote/cli.py preflight <config>` checks both locally without creating a pod. `ai-toolkit-remote-launch` runs it for you.

## What costs money

These steps bill a third-party account. The skills ask before each one; confirm the estimate before you approve.

- RunPod pods bill by the hour from creation until termination, and a stopped pod still bills for its storage. `ai-toolkit-remote-teardown` checks that nothing is still billing.
- Gemini captioning and review bill per token.
- fal.ai renders bill per image or per second of video.
