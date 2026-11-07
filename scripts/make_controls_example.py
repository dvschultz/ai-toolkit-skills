#!/usr/bin/env python3
"""Build synthetic CONTROL images for a paired edit-LoRA dataset (example).

For each target image (the image WITH the effect), ask an instruction-editing
image model to remove the effect and change nothing else. The result is saved
as the control (the image WITHOUT the effect), cover-cropped to the target's
exact size, with a labeled TARGET | CONTROL composite for QA.

This is the reference implementation for the synthetic-control-pair-qa skill:
resumable (existing controls are skipped), per-stem extra instructions for
targeted regens, automatic versioning before any overwrite, and banner-labeled
QA pairs. Adapt EFFECT and BASE_PROMPT to your effect.

Costs money: every generated control is a paid image-model call (roughly
$0.10-0.15 per 2K render at the time of writing; check current pricing). The
script only plans by default; pass --run to call the API. Start with a single
pilot stem (--only) and QA it before batching.

Usage (from the repo root):
  .venv-captioning/bin/python scripts/make_controls_example.py \
      --targets /path/to/dataset/target --controls /path/to/dataset/control \
      --effect "the silver headpiece and all metal jewelry" --only img_001
  # add --run to generate; --all for the batch; --stems a,b --force to regen
  # --extra extra.json: {"img_003": "Do NOT mirror or flip the image."}
"""
import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

try:  # optional: load GEMINI_API_KEY from the repo-root .env
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

from PIL import Image, ImageDraw

DEFAULT_MODEL = "gemini-3-pro-image-preview"  # or current latest Gemini image model
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}

BASE_PROMPT = (
    "Remove {effect} from this image, wherever present. Reconstruct what it was "
    "covering so the image looks like it was photographed without it. "
    "CRITICAL: this must read as the SAME photograph, untouched outside the "
    "removed regions. Keep the exact same camera angle, framing and crop, head "
    "position and tilt, gaze direction, facial expression and body pose, "
    "pixel-aligned with the original. Never straighten, re-center or turn the "
    "head toward the camera, and never zoom in or out. Preserve identity, skin "
    "tone and texture, background, lighting, shadows, color grade and grain "
    "exactly. Do NOT beautify, smooth, recolor, restyle, sharpen or regenerate "
    "any region the effect did not cover. Do not crop or change the aspect ratio."
)

# aspect ratios the Gemini ImageConfig accepts
RATIOS = {"1:1": 1.0, "2:3": 2 / 3, "3:2": 3 / 2, "3:4": 3 / 4, "4:3": 4 / 3,
          "4:5": 4 / 5, "5:4": 5 / 4, "9:16": 9 / 16, "16:9": 16 / 9, "21:9": 21 / 9}


def closest_ratio(w, h):
    return min(RATIOS, key=lambda k: abs(RATIOS[k] - w / h))


def cover_crop(img, size):
    """Resize to cover the target size, then center-crop to exact dims."""
    tw, th = size
    scale = max(tw / img.width, th / img.height)
    img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    left, top = (img.width - tw) // 2, (img.height - th) // 2
    return img.crop((left, top, left + tw, top + th))


def edit_one(client, model, prompt, src):
    from google.genai import types

    ratio = closest_ratio(*src.size)
    # fall back to fewer image_config options if the model rejects one
    attempts = [
        dict(response_modalities=["Image"],
             image_config=types.ImageConfig(aspect_ratio=ratio, image_size="2K")),
        dict(response_modalities=["Image"],
             image_config=types.ImageConfig(aspect_ratio=ratio)),
        dict(response_modalities=["Image"]),
    ]
    last_err = None
    for cfg in attempts:
        for attempt in range(3):
            try:
                resp = client.models.generate_content(
                    model=model,
                    contents=[prompt, src],
                    config=types.GenerateContentConfig(
                        **cfg, http_options=types.HttpOptions(timeout=180_000)),
                )
                for part in resp.candidates[0].content.parts:
                    data = getattr(getattr(part, "inline_data", None), "data", None)
                    if data:
                        out = Image.open(io.BytesIO(data)).convert("RGB")
                        return cover_crop(out, src.size)
                raise RuntimeError("no image part in response")
            except Exception as e:  # noqa: BLE001 - retry any API/transport error
                last_err = e
                print(f"    attempt failed ({type(e).__name__}): {str(e)[:160]}")
                time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"all attempts failed: {last_err}")


def save_qa(qa_dir, stem, target, control):
    """Side-by-side TARGET | CONTROL with a label banner (unlabeled pairs get
    misread by vision QA)."""
    h = 700

    def rs(im):
        return im.resize((round(im.width * h / im.height), h), Image.LANCZOS)

    a, b = rs(target), rs(control)
    canvas = Image.new("RGB", (a.width + b.width + 8, h + 36), "white")
    canvas.paste(a, (0, 36))
    canvas.paste(b, (a.width + 8, 36))
    d = ImageDraw.Draw(canvas)
    d.rectangle([0, 0, canvas.width, 34], fill="black")
    d.text((10, 8), f"LEFT = TARGET (with effect)   {stem}", fill="white")
    d.text((a.width + 18, 8), "RIGHT = CONTROL (effect removed)", fill="white")
    canvas.save(qa_dir / f"{stem}_pair.jpg", quality=90)


def backup_existing(out_path, versions_dir):
    """Never overwrite a generated control: move it to <stem>.v<N>.png.bak
    outside the training folder first."""
    n = 1
    while (versions_dir / f"{out_path.stem}.v{n}.png.bak").exists():
        n += 1
    dest = versions_dir / f"{out_path.stem}.v{n}.png.bak"
    out_path.rename(dest)
    return dest


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--targets", required=True, type=Path, help="folder of target images (with the effect)")
    ap.add_argument("--controls", required=True, type=Path, help="output folder for controls")
    ap.add_argument("--qa", type=Path, help="QA folder (default: <controls>/../qa)")
    ap.add_argument("--effect", required=True, help='what to remove, e.g. "the red scarf"')
    ap.add_argument("--extra", type=Path, help="JSON file {stem: extra instruction} for targeted regens")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--only", help="single stem (pilot)")
    g.add_argument("--stems", help="comma-separated stems")
    g.add_argument("--all", action="store_true")
    ap.add_argument("--force", action="store_true", help="regenerate existing controls (old ones are versioned)")
    ap.add_argument("--run", action="store_true", help="actually call the paid API (default: plan only)")
    args = ap.parse_args()

    qa_dir = args.qa or args.controls.parent / "qa"
    versions_dir = qa_dir / "control_versions"
    extra = json.loads(args.extra.read_text()) if args.extra else {}
    targets = {p.stem: p for p in sorted(args.targets.iterdir()) if p.suffix.lower() in IMAGE_EXTS}

    if args.all:
        stems = list(targets)
    else:
        stems = [args.only] if args.only else args.stems.split(",")
    missing = [s for s in stems if s not in targets]
    if missing:
        sys.exit(f"no target image for: {', '.join(missing)}")

    todo = [s for s in stems if args.force or not (args.controls / f"{s}.png").exists()]
    print(f"{len(stems)} stems, {len(todo)} to generate, {len(stems) - len(todo)} skipped (control exists)")
    if not args.run:
        for s in todo:
            print(f"  [plan] {s}" + ("  +extra" if s in extra else ""))
        print("Plan only. Each control is one paid image-model call; re-run with --run to generate.")
        return

    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        sys.exit("Set GEMINI_API_KEY (environment or the repo-root .env)")
    from google import genai

    for d in (args.controls, qa_dir, versions_dir):
        d.mkdir(parents=True, exist_ok=True)

    done = failed = 0
    for stem in todo:
        out_path = args.controls / f"{stem}.png"
        if out_path.exists():
            print(f"  versioned previous control -> {backup_existing(out_path, versions_dir).name}")
        src = Image.open(targets[stem]).convert("RGB")
        prompt = BASE_PROMPT.format(effect=args.effect) + " " + extra.get(stem, "")
        print(f"[edit] {stem} {src.size}")
        try:
            client = genai.Client(api_key=key)  # fresh client per image
            control = edit_one(client, args.model, prompt.strip(), src)
            control.save(out_path)
            save_qa(qa_dir, stem, src, control)
            print(f"  -> {out_path.name} + {qa_dir.name}/{stem}_pair.jpg")
            done += 1
        except Exception as e:  # noqa: BLE001
            print(f"  !! FAILED {stem}: {e}")
            failed += 1
    print(f"\ndone={done} failed={failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
