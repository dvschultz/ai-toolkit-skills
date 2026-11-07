"""End-to-end caption pipeline diagnostic — tests one full caption cycle.

Picks ONE video from the dataset, runs through the same steps the real
captioner does (cv2 first-frame read → Gemini API call → caption output)
with explicit timing on each step. If the captioner hangs at "0/N" with
no progress, this script tells you exactly which step is the bottleneck.

If cv2 is fast but Gemini hangs, the problem is network or SDK-level.
If both are fast, the problem is threading concurrency in the real
captioner — drop --workers to 2 or 1.

Usage:

    export GEMINI_API_KEY="..."
    python scripts/diagnose_caption_pipeline.py \\
        --dataset /path/to/dataset

    # specific file instead of "first one in folder"
    python scripts/diagnose_caption_pipeline.py \\
        --video /path/to/specific.mp4

    # test a different model
    python scripts/diagnose_caption_pipeline.py \\
        --dataset /path --model gemini-2.5-pro
"""

import argparse
import os
import sys
import time
from pathlib import Path

# Load GEMINI_API_KEY from the repo-root .env if python-dotenv is installed
# (same pattern as scripts/fal/*). Exported variables take precedence.
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass

import cv2
from google import genai
from google.genai import types
from PIL import Image


VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}


def step(label: str):
    """Context manager for timing a step. Print before + after."""
    class _Step:
        def __enter__(self_):
            self_.t0 = time.time()
            print(f"  [start] {label}", flush=True)
            return self_
        def __exit__(self_, *exc):
            dt = time.time() - self_.t0
            status = "OK  " if exc[0] is None else "FAIL"
            print(f"  [{status}] {label} ({dt:.2f}s)", flush=True)
    return _Step()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=None,
                        help="Folder of videos (uses first video found)")
    parser.add_argument("--video", default=None, help="Specific video file to test")
    parser.add_argument("--model", default="gemini-3.1-pro-preview")
    parser.add_argument("--prompt", default="Caption this frame in one short sentence.",
                        help="Lightweight prompt for the API test (no system prompt)")
    args = parser.parse_args()

    if not args.dataset and not args.video:
        print("Need either --dataset or --video", file=sys.stderr)
        sys.exit(1)

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("Set GEMINI_API_KEY first.", file=sys.stderr)
        sys.exit(1)

    if args.video:
        video = Path(args.video)
    else:
        root = Path(args.dataset)
        videos = sorted(
            p for p in root.iterdir()
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in VIDEO_EXTS
        )
        if not videos:
            print(f"No videos in {root}", file=sys.stderr)
            sys.exit(1)
        video = videos[0]

    print(f"\nDiagnosing caption pipeline on:\n  {video}\n")

    total_start = time.time()

    # Step 1: cv2 open + read first frame
    with step("cv2.VideoCapture + read first frame"):
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            print("    CANNOT OPEN — video file unreadable")
            sys.exit(2)
        ret, frame = cap.read()
        cap.release()
        if not ret or frame is None:
            print("    cv2.read returned no frame")
            sys.exit(2)
        print(f"    frame shape: {frame.shape}")

    # Step 2: convert to PIL
    with step("BGR -> RGB + PIL conversion"):
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        print(f"    PIL size: {image.size}")

    # Step 3: instantiate Gemini client
    with step("genai.Client init"):
        client = genai.Client(api_key=api_key)

    # Step 4: lightweight text-only call to verify API reachability
    with step(f"Gemini text-only call ({args.model})"):
        try:
            response = client.models.generate_content(
                model=args.model,
                contents=["Reply with the single word 'pong'."],
            )
            print(f"    response: {response.text!r}")
        except Exception as e:
            print(f"    FAILED: {e}")
            print("    → API auth or network issue. Captioner can't reach Gemini.")
            sys.exit(2)

    # Step 5: vision call with the actual frame
    with step(f"Gemini vision call (image + prompt)"):
        try:
            response = client.models.generate_content(
                model=args.model,
                contents=[image, args.prompt],
                config=types.GenerateContentConfig(temperature=0.4),
            )
            text = (response.text or "").strip()
            print(f"    response: {text[:200]}")
        except Exception as e:
            print(f"    FAILED: {e}")
            print("    → Gemini vision call failed. Could be content policy, model availability, or network.")
            sys.exit(2)

    total = time.time() - total_start
    print(f"\nFull pipeline OK in {total:.2f}s")
    print()
    print("If this completes quickly but the real captioner hangs at 0/N, the")
    print("problem is concurrency in the captioner — try --workers 2 or 1.")
    print()
    print("If this hangs on the Gemini calls, the problem is network or SDK.")
    print("Hangs typically point to a stuck connection — kill, retry, or add a")
    print("timeout to the captioner's API calls.")


if __name__ == "__main__":
    main()
