"""Diagnose video-read stalls in the captioning pipeline.

Walks a directory of videos, opens each with cv2, reads the first frame,
and reports timing. Slow reads (>2s) usually mean external-drive IO is
the bottleneck; failed opens or unreadable frames usually mean a corrupt
or unsupported file.

Use this when caption_*_first_frame_gemini.py stalls at "0/N" with no
progress — it surfaces exactly which video is the problem.

Usage:

    python scripts/diagnose_video_read.py --dataset /Volumes/X902/gra-rocks/output-v2

    # warn threshold for slow reads (default 2.0s)
    python scripts/diagnose_video_read.py --dataset /path --slow-threshold 5.0

Reports:
  - Total videos found
  - Per-video read time + status (OK / NO FRAME / CANNOT OPEN)
  - Summary: count of OK / slow / failed
  - Slow files flagged with ⚠️
"""

import argparse
import sys
import time
from pathlib import Path

import cv2


VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="Path to folder of video clips")
    parser.add_argument("--slow-threshold", type=float, default=2.0,
                        help="Read time in seconds above which a file is flagged as slow (default: 2.0)")
    args = parser.parse_args()

    root = Path(args.dataset)
    if not root.exists():
        print(f"Dataset path does not exist: {root}", file=sys.stderr)
        sys.exit(1)

    videos = sorted(
        p for p in root.iterdir()
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix.lower() in VIDEO_EXTS
    )

    if not videos:
        print(f"No videos found in {root}", file=sys.stderr)
        sys.exit(1)

    print(f"Diagnosing {len(videos)} videos in {root}\n")

    ok_count = 0
    slow_count = 0
    failed = []

    for v in videos:
        t0 = time.time()
        try:
            cap = cv2.VideoCapture(str(v))
            if not cap.isOpened():
                cap.release()
                dt = time.time() - t0
                print(f"  {dt:6.2f}s  CANNOT OPEN  {v.name}")
                failed.append(v.name)
                continue
            ret, frame = cap.read()
            cap.release()
            dt = time.time() - t0
            if not ret or frame is None:
                print(f"  {dt:6.2f}s  NO FRAME     {v.name}")
                failed.append(v.name)
                continue
            shape = frame.shape if frame is not None else "?"
            flag = " ⚠️  slow" if dt > args.slow_threshold else ""
            print(f"  {dt:6.2f}s  OK {shape}  {v.name}{flag}")
            ok_count += 1
            if dt > args.slow_threshold:
                slow_count += 1
        except Exception as e:
            dt = time.time() - t0
            print(f"  {dt:6.2f}s  EXCEPTION    {v.name}: {e}")
            failed.append(v.name)

    print()
    print(f"Summary: {ok_count} OK, {slow_count} slow (>{args.slow_threshold}s), {len(failed)} failed")
    if failed:
        print(f"\nFailed files (delete or re-encode these):")
        for name in failed:
            print(f"  {name}")
        sys.exit(2)
    if slow_count > 0:
        print(f"\nMany slow reads suggest external-drive IO bottleneck.")
        print(f"Consider copying the dataset to local SSD before captioning:")
        print(f"  mkdir -p ~/Desktop/dataset-local")
        print(f"  cp {root}/*.mp4 ~/Desktop/dataset-local/")


if __name__ == "__main__":
    main()
