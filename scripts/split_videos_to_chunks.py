"""Split videos into fixed-length chunks for video LoRA training datasets.

Re-encodes with x264 + AAC to ensure frame-accurate cuts. The standard
`-c copy` approach only cuts at existing keyframes, which produces uneven
chunks; this script uses `-force_key_frames` + the segment muxer to make
every cut frame-accurate.

Skips videos whose chunks already exist unless --overwrite is set.
ffmpeg and ffprobe must be on PATH.

Usage:

    # default: 5-second chunks, single file
    python scripts/split_videos_to_chunks.py --input /path/to/video.mp4

    # 10-second chunks, directory of videos
    python scripts/split_videos_to_chunks.py --input /path/to/videos/ --length 10

    # 6-second chunks, custom output dir, drop the final partial chunk
    python scripts/split_videos_to_chunks.py \\
        --input /path/to/videos/ --length 6 \\
        --output /path/to/chunks/ --drop-partial

    # re-chunk everything (deletes existing chunks first)
    python scripts/split_videos_to_chunks.py --input /path/to/videos/ --overwrite

Output names: <basename>_chunk_001.mp4, <basename>_chunk_002.mp4, ...
Default output dir: <input_dir>/chunks_<N>s/  (or alongside the file if --input is a single file)
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional


VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


def find_videos(root: Path):
    if root.is_file():
        return [root] if root.suffix.lower() in VIDEO_EXTS else []
    # avoid recursing into the chunks output directory if it's nested under root
    # also skip dotfiles (e.g. macOS ._* AppleDouble resource forks, .DS_Store)
    return sorted(
        p for p in root.rglob("*")
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix.lower() in VIDEO_EXTS
        and "chunks_" not in {part for part in p.parts}
    )


def get_duration(video: Path) -> Optional[float]:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        return None
    try:
        return float(result.stdout.strip())
    except ValueError:
        return None


def chunk_video(video: Path, output_dir: Path, length: int,
                drop_partial: bool, overwrite: bool, crf: int) -> int:
    base = video.stem
    pattern = output_dir / f"{base}_chunk_%03d.mp4"

    existing = sorted(output_dir.glob(f"{base}_chunk_*.mp4"))
    if existing and not overwrite:
        print(f"  [skip] {video.name} — {len(existing)} chunks already exist (use --overwrite to redo)")
        return 0
    for f in existing:
        f.unlink()

    duration = get_duration(video)
    if duration is not None and duration < length:
        print(f"  [warn] {video.name} is shorter than chunk length ({duration:.1f}s < {length}s) — will produce one short chunk")

    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(video),
        "-c:v", "libx264",
        "-crf", str(crf),
        "-preset", "slow",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-force_key_frames", f"expr:gte(t,n_forced*{length})",
        "-f", "segment",
        "-segment_time", str(length),
        "-reset_timestamps", "1",
        str(pattern),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  [error] {video.name}: ffmpeg failed", file=sys.stderr)
        print(result.stderr[-1000:], file=sys.stderr)
        return 0

    chunks = sorted(output_dir.glob(f"{base}_chunk_*.mp4"))

    if drop_partial and len(chunks) > 1:
        last = chunks[-1]
        last_duration = get_duration(last)
        # tolerate ~0.1s rounding from ffmpeg segment muxer
        if last_duration is not None and last_duration < length - 0.1:
            print(f"  [drop partial] {last.name} ({last_duration:.2f}s < {length}s)")
            last.unlink()
            chunks = chunks[:-1]

    print(f"  [done] {video.name} → {len(chunks)} chunks")
    return len(chunks)


def main():
    parser = argparse.ArgumentParser(description="Split videos into fixed-length chunks for LoRA training datasets.")
    parser.add_argument("--input", required=True,
                        help="Path to a video file or a directory of videos")
    parser.add_argument("--length", type=int, default=5,
                        help="Chunk length in seconds (default: 5)")
    parser.add_argument("--output", default=None,
                        help="Output directory (default: <input>/chunks_<N>s or alongside the file)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-chunk videos even if outputs already exist")
    parser.add_argument("--drop-partial", action="store_true",
                        help="Drop the final chunk if shorter than --length (useful so every chunk is exactly N seconds)")
    parser.add_argument("--crf", type=int, default=18,
                        help="x264 CRF quality (default: 18, lower=better quality, larger file)")
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        print("ffmpeg/ffprobe not found on PATH. Install with: brew install ffmpeg (macOS)", file=sys.stderr)
        sys.exit(1)

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"Input path does not exist: {in_path}", file=sys.stderr)
        sys.exit(1)

    videos = find_videos(in_path)
    if not videos:
        print(f"No videos found in {in_path}", file=sys.stderr)
        sys.exit(1)

    if args.output:
        output_dir = Path(args.output)
    elif in_path.is_dir():
        output_dir = in_path / f"chunks_{args.length}s"
    else:
        output_dir = in_path.parent / f"chunks_{args.length}s"

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Found {len(videos)} video(s). Chunking into {args.length}s chunks → {output_dir}")

    total_chunks = 0
    for video in videos:
        total_chunks += chunk_video(video, output_dir, args.length, args.drop_partial, args.overwrite, args.crf)

    print(f"\nDone. {total_chunks} chunks written to {output_dir}")


if __name__ == "__main__":
    main()
