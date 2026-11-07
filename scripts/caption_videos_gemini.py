"""Caption a folder of videos with Gemini and write AI Toolkit sidecar .txt captions.

Each video is uploaded to the Gemini Files API, captioned, rewritten into one
training caption, and checked (length, hedging words, repetition). Flagged and
failed clips go to a CSV review queue; every clip gets a line in a JSONL
manifest. Example config: config/examples/caption_videos_ltx2.yaml.

Costs money: every caption is a billed Gemini call (uploads plus two or three
requests per clip). Use --dry-run or --max-files on a new dataset first.

Usage (from the repo root):
  .venv-captioning/bin/python scripts/caption_videos_gemini.py \
      --config config/examples/caption_videos_ltx2.yaml --dry-run

Reads GEMINI_API_KEY (or GOOGLE_API_KEY) from the environment, or from a .env
file in the current directory or the repo root. Needs ffmpeg only for --no-audio.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import yaml


VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_dotenv_if_available() -> None:
    try:
        from dotenv import load_dotenv  # type: ignore
    except Exception:
        return

    # Exported variables take precedence over .env values.
    for env_path in (Path(".env"), Path(__file__).resolve().parents[1] / ".env"):
        if env_path.exists():
            load_dotenv(dotenv_path=env_path)
            return


def sha256_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def normalize_spaces(text: str) -> str:
    return " ".join(text.split())


def strip_boilerplate(text: str) -> str:
    lowered = text.lower().strip()
    prefixes = [
        "this video shows ",
        "the video shows ",
        "in this video, ",
        "the clip shows ",
        "this clip shows ",
    ]
    for prefix in prefixes:
        if lowered.startswith(prefix):
            return text[len(prefix):].strip().capitalize()
    return text


def normalize_caption_text(text: str) -> str:
    text = text.replace("\n", " ").replace("\r", " ").strip()
    text = strip_boilerplate(text)
    text = normalize_spaces(text)
    return text


def word_count(text: str) -> int:
    return len([w for w in text.split(" ") if w.strip()])


@dataclass
class QAConfig:
    min_words: int = 18
    max_words: int = 120
    uncertainty_terms: List[str] = field(
        default_factory=lambda: [
            "maybe",
            "possibly",
            "probably",
            "appears to",
            "seems to",
            "might be",
            "unclear",
            "cannot tell",
        ]
    )
    repeated_ngram_size: int = 3
    repeated_ngram_max_count: int = 3


@dataclass
class PipelineConfig:
    input_dir: str
    output_dir: Optional[str] = None
    model: str = "gemini-3.1-pro-preview"
    use_audio: bool = True
    hybrid: bool = False
    hybrid_keyframes: int = 6
    overwrite: bool = False
    dry_run: bool = False
    max_files: Optional[int] = None
    workers: int = 1
    retry: int = 4
    retry_base_seconds: float = 2.0
    poll_interval_seconds: float = 2.0
    max_poll_seconds: float = 300.0
    manifest_path: Optional[str] = None
    review_queue_path: Optional[str] = None
    qa: QAConfig = field(default_factory=QAConfig)


@dataclass
class CaptionResult:
    video_path: str
    caption_path: str
    status: str
    caption: str = ""
    error: str = ""
    flags: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    file_sha256: str = ""
    word_count: int = 0
    model: str = ""
    used_audio: bool = True
    hybrid: bool = False
    timestamp_utc: str = field(default_factory=utc_now_iso)


def load_yaml_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError("Config file must deserialize to a dictionary.")
    return data


def build_config(args: argparse.Namespace) -> PipelineConfig:
    cfg_data: Dict[str, Any] = {}
    if args.config:
        cfg_data = load_yaml_config(args.config)

    qa_data = cfg_data.get("qa", {}) if isinstance(cfg_data.get("qa", {}), dict) else {}
    qa = QAConfig(
        min_words=int(qa_data.get("min_words", 18)),
        max_words=int(qa_data.get("max_words", 120)),
        uncertainty_terms=list(qa_data.get("uncertainty_terms", QAConfig().uncertainty_terms)),
        repeated_ngram_size=int(qa_data.get("repeated_ngram_size", 3)),
        repeated_ngram_max_count=int(qa_data.get("repeated_ngram_max_count", 3)),
    )

    base = PipelineConfig(
        input_dir=str(cfg_data.get("input_dir", "")),
        output_dir=cfg_data.get("output_dir"),
        model=str(cfg_data.get("model", "gemini-3.1-pro-preview")),
        use_audio=bool(cfg_data.get("use_audio", True)),
        hybrid=bool(cfg_data.get("hybrid", False)),
        hybrid_keyframes=int(cfg_data.get("hybrid_keyframes", 6)),
        overwrite=bool(cfg_data.get("overwrite", False)),
        dry_run=bool(cfg_data.get("dry_run", False)),
        max_files=cfg_data.get("max_files"),
        workers=int(cfg_data.get("workers", 1)),
        retry=int(cfg_data.get("retry", 4)),
        retry_base_seconds=float(cfg_data.get("retry_base_seconds", 2.0)),
        poll_interval_seconds=float(cfg_data.get("poll_interval_seconds", 2.0)),
        max_poll_seconds=float(cfg_data.get("max_poll_seconds", 300.0)),
        manifest_path=cfg_data.get("manifest_path"),
        review_queue_path=cfg_data.get("review_queue_path"),
        qa=qa,
    )

    if args.input_dir is not None:
        base.input_dir = args.input_dir
    if args.output_dir is not None:
        base.output_dir = args.output_dir
    if args.model is not None:
        base.model = args.model
    if args.use_audio is not None:
        base.use_audio = args.use_audio
    if args.hybrid is not None:
        base.hybrid = args.hybrid
    if args.hybrid_keyframes is not None:
        base.hybrid_keyframes = args.hybrid_keyframes
    if args.overwrite:
        base.overwrite = True
    if args.dry_run:
        base.dry_run = True
    if args.max_files is not None:
        base.max_files = args.max_files
    if args.workers is not None:
        base.workers = args.workers
    if args.retry is not None:
        base.retry = args.retry
    if args.retry_base_seconds is not None:
        base.retry_base_seconds = args.retry_base_seconds
    if args.poll_interval_seconds is not None:
        base.poll_interval_seconds = args.poll_interval_seconds
    if args.max_poll_seconds is not None:
        base.max_poll_seconds = args.max_poll_seconds
    if args.manifest_path is not None:
        base.manifest_path = args.manifest_path
    if args.review_queue_path is not None:
        base.review_queue_path = args.review_queue_path
    if args.qa_min_words is not None:
        base.qa.min_words = args.qa_min_words
    if args.qa_max_words is not None:
        base.qa.max_words = args.qa_max_words

    if not base.input_dir:
        raise ValueError("input_dir is required (via --input-dir or config).")

    base.input_dir = os.path.abspath(base.input_dir)
    if base.output_dir is None:
        base.output_dir = base.input_dir
    base.output_dir = os.path.abspath(base.output_dir)

    if base.manifest_path is None:
        base.manifest_path = os.path.join(base.output_dir, "caption_manifest.jsonl")
    if base.review_queue_path is None:
        base.review_queue_path = os.path.join(base.output_dir, "caption_review_queue.csv")

    return base


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Caption videos with Gemini and export AI Toolkit-compatible sidecar .txt captions."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--input-dir", type=str, default=None, help="Directory containing videos.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to write sidecar captions.")
    parser.add_argument("--model", type=str, default=None, help="Gemini model name.")

    parser.add_argument("--use-audio", dest="use_audio", action="store_true", default=None, help="Use video audio context.")
    parser.add_argument("--no-audio", dest="use_audio", action="store_false", default=None, help="Ignore/strip audio context.")
    parser.add_argument("--hybrid", dest="hybrid", action="store_true", default=None, help="Enable hybrid mode with keyframe grounding.")
    parser.add_argument("--no-hybrid", dest="hybrid", action="store_false", default=None, help="Disable hybrid mode.")
    parser.add_argument("--hybrid-keyframes", type=int, default=None, help="Number of keyframes in hybrid mode.")

    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing sidecar captions.")
    parser.add_argument("--dry-run", action="store_true", help="Plan-only mode; do not call API or write files.")
    parser.add_argument("--max-files", type=int, default=None, help="Process at most N videos.")
    parser.add_argument("--workers", type=int, default=None, help="Parallel workers.")
    parser.add_argument("--retry", type=int, default=None, help="Retry count for API calls.")
    parser.add_argument("--retry-base-seconds", type=float, default=None, help="Base backoff seconds.")
    parser.add_argument("--poll-interval-seconds", type=float, default=None, help="File processing poll interval.")
    parser.add_argument("--max-poll-seconds", type=float, default=None, help="Max wait for Gemini file processing.")

    parser.add_argument("--manifest-path", type=str, default=None, help="Output path for JSONL manifest.")
    parser.add_argument("--review-queue-path", type=str, default=None, help="Output path for CSV review queue.")
    parser.add_argument("--qa-min-words", type=int, default=None, help="Minimum acceptable caption word count.")
    parser.add_argument("--qa-max-words", type=int, default=None, help="Maximum acceptable caption word count.")

    return parser


def discover_videos(input_dir: str) -> List[str]:
    paths: List[str] = []
    for root, dirs, files in os.walk(input_dir):
        # Skip hidden directories (e.g. .cache, .ipynb_checkpoints).
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for file_name in files:
            # Skip hidden files (e.g. .clip.mp4, .DS_Store).
            if file_name.startswith("."):
                continue
            ext = os.path.splitext(file_name)[1].lower()
            if ext in VIDEO_EXTENSIONS:
                paths.append(os.path.join(root, file_name))
    paths.sort()
    return paths


def caption_path_for_video(video_path: str, cfg: PipelineConfig) -> str:
    rel = os.path.relpath(video_path, cfg.input_dir)
    rel_no_ext = os.path.splitext(rel)[0] + ".txt"
    return os.path.join(cfg.output_dir, rel_no_ext)


def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def backoff_sleep(base_seconds: float, attempt: int) -> None:
    jitter = random.uniform(0.0, 0.25 * base_seconds)
    time.sleep((base_seconds * (2 ** (attempt - 1))) + jitter)


def with_retries(fn, retries: int, base_seconds: float):
    last_exc: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= retries:
                break
            backoff_sleep(base_seconds, attempt)
    assert last_exc is not None
    raise last_exc


def import_genai():
    try:
        from google import genai  # type: ignore
        return genai
    except Exception as exc:
        raise RuntimeError(
            "Gemini SDK import failed. Install with: pip install google-genai"
        ) from exc


def get_state_name(file_obj: Any) -> str:
    state = getattr(file_obj, "state", None)
    if state is None:
        return "UNKNOWN"
    if isinstance(state, str):
        return state.upper()
    name = getattr(state, "name", None)
    if name:
        return str(name).upper()
    return str(state).upper()


def maybe_strip_audio(video_path: str, temp_dir: str) -> Tuple[str, bool, Optional[str]]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return video_path, False, "ffmpeg not found; cannot strip audio"

    out_path = os.path.join(temp_dir, "no_audio.mp4")
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        video_path,
        "-an",
        "-c:v",
        "copy",
        out_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0 and os.path.exists(out_path):
        return out_path, True, None

    cmd_fallback = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        video_path,
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        out_path,
    ]
    result = subprocess.run(cmd_fallback, capture_output=True, text=True)
    if result.returncode == 0 and os.path.exists(out_path):
        return out_path, True, None

    warning = result.stderr.strip() if result.stderr else "failed to strip audio"
    return video_path, False, warning


def extract_keyframes(video_path: str, count: int, out_dir: str) -> List[str]:
    if count <= 0:
        return []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return []

    indices = sorted(set(int(i * (total_frames - 1) / max(count - 1, 1)) for i in range(count)))
    frame_paths: List[str] = []
    for i, frame_idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        frame_path = os.path.join(out_dir, f"keyframe_{i:02d}.jpg")
        if cv2.imwrite(frame_path, frame):
            frame_paths.append(frame_path)
    cap.release()
    return frame_paths


def run_qa_checks(caption: str, qa_cfg: QAConfig) -> List[str]:
    flags: List[str] = []
    wc = word_count(caption)
    if wc < qa_cfg.min_words:
        flags.append(f"too_short:{wc}")
    if wc > qa_cfg.max_words:
        flags.append(f"too_long:{wc}")

    lower = caption.lower()
    for term in qa_cfg.uncertainty_terms:
        if term in lower:
            flags.append(f"uncertain:{term}")
            break

    words = [w.lower() for w in caption.split()]
    n = qa_cfg.repeated_ngram_size
    if n > 0 and len(words) >= n:
        ngrams: Dict[str, int] = {}
        for i in range(0, len(words) - n + 1):
            key = " ".join(words[i:i + n])
            ngrams[key] = ngrams.get(key, 0) + 1
        highest = max(ngrams.values()) if ngrams else 0
        if highest > qa_cfg.repeated_ngram_max_count:
            flags.append(f"repetition_ngram_{n}:{highest}")

    if caption.endswith(":") or caption.endswith(";"):
        flags.append("trailing_punctuation")
    if caption.lower().startswith("caption:"):
        flags.append("prefix_caption")

    return flags


def base_prompt(use_audio: bool) -> str:
    audio_line = (
        "Include important spoken words or relevant sound cues only when clearly audible."
        if use_audio
        else "Ignore all audio and dialogue; describe visuals only."
    )
    return (
        "Write one training caption for an LTX-2 video LoRA.\n"
        "Output plain text only, one paragraph, 1-3 sentences, 30-100 words.\n"
        "Describe: primary subject/action, camera framing or movement, environment, and lighting/style.\n"
        "Avoid speculation, avoid lists, avoid metadata, and avoid opening with 'this video shows'.\n"
        f"{audio_line}"
    )


def keyframe_prompt() -> str:
    return (
        "You are given keyframes from one video clip.\n"
        "Summarize stable visual details (subject appearance, setting, props, perspective) in one short paragraph.\n"
        "Do not speculate. Plain text only."
    )


def rewrite_prompt(av_caption: str, keyframe_caption: Optional[str], use_audio: bool) -> str:
    audio_line = "Audio context may be included if clearly present." if use_audio else "Do not mention audio."
    return (
        "Rewrite the following into a single polished LTX-2 training caption.\n"
        "Output plain text only, one paragraph, 30-100 words.\n"
        "Prioritize factual visual content, camera behavior, environment, and lighting.\n"
        f"{audio_line}\n\n"
        f"AV caption:\n{av_caption}\n\n"
        f"Keyframe details:\n{keyframe_caption or 'N/A'}"
    )


def maybe_delete_remote_file(client: Any, file_obj: Any) -> None:
    if file_obj is None:
        return
    file_name = getattr(file_obj, "name", None)
    if not file_name:
        return
    try:
        client.files.delete(name=file_name)
    except Exception:
        pass


def gemini_caption_video(
    client: Any,
    video_path: str,
    model: str,
    use_audio: bool,
    poll_interval_seconds: float,
    max_poll_seconds: float,
) -> str:
    video_file = client.files.upload(file=video_path)
    started = time.time()
    while get_state_name(video_file) == "PROCESSING":
        if (time.time() - started) > max_poll_seconds:
            raise TimeoutError(f"Gemini file processing timeout for {video_path}")
        time.sleep(poll_interval_seconds)
        video_file = client.files.get(name=video_file.name)

    state = get_state_name(video_file)
    if state != "ACTIVE":
        raise RuntimeError(f"Gemini file state not ACTIVE: {state}")

    try:
        response = client.models.generate_content(
            model=model,
            contents=[video_file, base_prompt(use_audio)],
        )
        text = getattr(response, "text", None)
        if not text:
            raise RuntimeError("Gemini video caption response contained no text.")
        return text.strip()
    finally:
        maybe_delete_remote_file(client, video_file)


def gemini_keyframe_caption(
    client: Any,
    frame_paths: List[str],
    model: str,
) -> str:
    if not frame_paths:
        return ""

    uploaded = []
    try:
        for frame_path in frame_paths:
            uploaded.append(client.files.upload(file=frame_path))
        response = client.models.generate_content(
            model=model,
            contents=[keyframe_prompt(), *uploaded],
        )
        text = getattr(response, "text", None)
        if not text:
            return ""
        return text.strip()
    finally:
        for f in uploaded:
            maybe_delete_remote_file(client, f)


def gemini_rewrite(
    client: Any,
    av_caption: str,
    keyframe_caption: Optional[str],
    model: str,
    use_audio: bool,
) -> str:
    response = client.models.generate_content(
        model=model,
        contents=rewrite_prompt(av_caption, keyframe_caption, use_audio),
    )
    text = getattr(response, "text", None)
    if not text:
        raise RuntimeError("Gemini rewrite response contained no text.")
    return text.strip()


def process_video(
    video_path: str,
    caption_path: str,
    cfg: PipelineConfig,
    api_key: str,
    lock: threading.Lock,
) -> CaptionResult:
    start_time = time.time()
    result = CaptionResult(
        video_path=video_path,
        caption_path=caption_path,
        status="error",
        model=cfg.model,
        used_audio=cfg.use_audio,
        hybrid=cfg.hybrid,
    )
    try:
        result.file_sha256 = sha256_file(video_path)

        if os.path.exists(caption_path) and not cfg.overwrite:
            result.status = "skipped_existing"
            result.elapsed_seconds = time.time() - start_time
            return result

        if cfg.dry_run:
            result.status = "dry_run"
            result.elapsed_seconds = time.time() - start_time
            return result

        genai = import_genai()
        client = genai.Client(api_key=api_key)

        with tempfile.TemporaryDirectory(prefix="gemini_caption_") as temp_dir:
            upload_video_path = video_path
            if not cfg.use_audio:
                upload_video_path, stripped, warning = maybe_strip_audio(video_path, temp_dir)
                if warning:
                    result.warnings.append(warning)
                if stripped:
                    result.warnings.append("audio_stripped")

            av_caption = with_retries(
                lambda: gemini_caption_video(
                    client=client,
                    video_path=upload_video_path,
                    model=cfg.model,
                    use_audio=cfg.use_audio,
                    poll_interval_seconds=cfg.poll_interval_seconds,
                    max_poll_seconds=cfg.max_poll_seconds,
                ),
                retries=cfg.retry,
                base_seconds=cfg.retry_base_seconds,
            )

            keyframe_caption = ""
            if cfg.hybrid:
                keyframe_paths = extract_keyframes(video_path, cfg.hybrid_keyframes, temp_dir)
                if keyframe_paths:
                    keyframe_caption = with_retries(
                        lambda: gemini_keyframe_caption(
                            client=client,
                            frame_paths=keyframe_paths,
                            model=cfg.model,
                        ),
                        retries=cfg.retry,
                        base_seconds=cfg.retry_base_seconds,
                    )
                else:
                    result.warnings.append("hybrid_no_keyframes")

            final_caption = with_retries(
                lambda: gemini_rewrite(
                    client=client,
                    av_caption=av_caption,
                    keyframe_caption=keyframe_caption,
                    model=cfg.model,
                    use_audio=cfg.use_audio,
                ),
                retries=cfg.retry,
                base_seconds=cfg.retry_base_seconds,
            )

        final_caption = normalize_caption_text(final_caption)
        qa_flags = run_qa_checks(final_caption, cfg.qa)
        result.flags = qa_flags
        result.caption = final_caption
        result.word_count = word_count(final_caption)
        result.status = "flagged" if qa_flags else "ok"

        ensure_parent_dir(caption_path)
        with lock:
            with open(caption_path, "w", encoding="utf-8") as f:
                f.write(final_caption + "\n")

        result.elapsed_seconds = time.time() - start_time
        return result
    except Exception as exc:
        result.error = str(exc)
        result.status = "error"
        result.elapsed_seconds = time.time() - start_time
        return result


def write_manifest(path: str, rows: List[CaptionResult], input_dir: str, output_dir: str) -> None:
    ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            payload = {
                "timestamp_utc": row.timestamp_utc,
                "status": row.status,
                "video_path": row.video_path,
                "video_path_rel": os.path.relpath(row.video_path, input_dir),
                "caption_path": row.caption_path,
                "caption_path_rel": os.path.relpath(row.caption_path, output_dir),
                "model": row.model,
                "use_audio": row.used_audio,
                "hybrid": row.hybrid,
                "word_count": row.word_count,
                "flags": row.flags,
                "warnings": row.warnings,
                "elapsed_seconds": round(row.elapsed_seconds, 3),
                "sha256": row.file_sha256,
                "error": row.error,
                "caption_preview": row.caption[:180] if row.caption else "",
            }
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def write_review_queue(path: str, rows: List[CaptionResult], input_dir: str, output_dir: str) -> None:
    ensure_parent_dir(path)
    review_rows = [r for r in rows if r.status == "flagged" or r.status == "error"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "status",
                "video_path_rel",
                "caption_path_rel",
                "flags",
                "warnings",
                "error",
                "word_count",
                "model",
            ],
        )
        writer.writeheader()
        for r in review_rows:
            writer.writerow(
                {
                    "status": r.status,
                    "video_path_rel": os.path.relpath(r.video_path, input_dir),
                    "caption_path_rel": os.path.relpath(r.caption_path, output_dir),
                    "flags": ";".join(r.flags),
                    "warnings": ";".join(r.warnings),
                    "error": r.error,
                    "word_count": r.word_count,
                    "model": r.model,
                }
            )


def main() -> None:
    load_dotenv_if_available()
    parser = build_parser()
    args = parser.parse_args()
    cfg = build_config(args)
    if cfg.workers < 1:
        raise ValueError("workers must be >= 1")
    if cfg.retry < 1:
        raise ValueError("retry must be >= 1")
    if cfg.hybrid_keyframes < 1:
        raise ValueError("hybrid_keyframes must be >= 1")
    if cfg.qa.min_words < 1 or cfg.qa.max_words < cfg.qa.min_words:
        raise ValueError("qa word bounds are invalid")

    if not os.path.isdir(cfg.input_dir):
        raise FileNotFoundError(f"input_dir not found: {cfg.input_dir}")
    os.makedirs(cfg.output_dir, exist_ok=True)

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    if not api_key and not cfg.dry_run:
        raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is required unless --dry-run is set.")

    videos = discover_videos(cfg.input_dir)
    if cfg.max_files is not None:
        videos = videos[: cfg.max_files]

    if not videos:
        raise RuntimeError(f"No videos found in {cfg.input_dir}")

    work_items = [(v, caption_path_for_video(v, cfg)) for v in videos]
    print(f"Found {len(work_items)} videos")

    lock = threading.Lock()
    results: List[CaptionResult] = []

    if cfg.workers <= 1:
        for idx, (video_path, caption_path) in enumerate(work_items, start=1):
            res = process_video(video_path, caption_path, cfg, api_key, lock)
            results.append(res)
            print(f"[{idx}/{len(work_items)}] {res.status}: {os.path.relpath(video_path, cfg.input_dir)}")
    else:
        with ThreadPoolExecutor(max_workers=cfg.workers) as executor:
            future_map = {
                executor.submit(process_video, video_path, caption_path, cfg, api_key, lock): (video_path, caption_path)
                for video_path, caption_path in work_items
            }
            completed = 0
            for fut in as_completed(future_map):
                res = fut.result()
                results.append(res)
                completed += 1
                print(f"[{completed}/{len(work_items)}] {res.status}: {os.path.relpath(res.video_path, cfg.input_dir)}")

    results.sort(key=lambda r: r.video_path)
    write_manifest(cfg.manifest_path, results, cfg.input_dir, cfg.output_dir)
    write_review_queue(cfg.review_queue_path, results, cfg.input_dir, cfg.output_dir)

    counts: Dict[str, int] = {}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1

    print("Summary:")
    for key in sorted(counts):
        print(f"  {key}: {counts[key]}")
    print(f"Manifest: {cfg.manifest_path}")
    print(f"Review queue: {cfg.review_queue_path}")


if __name__ == "__main__":
    main()
