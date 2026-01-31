import argparse
import os
import json
import time
from datetime import datetime
from pathlib import Path
from rich import print as rprint

from .config import load_config
from .video_utils import compute_window, cut_clip, evenly_spaced_times, get_video_duration_seconds, parse_time_to_seconds, format_seconds
from .frames_utils import extract_frames
from .validator import extract_json, validate_payload
from .schema import load_schema
from .reporter import append_summary_row, write_report
from .clients.factory import create_client
from .upload.dummy_local import LocalPathUploader
from .upload.base64_local import Base64Uploader
from .upload.presigned_url import PresignedUploader
from .upload.oss_sdk import OSSUploader


def load_segments(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def ensure_output_dirs(base: Path, model: str) -> Path:
    out_dir = base / model
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def format_readable(payload: dict) -> str:
    model_meta = payload.get("model_meta", {})
    header = [
        f"segment_id: {payload.get('segment_id', '')}",
        f"time_range: {payload.get('start_time', '')} - {payload.get('end_time', '')}",
        f"model: {model_meta.get('provider', '')} / {model_meta.get('model', '')}",
        f"input_mode: {model_meta.get('input_mode', '')}",
        f"latency_ms: {model_meta.get('latency_ms', '')}",
    ]
    body = payload.get("summary", "") or ""
    return "\n".join(header + ["", "content:", body])



def choose_uploader(cfg: dict):
    uploader_cfg = cfg.get("uploader", {})
    mode = uploader_cfg.get("mode", "local_path")
    if mode == "base64":
        return Base64Uploader(mime_type=uploader_cfg.get("mime_type"))
    if mode == "presigned_url":
        presigned_cfg = uploader_cfg.get("presigned", {})
        return PresignedUploader(base_url=presigned_cfg.get("endpoint"))
    if mode == "oss":
        oss_cfg = uploader_cfg.get("oss", {})
        access_key_id = oss_cfg.get("access_key_id") or os.getenv("OSS_ACCESS_KEY_ID", "")
        access_key_secret = oss_cfg.get("access_key_secret") or os.getenv("OSS_ACCESS_KEY_SECRET", "")
        if isinstance(access_key_id, str) and access_key_id.upper() == "ENV":
            access_key_id = os.getenv("OSS_ACCESS_KEY_ID", "")
        if isinstance(access_key_secret, str) and access_key_secret.upper() == "ENV":
            access_key_secret = os.getenv("OSS_ACCESS_KEY_SECRET", "")
        endpoint = oss_cfg.get("endpoint") or os.getenv("OSS_ENDPOINT", "")
        bucket = oss_cfg.get("bucket") or os.getenv("OSS_BUCKET", "")
        prefix = oss_cfg.get("prefix")
        public_base_url = oss_cfg.get("public_base_url")
        return OSSUploader(
            endpoint=endpoint,
            bucket=bucket,
            access_key_id=access_key_id,
            access_key_secret=access_key_secret,
            prefix=prefix,
            public_base_url=public_base_url,
        )
    return LocalPathUploader()


def analyze_with_fallback(
    client,
    uploader,
    prompt: str,
    video_source: str,
    clip_path: Path,
    segment_id: str,
    start: str,
    end: str,
    input_modes: list[str],
    ffmpeg_bin: str,
    frames_root: Path,
    allow_fallback: bool,
    fps: float | None = None,
    use_clip: bool = False,
):
    """
    Try video mode first; on failure or invalid JSON, fall back to multiframe image mode.
    """
    # Primary attempt: video
    start_ts = time.time()
    if video_source.startswith(("http://", "https://")):
        uploaded_video = video_source
    else:
        if getattr(client, "provider", "") == "doubao":
            uploaded_video = str(clip_path)
        else:
            upload_path = clip_path if use_clip else Path(video_source)
            uploaded_video = uploader.upload(str(upload_path))
    analyze_kwargs = {
        "segment_id": segment_id,
        "start_time": start,
        "end_time": end,
        "input_mode": input_modes[0],
    }
    if fps is not None and getattr(client, "provider", "") in {"qwen", "doubao"}:
        analyze_kwargs["fps"] = fps
    rprint(f"[cyan]video_input[/cyan]: {uploaded_video}")
    raw_resp = client.analyze_video(
        uploaded_video,
        prompt,
        **analyze_kwargs,
    )
    latency_ms = int((time.time() - start_ts) * 1000)
    payload = raw_resp
    ok, err = validate_payload(payload)
    attempt_meta = {"latency_ms": latency_ms, "status": "ok" if ok else f"failed: {err}", "input_mode": input_modes[0], "raw_resp": raw_resp, "payload": payload}

    if ok or len(input_modes) <= 1 or not allow_fallback:
        return attempt_meta

    # Fallback: extract frames and call analyze_images
    frames_root.mkdir(parents=True, exist_ok=True)
    duration_sec = parse_duration_seconds(start, end)
    frame_times = evenly_spaced_times(start, duration_sec, count=4)
    frames = extract_frames(ffmpeg_bin, clip_path, frame_times, frames_root)

    start_ts = time.time()
    uploaded_frames = [uploader.upload(str(p)) for p in frames]
    raw_resp = client.analyze_images(
        uploaded_frames,
        prompt,
        segment_id=segment_id,
        start_time=start,
        end_time=end,
        input_mode=input_modes[1],
    )
    latency_ms = int((time.time() - start_ts) * 1000)
    payload = raw_resp
    ok, err = validate_payload(payload)
    return {"latency_ms": latency_ms, "status": "ok" if ok else f"failed: {err}", "input_mode": input_modes[1], "raw_resp": raw_resp, "payload": payload}


def parse_duration_seconds(start: str, end: str) -> int:
    return max(1, parse_time_to_seconds(end) - parse_time_to_seconds(start))


def compute_duration_seconds(
    start: str | None,
    end: str | None,
    default_duration: int,
    ffmpeg_bin: str,
    video_path: Path | None,
) -> int:
    if start and end:
        return parse_duration_seconds(start, end)
    if video_path is not None and video_path.exists():
        video_duration = get_video_duration_seconds(ffmpeg_bin, video_path)
        if video_duration > 0:
            return video_duration
    return default_duration


def compute_video_fps(cfg: dict, model_name: str, duration_sec: int) -> float | None:
    max_duration = int(cfg.get("processing", {}).get("max_duration_sec", 600))
    max_fps = float(cfg.get("processing", {}).get("max_video_fps", 5.0))
    provider_cfg = cfg.get("providers", {}).get(model_name, {})
    base_fps = provider_cfg.get("video_fps")
    if base_fps is None:
        return None
    if duration_sec <= max_duration:
        return float(base_fps)
    scale = duration_sec / max_duration
    return min(max_fps, float(base_fps) * scale)


def run_once(
    cfg: dict,
    segments: dict,
    models: list[str],
    input_modes: list[str],
    durations: list[int],
    fail_fast: bool,
    prompt_path: Path,
    enable_cut: bool,
) -> None:
    _ = load_schema()  # ensure schema is reachable
    uploader = choose_uploader(cfg)

    raw_videos_dir = Path(cfg.get("paths", {}).get("raw_videos_dir", "raw_videos"))
    clips_dir = Path(cfg.get("paths", {}).get("clips_dir", "clips"))
    outputs_root = Path(cfg.get("paths", {}).get("outputs_dir", "outputs"))

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_csv = outputs_root / segments["video_id"] / run_id / "summary.csv"
    report_md = outputs_root / segments["video_id"] / run_id / "report.md"
    report_rows: list[dict] = []

    for segment in segments.get("segments", []):
        center = segment.get("center_time")
        start_override = segment.get("start_time")
        end_override = segment.get("end_time")
        claim = segment.get("report_claim", "")
        for duration in durations:
            video_path_raw = str(segments["video_path"])
            if video_path_raw.startswith(("http://", "https://")):
                source_video = video_path_raw
                allow_fallback = False
            else:
                video_path_cfg = Path(video_path_raw)
                allow_fallback = True
                if video_path_cfg.is_absolute():
                    source_video = video_path_cfg
                elif video_path_cfg.parts and video_path_cfg.parts[0] == raw_videos_dir.name:
                    source_video = video_path_cfg
                else:
                    source_video = raw_videos_dir / video_path_cfg
            ffmpeg_bin = cfg.get("ffmpeg", {}).get("binary", "ffmpeg")
            if not enable_cut and isinstance(source_video, Path):
                full_duration = get_video_duration_seconds(ffmpeg_bin, source_video)
                if full_duration > 0:
                    start, end = "00:00:00", format_seconds(full_duration)
                else:
                    start, end = compute_window(center, duration // 2, duration // 2)
            elif start_override and end_override:
                start, end = start_override, end_override
            elif isinstance(source_video, Path):
                full_duration = get_video_duration_seconds(ffmpeg_bin, source_video)
                if full_duration > 0:
                    start, end = "00:00:00", format_seconds(full_duration)
                else:
                    start, end = compute_window(center, duration // 2, duration // 2)
            else:
                start, end = compute_window(center, duration // 2, duration // 2)
            duration_sec = compute_duration_seconds(
                start,
                end,
                duration,
                ffmpeg_bin,
                source_video if isinstance(source_video, Path) else None,
            )
            clip_path = clips_dir / segments["video_id"] / f"{segment['segment_id']}_{duration_sec}s.mp4"
            clip_path.parent.mkdir(parents=True, exist_ok=True)

            should_cut = bool(enable_cut and duration_sec <= int(cfg.get("processing", {}).get("max_duration_sec", 600)))
            if isinstance(source_video, Path) and should_cut:
                cp = cut_clip(ffmpeg_bin, source_video, start, duration_sec, clip_path)
                if cp.returncode != 0:
                    rprint(f"[red]ffmpeg failed for {segment['segment_id']}[/red]\n{cp.stderr}")
                    if fail_fast:
                        return
                    continue

            prompt_template = prompt_path.read_text(encoding="utf-8")
            prompt = prompt_template.replace("{REPORT_CLAIM}", claim)

            for model_name in models:
                try:
                    provider_cfg = cfg["providers"][model_name]
                    client = create_client(model_name, provider_cfg)
                except Exception as exc:  # noqa: BLE001
                    rprint(f"[yellow]Skip model {model_name}: {exc}[/yellow]")
                    if fail_fast:
                        return
                    continue

                out_dir = ensure_output_dirs(outputs_root / segments["video_id"] / run_id, model_name)

                video_input = str(clip_path) if (isinstance(source_video, Path) and should_cut) else str(source_video)
                fps = compute_video_fps(cfg, model_name, duration_sec)
                attempt = analyze_with_fallback(
                    client,
                    uploader,
                    prompt,
                    video_input,
                    clip_path,
                    segment["segment_id"],
                    start,
                    end,
                    input_modes,
                    ffmpeg_bin,
                    frames_root=clip_path.parent / "frames",
                    allow_fallback=allow_fallback,
                    fps=fps,
                    use_clip=should_cut,
                )

                payload = attempt["payload"]
                status = attempt["status"]
                input_mode_used = attempt["input_mode"]
                latency_ms = attempt["latency_ms"]
                raw_resp = attempt["raw_resp"]

                json_out = out_dir / f"{segment['segment_id']}_{duration}s.json"
                raw_out = out_dir / f"{segment['segment_id']}_{duration}s.raw.txt"
                readable_out = out_dir / f"{segment['segment_id']}_{duration}s.readable.txt"
                json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                raw_out.write_text(json.dumps(raw_resp, ensure_ascii=False, indent=2), encoding="utf-8")
                readable_out.write_text(format_readable(payload), encoding="utf-8")

                row = {
                    "run_id": run_id,
                    "video_id": segments["video_id"],
                    "segment_id": segment["segment_id"],
                    "model": model_name,
                    "input_mode": input_mode_used,
                    "duration": duration_sec,
                    "latency_ms": latency_ms,
                    "status": status,
                }
                append_summary_row(summary_csv, row)
                report_rows.append(row)
    write_report(report_md, report_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classroom VLM segment analyzer")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="Run analysis for given segments and models")
    run_parser.add_argument("--segments", required=True, type=Path)
    run_parser.add_argument("--models", required=True, help="Comma-separated model names")
    run_parser.add_argument("--input-modes", default="video", help="Comma-separated input modes (video,multiframe,image)")
    run_parser.add_argument("--durations", default="60", help="Comma-separated durations in seconds")
    run_parser.add_argument("--config", default="config.yaml", type=Path)
    run_parser.add_argument("--prompt", default="prompts/prompt_af.txt", help="Prompt file path")
    run_parser.add_argument("--fail-fast", action="store_true")
    run_parser.add_argument("--enable-cut", action="store_true", help="Cut local video into clip before upload")

    sweep_parser = sub.add_parser("sweep", help="Run boundary tests")
    sweep_parser.add_argument("--segments", required=True, type=Path)
    sweep_parser.add_argument("--models", required=True, help="Comma-separated model names")
    sweep_parser.add_argument("--input-modes", default="video,multiframe,image")
    sweep_parser.add_argument("--durations", default="10,30,60,120,300")
    sweep_parser.add_argument("--config", default="config.yaml", type=Path)
    sweep_parser.add_argument("--prompt", default="prompts/prompt_v1.txt", help="Prompt file path")
    sweep_parser.add_argument("--fail-fast", action="store_true")
    sweep_parser.add_argument("--enable-cut", action="store_true", help="Cut local video into clip before upload")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    segments = load_segments(args.segments)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    input_modes = [m.strip() for m in args.input_modes.split(",") if m.strip()]
    durations = [int(d) for d in args.durations.split(",") if d.strip()]

    run_once(cfg, segments, models, input_modes, durations, args.fail_fast, Path(args.prompt), args.enable_cut)


if __name__ == "__main__":
    main()
