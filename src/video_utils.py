import subprocess
from pathlib import Path
from typing import Tuple


def parse_time_to_seconds(time_str: str) -> int:
    parts = time_str.split(":")
    parts = [int(p) for p in parts]
    if len(parts) == 3:
        h, m, s = parts
    elif len(parts) == 2:
        h = 0
        m, s = parts
    else:
        raise ValueError(f"Invalid time format: {time_str}")
    return h * 3600 + m * 60 + s


def format_seconds(sec: int) -> str:
    h = sec // 3600
    m = (sec % 3600) // 60
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def compute_window(center: str, before: int, after: int) -> Tuple[str, str]:
    center_s = parse_time_to_seconds(center)
    start = max(center_s - before, 0)
    end = center_s + after
    return format_seconds(start), format_seconds(end)


def evenly_spaced_times(start: str, duration: int, count: int) -> list[str]:
    """Return `count` evenly spaced HH:MM:SS strings inside the [start, start+duration] window."""
    start_s = parse_time_to_seconds(start)
    times = []
    step = duration / (count + 1)
    for i in range(count):
        t = start_s + int((i + 1) * step)
        times.append(format_seconds(t))
    return times


def cut_clip(ffmpeg_bin: str, video_path: Path, start: str, duration: int, output_path: Path) -> subprocess.CompletedProcess:
    cmd = [ffmpeg_bin, "-y", "-ss", start, "-i", str(video_path), "-t", str(duration), "-c", "copy", str(output_path)]
    return subprocess.run(cmd, capture_output=True, text=True)


def get_video_duration_seconds(ffmpeg_bin: str, video_path: Path) -> int:
    cmd = [
        ffmpeg_bin.replace("ffmpeg", "ffprobe"),
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            return 0
        return int(float(result.stdout.strip()))
    except Exception:
        return 0
