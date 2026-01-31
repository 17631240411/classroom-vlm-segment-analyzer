import subprocess
from pathlib import Path
from typing import Iterable


def extract_frames(ffmpeg_bin: str, video_path: Path, times: Iterable[str], output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for idx, t in enumerate(times):
        out_file = output_dir / f"frame_{idx:03d}.jpg"
        cmd = [ffmpeg_bin, "-y", "-ss", t, "-i", str(video_path), "-frames:v", "1", "-q:v", "2", str(out_file)]
        subprocess.run(cmd, capture_output=True, text=True)
        outputs.append(out_file)
    return outputs
