from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from ..protocols import ToolCall, ToolResult
from ...clients.factory import create_client
from ...frames_utils import extract_frames
from ...upload.base64_local import Base64Uploader
from ...upload.dummy_local import LocalPathUploader
from ...upload.presigned_url import PresignedUploader
from ...upload.oss_sdk import OSSUploader
from ...validator import validate_payload
from ...video_utils import cut_clip, evenly_spaced_times, parse_time_to_seconds, get_video_duration_seconds


def choose_uploader(cfg: dict[str, Any]):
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


def parse_duration_seconds(start: str, end: str) -> int:
    return max(1, parse_time_to_seconds(end) - parse_time_to_seconds(start))


def compute_video_fps(cfg: dict[str, Any], model_name: str, duration_sec: int) -> float | None:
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


class VLMTool:
    def __init__(self, model_name: str, provider_cfg: dict[str, Any], cfg: dict[str, Any]) -> None:
        self.model_name = model_name
        self.name = f"vlm.{model_name}"
        self.client = create_client(model_name, provider_cfg)
        self.cfg = cfg
        self.uploader = choose_uploader(cfg)

    def _analyze_with_fallback(
        self,
        prompt: str,
        video_source: str,
        clip_path: Path,
        segment_id: str,
        start: str,
        end: str,
        input_modes: list[str],
        allow_fallback: bool,
        frames_root: Path,
        ffmpeg_bin: str,
        fps: float | None,
    ) -> dict[str, Any]:
        start_ts = time.time()
        if video_source.startswith(("http://", "https://")):
            uploaded_video = video_source
        else:
            if getattr(self.client, "provider", "") == "doubao":
                uploaded_video = str(clip_path)
            else:
                uploaded_video = self.uploader.upload(str(clip_path))

        analyze_kwargs = {
            "segment_id": segment_id,
            "start_time": start,
            "end_time": end,
            "input_mode": input_modes[0],
        }
        if fps is not None and getattr(self.client, "provider", "") in {"qwen", "doubao"}:
            analyze_kwargs["fps"] = fps
        raw_resp = self.client.analyze_video(
            uploaded_video,
            prompt,
            **analyze_kwargs,
        )
        latency_ms = int((time.time() - start_ts) * 1000)
        payload = raw_resp
        ok, err = validate_payload(payload)
        attempt_meta = {
            "latency_ms": latency_ms,
            "status": "ok" if ok else f"failed: {err}",
            "input_mode": input_modes[0],
            "raw_resp": raw_resp,
            "payload": payload,
        }

        if ok or len(input_modes) <= 1 or not allow_fallback:
            return attempt_meta

        frames_root.mkdir(parents=True, exist_ok=True)
        duration_sec = parse_duration_seconds(start, end)
        frame_times = evenly_spaced_times(start, duration_sec, count=4)
        frames = extract_frames(ffmpeg_bin, clip_path, frame_times, frames_root)

        start_ts = time.time()
        uploaded_frames = [self.uploader.upload(str(p)) for p in frames]
        raw_resp = self.client.analyze_images(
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
        return {
            "latency_ms": latency_ms,
            "status": "ok" if ok else f"failed: {err}",
            "input_mode": input_modes[1],
            "raw_resp": raw_resp,
            "payload": payload,
        }

    def run(self, call: ToolCall) -> ToolResult:
        clip_path = call.clip_path
        clip_path.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg_bin = self.cfg.get("ffmpeg", {}).get("binary", "ffmpeg")

        video_source = call.video_source
        duration_sec = call.duration_sec or 0
        if duration_sec <= 0 and isinstance(video_source, Path):
            duration_sec = get_video_duration_seconds(ffmpeg_bin, video_source)
        if isinstance(video_source, Path):
            enable_cut = bool(call.meta.get("enable_cut", False))
            if enable_cut:
                cp = cut_clip(ffmpeg_bin, video_source, call.start_time, duration_sec, clip_path)
                if cp.returncode != 0:
                    return ToolResult(
                        tool_name=call.tool_name,
                        model_name=call.model_name,
                        segment_id=call.segment_id,
                        duration_sec=duration_sec,
                        ok=False,
                        payload=None,
                        raw_response=None,
                        prompt=call.prompt,
                        subquestion=call.subquestion,
                        category=call.category,
                        error=f"ffmpeg_failed: {cp.stderr}",
                    )
                source_for_api = str(video_source)
            else:
                clip_path = video_source
                source_for_api = str(video_source)
        else:
            source_for_api = video_source

        fps = compute_video_fps(self.cfg, call.model_name, duration_sec)
        attempt = self._analyze_with_fallback(
            call.prompt,
            source_for_api,
            Path(clip_path),
            call.segment_id,
            call.start_time,
            call.end_time,
            call.input_modes,
            bool(call.meta.get("allow_fallback", False)),
            frames_root=clip_path.parent / "frames",
            ffmpeg_bin=ffmpeg_bin,
            fps=fps,
        )

        payload = attempt.get("payload")
        raw_resp = attempt.get("raw_resp")
        ok, err = validate_payload(payload)
        meta = {
            "status": attempt.get("status"),
            "latency_ms": attempt.get("latency_ms"),
            "input_mode": attempt.get("input_mode"),
            "start_time": call.start_time,
            "end_time": call.end_time,
            "input_modes": call.input_modes,
            "video_source": str(call.video_source),
        }
        if not ok and err:
            meta["validation_error"] = err

        return ToolResult(
            tool_name=call.tool_name,
            model_name=call.model_name,
            segment_id=call.segment_id,
            duration_sec=duration_sec,
            ok=ok,
            payload=payload,
            raw_response=raw_resp,
            meta=meta,
            error=None if ok else (err or "validation_failed"),
            prompt=call.prompt,
            subquestion=call.subquestion,
            category=call.category,
        )
