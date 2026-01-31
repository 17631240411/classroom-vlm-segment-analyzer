import json
import re
import time
from pathlib import Path
from typing import Any, List

from openai import OpenAI

from .base_client import VLMClient
from ..video_utils import parse_time_to_seconds


class QwenClient(VLMClient):
    """
    OpenAI SDK client for DashScope (Aliyun) Qwen VL models using compatible-mode endpoint.
    Expects HTTP/HTTPS URLs for video/image inputs.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout: int = 60,
        max_retries: int = 1,
        enable_thinking: bool | None = None,
        thinking_budget: int | None = None,
        video_fps: float | None = None,
    ):
        if not api_key:
            raise ValueError("QwenClient requires api_key. Set QWEN_API_KEY or DASHSCOPE_API_KEY.")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.enable_thinking = enable_thinking
        self.thinking_budget = thinking_budget
        self.video_fps = video_fps
        self.provider = "qwen"
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=timeout, max_retries=max_retries)

    def _ensure_http(self, path_or_url: str) -> str:
        if path_or_url.startswith(("http://", "https://", "data:", "file://")):
            return path_or_url
        if Path(path_or_url).exists():
            return str(Path(path_or_url))
        return path_or_url

    def _model_lower(self) -> str:
        return (self.model or "").lower()

    def _coerce_bool(self, value: Any) -> bool | None:
        if value is None:
            return None
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "y", "on"}
        return bool(value)

    def _supports_thinking_toggle(self) -> bool:
        return self._is_qwen3_vl_plus_or_flash()

    def _requires_thinking_enabled(self) -> bool:
        return self._is_qwen3_vl_235b()

    def _is_qwen3_vl_plus_or_flash(self) -> bool:
        model = self._model_lower()
        return model.startswith("qwen3-vl-plus") or model.startswith("qwen3-vl-flash")

    def _is_qwen3_vl_235b(self) -> bool:
        model = self._model_lower()
        return model.startswith("qwen3-vl-235b-a22b-thinking") or model.startswith("qwen3-vl-235b-a22b-instruct")

    def _is_qwen3_vl(self) -> bool:
        return self._model_lower().startswith("qwen3-vl-")

    def _is_qwen_vl_plus(self) -> bool:
        return self._model_lower().startswith("qwen-vl-plus")

    def _is_qwen_vl_max(self) -> bool:
        return self._model_lower().startswith("qwen-vl-max")

    def _is_qwen2_5_vl(self) -> bool:
        return self._model_lower().startswith("qwen2.5-vl")

    def _is_qvq(self) -> bool:
        return self._model_lower().startswith("qvq")

    def _qwen_vl_max_is_2gb(self) -> bool:
        model = self._model_lower()
        if model == "qwen-vl-max-latest":
            return True
        match = re.match(r"qwen-vl-max-(\d{4})-(\d{2})-(\d{2})", model)
        if not match:
            return False
        year, month, day = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
        return (year, month, day) >= (2025, 4, 8)

    def _image_count_limits(self) -> tuple[int, int]:
        if self._is_qwen3_vl_plus_or_flash() or self._is_qwen3_vl_235b():
            return 4, 2000
        if self._is_qwen3_vl() or self._is_qwen2_5_vl() or self._is_qvq():
            return 4, 512
        return 4, 80

    def _video_duration_limits(self) -> tuple[int, int]:
        if self._is_qwen3_vl_plus_or_flash() or self._is_qwen3_vl_235b():
            return 2, 3600
        if self._is_qwen3_vl() or (self._is_qwen_vl_max() and self._qwen_vl_max_is_2gb()):
            return 2, 20 * 60
        if self._is_qwen_vl_plus() or (self._is_qwen_vl_max() and not self._qwen_vl_max_is_2gb()) or self._is_qwen2_5_vl() or self._is_qvq():
            return 2, 10 * 60
        return 2, 40

    def _validate_video_source(self, video_url_or_path: str) -> None:
        if video_url_or_path.startswith("data:"):
            base64_part = video_url_or_path.split("base64,", 1)[-1]
            if len(base64_part) > 10 * 1024 * 1024:
                raise ValueError("Qwen video base64 payload must be < 10MB.")
            return

        if video_url_or_path.startswith("file://"):
            local_path = video_url_or_path.replace("file://", "", 1)
        else:
            local_path = video_url_or_path

        if Path(local_path).exists():
            size_bytes = Path(local_path).stat().st_size
            if size_bytes > 100 * 1024 * 1024:
                raise ValueError("Qwen video local file must be <= 100MB.")

    def _validate_video_duration(self, start_time: str | None, end_time: str | None) -> None:
        if not start_time or not end_time:
            return
        duration = max(0, parse_time_to_seconds(end_time) - parse_time_to_seconds(start_time))
        min_sec, max_sec = self._video_duration_limits()
        if duration < min_sec or duration > max_sec:
            raise ValueError(f"Qwen video duration {duration}s out of range ({min_sec}-{max_sec}s) for model {self.model}.")

    def _chat(
        self,
        messages: list[dict],
        stream: bool = False,
        extra_body: dict | None = None,
        stream_options: dict | None = None,
    ) -> dict:
        if not stream:
            return self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                stream=False,
                extra_body=extra_body,
            ).model_dump()

        chunks = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=True,
            extra_body=extra_body,
            stream_options=stream_options,
        )
        reasoning_parts: list[str] = []
        answer_parts: list[str] = []
        usage = None
        for chunk in chunks:
            if not getattr(chunk, "choices", None):
                usage = getattr(chunk, "usage", None)
                continue
            delta = chunk.choices[0].delta
            reasoning = getattr(delta, "reasoning_content", None)
            if reasoning:
                reasoning_parts.append(reasoning)
            content = getattr(delta, "content", None)
            if content:
                answer_parts.append(content)

        message: dict = {"content": "".join(answer_parts)}
        if reasoning_parts:
            message["reasoning_content"] = "".join(reasoning_parts)

        resp: dict = {"choices": [{"message": message}]}
        if usage is not None:
            resp["usage"] = usage.model_dump() if hasattr(usage, "model_dump") else usage
        return resp

    def _resolve_thinking(self, **kwargs: Any) -> tuple[bool | None, dict | None]:
        enable_thinking_raw = kwargs.get("enable_thinking", self.enable_thinking)
        enable_thinking = self._coerce_bool(enable_thinking_raw)
        thinking_budget = kwargs.get("thinking_budget", self.thinking_budget)
        extra_body: dict = {}

        if self._supports_thinking_toggle():
            if enable_thinking is not None:
                extra_body["enable_thinking"] = bool(enable_thinking)
            if thinking_budget is not None and bool(enable_thinking):
                extra_body["thinking_budget"] = int(thinking_budget)
            return enable_thinking, extra_body or None

        if self._requires_thinking_enabled():
            extra_body["enable_thinking"] = True
            if thinking_budget is not None:
                extra_body["thinking_budget"] = int(thinking_budget)
            return True, extra_body

        return None, None

    def _maybe_fix_mojibake(self, text: str) -> str:
        if not text:
            return text
        if any(token in text for token in ("Ã", "â", "ï", "�")):
            try:
                return text.encode("latin1").decode("utf-8")
            except Exception:
                return text
        return text

    def _parse_json_content(self, text: str) -> dict | None:
        if not text:
            return None
        stripped = text.strip()
        if not (stripped.startswith("{") and stripped.endswith("}")):
            return None
        try:
            return json.loads(stripped)
        except Exception:
            return None

    def analyze_video(self, video_url_or_path: str, prompt: str, **kwargs: Any) -> dict:
        start = time.time()
        video_url = self._ensure_http(video_url_or_path)
        enable_thinking, extra_body = self._resolve_thinking(**kwargs)
        stream = kwargs.get("stream", True if enable_thinking else False)
        fps = kwargs.get("fps", self.video_fps)
        self._validate_video_source(video_url)
        self._validate_video_duration(kwargs.get("start_time"), kwargs.get("end_time"))
        if fps is not None and not (0.1 <= float(fps) <= 10.0):
            raise ValueError("Qwen video fps must be between 0.1 and 10.")
        messages = [
            {"role": "system", "content": "You are a video analysis assistant."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "video_url",
                        "video_url": {"url": video_url},
                        **({"fps": float(fps)} if fps is not None else {}),
                    },
                ],
            },
        ]
        response = self._chat(
            messages,
            stream=stream,
            extra_body=extra_body,
            stream_options={"include_usage": True} if stream else None,
        )
        latency_ms = int((time.time() - start) * 1000)
        content = self._extract_content(response)
        return self._build_payload(kwargs, content, latency_ms, kwargs.get("input_mode", "video"), response)

    def analyze_images(self, image_paths: list[str], prompt: str, **kwargs: Any) -> dict:
        start = time.time()
        image_urls = [self._ensure_http(p) for p in image_paths]
        min_count, max_count = self._image_count_limits()
        if len(image_urls) < min_count or len(image_urls) > max_count:
            raise ValueError(f"Qwen image list must be between {min_count} and {max_count} images for model {self.model}.")
        enable_thinking, extra_body = self._resolve_thinking(**kwargs)
        stream = kwargs.get("stream", True if enable_thinking else False)
        content_parts: List[dict] = [{"type": "text", "text": prompt}] + [
            {"type": "image_url", "image_url": {"url": url}} for url in image_urls
        ]
        messages = [
            {"role": "system", "content": "You are an image sequence analysis assistant."},
            {"role": "user", "content": content_parts},
        ]
        response = self._chat(
            messages,
            stream=stream,
            extra_body=extra_body,
            stream_options={"include_usage": True} if stream else None,
        )
        latency_ms = int((time.time() - start) * 1000)
        content = self._extract_content(response)
        return self._build_payload(kwargs, content, latency_ms, kwargs.get("input_mode", "multiframe"), response)

    def _extract_content(self, response: dict) -> dict:
        # Minimal extraction: take first choice message content. Caller can post-process as needed.
        try:
            msg = response["choices"][0]["message"]
            raw_content = msg.get("content", "")
            fixed_content = self._maybe_fix_mojibake(raw_content)
            parsed = self._parse_json_content(fixed_content)
            return {
                "summary": parsed.get("summary", "") if isinstance(parsed, dict) else fixed_content,
                "raw_message": msg,
                "parsed": parsed,
            }
        except Exception:
            return {"summary": "", "raw_message": response}

    def _build_payload(self, kwargs: Any, content: dict, latency_ms: int, input_mode: str, raw_resp: dict) -> dict:
        parsed = content.get("parsed") if isinstance(content, dict) else None
        return {
            "segment_id": kwargs.get("segment_id", "unknown"),
            "start_time": kwargs.get("start_time", "00:00:00"),
            "end_time": kwargs.get("end_time", "00:00:00"),
            "summary": content.get("summary", ""),
            "observations": (parsed or {}).get("observations", []),
            "evidence": (parsed or {}).get("evidence", []),
            "student_engagement_findings": (parsed or {}).get("student_engagement_findings", []),
            "teacher_activity": (parsed or {}).get("teacher_activity", []),
            "inferences": (parsed or {}).get("inferences", []),
            "recommendations": (parsed or {}).get("recommendations", []),
            "uncertainty": (parsed or {}).get("uncertainty", []),
            "model_meta": {
                "provider": self.provider,
                "model": self.model,
                "input_mode": input_mode,
                "latency_ms": latency_ms,
                "retries": kwargs.get("retries", 0),
            },
            "raw_api_response": raw_resp,
        }
