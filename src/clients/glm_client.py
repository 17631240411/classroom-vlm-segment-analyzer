import time
from pathlib import Path
from typing import Any, List

from .base_client import VLMClient

try:
    from zai import ZhipuAiClient
except Exception:  # noqa: BLE001
    ZhipuAiClient = None


class GLMClient(VLMClient):
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout: int = 60,
        max_retries: int = 1,
        thinking_enabled: bool | None = None,
    ):
        if not api_key:
            raise ValueError("GLMClient requires api_key. Set GLM_API_KEY.")
        if ZhipuAiClient is None:
            raise ImportError("zai-sdk is required for GLMClient. Install with: pip install zai-sdk")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.thinking_enabled = thinking_enabled
        self.provider = "glm"
        self.client = ZhipuAiClient(api_key=self.api_key)

    def _ensure_http(self, path_or_url: str) -> str:
        if path_or_url.startswith(("http://", "https://", "data:", "file://")):
            return path_or_url
        if Path(path_or_url).exists():
            raise ValueError("GLM client expects an HTTP/HTTPS URL; upload the file first or provide a public URL.")
        return path_or_url

    def _to_dict(self, obj: Any) -> dict:
        if isinstance(obj, dict):
            return obj
        for attr in ("model_dump", "dict", "to_dict"):
            if hasattr(obj, attr):
                return getattr(obj, attr)()
        return {"raw": str(obj)}

    def analyze_video(self, video_url_or_path: str, prompt: str, **kwargs: Any) -> dict:
        start = time.time()
        video_url = self._ensure_http(video_url_or_path)
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "video_url", "video_url": {"url": video_url}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            thinking={"type": "enabled"} if self.thinking_enabled else None,
        )
        latency_ms = int((time.time() - start) * 1000)
        response_dict = self._to_dict(response)
        content = self._extract_content(response_dict)
        return self._build_payload(kwargs, content, latency_ms, kwargs.get("input_mode", "video"), response_dict)

    def analyze_images(self, image_paths: list[str], prompt: str, **kwargs: Any) -> dict:
        start = time.time()
        image_urls = [self._ensure_http(p) for p in image_paths]
        content_parts: List[dict] = [{"type": "text", "text": prompt}] + [
            {"type": "image_url", "image_url": {"url": url}} for url in image_urls
        ]
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": content_parts,
                }
            ],
            thinking={"type": "enabled"} if self.thinking_enabled else None,
        )
        latency_ms = int((time.time() - start) * 1000)
        response_dict = self._to_dict(response)
        content = self._extract_content(response_dict)
        return self._build_payload(kwargs, content, latency_ms, kwargs.get("input_mode", "multiframe"), response_dict)

    def _extract_content(self, response: dict) -> dict:
        try:
            msg = response["choices"][0]["message"]
            return {"summary": msg.get("content", ""), "raw_message": msg}
        except Exception:
            return {"summary": "", "raw_message": response}

    def _build_payload(self, kwargs: Any, content: dict, latency_ms: int, input_mode: str, raw_resp: dict) -> dict:
        return {
            "segment_id": kwargs.get("segment_id", "unknown"),
            "start_time": kwargs.get("start_time", "00:00:00"),
            "end_time": kwargs.get("end_time", "00:00:00"),
            "summary": content.get("summary", ""),
            "observations": content.get("observations", []),
            "evidence": content.get("evidence", []),
            "student_engagement_findings": content.get("student_engagement_findings", []),
            "teacher_activity": content.get("teacher_activity", []),
            "inferences": content.get("inferences", []),
            "recommendations": content.get("recommendations", []),
            "uncertainty": content.get("uncertainty", []),
            "model_meta": {
                "provider": self.provider,
                "model": self.model,
                "input_mode": input_mode,
                "latency_ms": latency_ms,
                "retries": kwargs.get("retries", 0),
            },
            "raw_api_response": raw_resp,
        }
