import time
from pathlib import Path
from typing import Any, List

from openai import OpenAI

from .base_client import VLMClient


class DoubaoClient(VLMClient):
    """
    OpenAI-compatible client for Volcengine Ark (Doubao) models.
    Uses Responses API with file_id or video_url input.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout: int = 60,
        max_retries: int = 1,
        video_fps: float | None = None,
    ):
        if not api_key:
            raise ValueError("DoubaoClient requires api_key. Set ARK_API_KEY or DOUBAO_API_KEY.")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.video_fps = video_fps
        self.provider = "doubao"
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=timeout, max_retries=max_retries)
        self._file_cache: dict[str, str] = {}

    def _ensure_http(self, path_or_url: str) -> str:
        if path_or_url.startswith(("http://", "https://", "data:", "file://")):
            return path_or_url
        if Path(path_or_url).exists():
            return str(Path(path_or_url))
        return path_or_url

    def _wait_for_file(self, file_id: str, poll_interval: float = 2.0) -> None:
        while True:
            file_obj = self.client.files.retrieve(file_id)
            status = getattr(file_obj, "status", None)
            if status != "processing":
                return
            time.sleep(poll_interval)

    def _upload_file(self, path: str, fps: float | None = None) -> str:
        cache_key = f"{path}::fps={fps}" if fps is not None else path
        cached = self._file_cache.get(cache_key)
        if cached:
            return cached
        with open(path, "rb") as handle:
            extra_body = None
            if fps is not None:
                extra_body = {"preprocess_configs": {"video": {"fps": float(fps)}}}
            file_obj = self.client.files.create(file=handle, purpose="user_data", extra_body=extra_body)
        self._wait_for_file(file_obj.id)
        self._file_cache[cache_key] = file_obj.id
        return file_obj.id

    def _responses(self, input_items: list[dict]) -> dict:
        resp = self.client.responses.create(model=self.model, input=input_items)
        return resp.model_dump() if hasattr(resp, "model_dump") else resp

    def analyze_video(self, video_url_or_path: str, prompt: str, **kwargs: Any) -> dict:
        start = time.time()
        video_ref = self._ensure_http(video_url_or_path)
        fps = kwargs.get("fps", self.video_fps)
        video_part: dict[str, Any] = {"type": "input_video"}

        if video_ref.startswith(("http://", "https://", "data:")):
            video_part["video_url"] = video_ref
        else:
            file_id = self._upload_file(video_ref, fps=fps)
            video_part["file_id"] = file_id

        if fps is not None and "video_url" in video_part:
            video_part["fps"] = float(fps)

        response = self._responses(
            [
                {
                    "role": "user",
                    "content": [
                        video_part,
                        {"type": "input_text", "text": prompt},
                    ],
                }
            ]
        )
        latency_ms = int((time.time() - start) * 1000)
        content = self._extract_content(response)
        return self._build_payload(kwargs, content, latency_ms, kwargs.get("input_mode", "video"), response)

    def analyze_images(self, image_paths: list[str], prompt: str, **kwargs: Any) -> dict:
        start = time.time()
        image_urls = [self._ensure_http(p) for p in image_paths]
        content_parts: List[dict] = [{"type": "input_text", "text": prompt}] + [
            {"type": "input_image", "image_url": url} for url in image_urls
        ]
        response = self._responses([{"role": "user", "content": content_parts}])
        latency_ms = int((time.time() - start) * 1000)
        content = self._extract_content(response)
        return self._build_payload(kwargs, content, latency_ms, kwargs.get("input_mode", "multiframe"), response)

    def _extract_content(self, response: dict) -> dict:
        try:
            output_text = response.get("output_text")
            if isinstance(output_text, str) and output_text:
                return {"summary": output_text, "raw_message": response}
            output = response.get("output") or []
            for item in output:
                content_list = item.get("content") or []
                for content in content_list:
                    if content.get("type") in {"output_text", "text"}:
                        text = content.get("text", "")
                        if text:
                            return {"summary": text, "raw_message": response}
                summary_list = item.get("summary") or []
                for summary in summary_list:
                    if summary.get("type") in {"summary_text", "text"}:
                        text = summary.get("text", "")
                        if text:
                            return {"summary": text, "raw_message": response}
            return {"summary": "", "raw_message": response}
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
