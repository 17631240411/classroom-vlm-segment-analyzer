from __future__ import annotations

from typing import Any

from openai import OpenAI

try:
    from zai import ZhipuAiClient
except Exception:  # noqa: BLE001
    ZhipuAiClient = None


class QwenTextClient:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout: int = 60,
        max_retries: int = 1,
        enable_thinking: bool | None = None,
        thinking_budget: int | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("QwenTextClient requires api_key. Set QWEN_API_KEY or DASHSCOPE_API_KEY.")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.enable_thinking = enable_thinking
        self.thinking_budget = thinking_budget
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=timeout, max_retries=max_retries)

    def _extra_body(self) -> dict[str, Any] | None:
        extra_body: dict[str, Any] = {}
        if bool(self.enable_thinking):
            extra_body["enable_thinking"] = True
            if self.thinking_budget is not None:
                extra_body["thinking_budget"] = int(self.thinking_budget)
        return extra_body or None

    def _maybe_fix_mojibake(self, text: str) -> str:
        if not text:
            return text
        if any(token in text for token in ("Ã", "Â", "â", "è", "é", "ä", "ö", "ü", "ï")):
            try:
                return text.encode("latin1").decode("utf-8")
            except Exception:
                return text
        return text

    def chat(self, messages: list[dict[str, Any]]) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=False,
            extra_body=self._extra_body(),
        )
        try:
            content = response.choices[0].message.content or ""
            return self._maybe_fix_mojibake(content)
        except Exception:
            return ""

    def chat_raw(self, messages: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=False,
            extra_body=self._extra_body(),
        )
        raw = response.model_dump() if hasattr(response, "model_dump") else dict(response)
        try:
            content = response.choices[0].message.content or ""
        except Exception:
            content = ""
        return self._maybe_fix_mojibake(content), raw


class GLMTextClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        timeout: int = 60,
        max_retries: int = 1,
        thinking_enabled: bool | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("GLMTextClient requires api_key. Set GLM_API_KEY.")
        if ZhipuAiClient is None:
            raise ImportError("zai-sdk is required for GLMTextClient. Install with: pip install zai-sdk")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.thinking_enabled = thinking_enabled
        self.client = ZhipuAiClient(api_key=self.api_key)

    def _to_dict(self, obj: Any) -> dict[str, Any]:
        if isinstance(obj, dict):
            return obj
        for attr in ("model_dump", "dict", "to_dict"):
            if hasattr(obj, attr):
                return getattr(obj, attr)()
        return {"raw": str(obj)}

    def chat(self, messages: list[dict[str, Any]]) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            thinking={"type": "enabled"} if self.thinking_enabled else None,
        )
        try:
            return response.choices[0].message.content or ""
        except Exception:
            return ""

    def chat_raw(self, messages: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            thinking={"type": "enabled"} if self.thinking_enabled else None,
        )
        raw = self._to_dict(response)
        try:
            content = response.choices[0].message.content or ""
        except Exception:
            content = ""
        return content, raw
