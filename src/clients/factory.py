from typing import Dict, Type
from .base_client import VLMClient
from .qwen_client import QwenClient
from .ernie_client import ErnieClient
from .glm_client import GLMClient
from .yi_client import YiClient
from .doubao_client import DoubaoClient


CLIENTS: Dict[str, Type[VLMClient]] = {
    "qwen": QwenClient,
    "ernie": ErnieClient,
    "glm": GLMClient,
    "yi": YiClient,
    "doubao": DoubaoClient,
}


def create_client(provider: str, cfg: dict) -> VLMClient:
    cls = CLIENTS.get(provider)
    if not cls:
        raise ValueError(f"Unknown provider '{provider}'")
    if provider == "qwen":
        return cls(
            api_key=cfg.get("api_key", ""),
            base_url=cfg.get("base_url", ""),
            model=cfg.get("model", ""),
            timeout=cfg.get("timeout", 60),
            max_retries=cfg.get("max_retries", 1),
            enable_thinking=cfg.get("enable_thinking"),
            thinking_budget=cfg.get("thinking_budget"),
            video_fps=cfg.get("video_fps"),
        )
    if provider == "glm":
        return cls(
            api_key=cfg.get("api_key", ""),
            base_url=cfg.get("base_url", ""),
            model=cfg.get("model", ""),
            timeout=cfg.get("timeout", 60),
            max_retries=cfg.get("max_retries", 1),
            thinking_enabled=cfg.get("thinking_enabled"),
        )
    if provider == "doubao":
        return cls(
            api_key=cfg.get("api_key", ""),
            base_url=cfg.get("base_url", ""),
            model=cfg.get("model", ""),
            timeout=cfg.get("timeout", 60),
            max_retries=cfg.get("max_retries", 1),
            video_fps=cfg.get("video_fps"),
        )
    return cls(
        api_key=cfg.get("api_key", ""),
        base_url=cfg.get("base_url", ""),
        model=cfg.get("model", ""),
        timeout=cfg.get("timeout", 60),
        max_retries=cfg.get("max_retries", 1),
    )
