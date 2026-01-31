import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()  # load .env into environment


def _apply_env_overrides(cfg: dict) -> dict:
    providers = cfg.get("providers", {})
    for name, provider_cfg in providers.items():
        api_key = provider_cfg.get("api_key")
        env_candidates = [
            f"{name.upper()}_API_KEY",
            "DASHSCOPE_API_KEY" if name.lower() == "qwen" else None,
            "ARK_API_KEY" if name.lower() == "doubao" else None,
        ]
        env_candidates = [e for e in env_candidates if e]
        if not api_key or (isinstance(api_key, str) and api_key.upper() == "ENV"):
            for env_name in env_candidates:
                env_val = os.getenv(env_name, "")
                if env_val:
                    provider_cfg["api_key"] = env_val
                    break
    return cfg


def load_config(path: str | Path) -> dict:
    cfg_path = Path(path)
    with cfg_path.open('r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    return _apply_env_overrides(data)
