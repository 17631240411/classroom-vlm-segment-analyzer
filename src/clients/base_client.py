from abc import ABC, abstractmethod
from typing import Any


class VLMClient(ABC):
    provider: str

    @abstractmethod
    def analyze_video(self, video_url_or_path: str, prompt: str, **kwargs: Any) -> dict:
        ...

    def analyze_images(self, image_paths: list[str], prompt: str, **kwargs: Any) -> dict:
        raise NotImplementedError("This client does not implement image analysis")
