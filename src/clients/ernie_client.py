import time
from .base_client import VLMClient


class ErnieClient(VLMClient):
    def __init__(self, api_key: str, base_url: str, model: str, timeout: int = 60):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.timeout = timeout
        self.provider = "ernie"

    def analyze_video(self, video_url_or_path: str, prompt: str, **kwargs) -> dict:
        start = time.time()
        dummy = {
            "segment_id": kwargs.get("segment_id", "unknown"),
            "start_time": kwargs.get("start_time", "00:00:00"),
            "end_time": kwargs.get("end_time", "00:00:00"),
            "summary": "placeholder summary",
            "observations": [],
            "evidence": [],
            "student_engagement_findings": [],
            "teacher_activity": [],
            "inferences": [],
            "recommendations": [],
            "uncertainty": [],
            "model_meta": {
                "provider": self.provider,
                "model": self.model,
                "input_mode": kwargs.get("input_mode", "video"),
                "latency_ms": int((time.time() - start) * 1000),
                "retries": kwargs.get("retries", 0),
            },
        }
        return dummy

    def analyze_images(self, image_paths: list[str], prompt: str, **kwargs) -> dict:
        return self.analyze_video(",".join(image_paths), prompt, **kwargs, input_mode="multiframe")
