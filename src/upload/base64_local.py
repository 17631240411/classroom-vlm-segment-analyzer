import base64
import mimetypes
from pathlib import Path

from .base import Uploader


class Base64Uploader(Uploader):
    def __init__(self, mime_type: str | None = None):
        self.mode = "base64"
        self.mime_type = mime_type

    def upload(self, path: str) -> str:
        if path.startswith(("http://", "https://")):
            return path
        file_path = Path(path)
        data = file_path.read_bytes()
        mime = self.mime_type or mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
        encoded = base64.b64encode(data).decode("ascii")
        return f"data:{mime};base64,{encoded}"
