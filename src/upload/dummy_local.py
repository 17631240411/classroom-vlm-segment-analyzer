from .base import Uploader


class LocalPathUploader(Uploader):
    def __init__(self):
        self.mode = "local_path"

    def upload(self, path: str) -> str:
        if path.startswith(("http://", "https://")):
            return path
        return path
