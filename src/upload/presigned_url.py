from .base import Uploader


class PresignedUploader(Uploader):
    def __init__(self, base_url: str | None = None):
        self.mode = "presigned_url"
        self.base_url = base_url

    def upload(self, path: str) -> str:
        raise NotImplementedError("Presigned URL upload not implemented")
