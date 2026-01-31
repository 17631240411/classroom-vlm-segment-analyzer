from __future__ import annotations

import mimetypes
from pathlib import Path

import oss2

from .base import Uploader


class OSSUploader(Uploader):
    def __init__(
        self,
        endpoint: str,
        bucket: str,
        access_key_id: str,
        access_key_secret: str,
        prefix: str | None = None,
        public_base_url: str | None = None,
    ) -> None:
        if not endpoint or not bucket:
            raise ValueError("OSSUploader requires endpoint and bucket.")
        if not access_key_id or not access_key_secret:
            raise ValueError("OSSUploader requires access_key_id and access_key_secret.")
        self.endpoint = endpoint.replace("https://", "").replace("http://", "")
        self.bucket_name = bucket
        self.prefix = (prefix or "").strip("/")
        auth = oss2.Auth(access_key_id, access_key_secret)
        self.bucket = oss2.Bucket(auth, f"https://{self.endpoint}", self.bucket_name)
        if public_base_url:
            self.public_base_url = public_base_url.rstrip("/")
        else:
            self.public_base_url = f"https://{self.bucket_name}.{self.endpoint}"

    def upload(self, path: str) -> str:
        file_path = Path(path)
        key_name = file_path.name
        if self.prefix:
            key_name = f"{self.prefix}/{key_name}"
        try:
            self.bucket.head_object(key_name)
            return f"{self.public_base_url}/{key_name}"
        except oss2.exceptions.NoSuchKey:
            pass
        content_type = mimetypes.guess_type(file_path.name)[0]
        headers = {}
        if content_type:
            headers["Content-Type"] = content_type
        self.bucket.put_object_from_file(key_name, str(file_path), headers=headers)
        return f"{self.public_base_url}/{key_name}"
