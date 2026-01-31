from abc import ABC, abstractmethod


class Uploader(ABC):
    mode: str

    @abstractmethod
    def upload(self, path: str) -> str:
        ...
