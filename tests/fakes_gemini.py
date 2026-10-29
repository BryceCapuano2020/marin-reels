"""Fake google-genai client used by scoring/caption tests (no network)."""

from types import SimpleNamespace
from typing import Any


def response(text: str | None, prompt: int = 1000, out: int = 200, thoughts: int = 0) -> Any:
    usage = SimpleNamespace(
        prompt_token_count=prompt, response_token_count=out, thoughts_token_count=thoughts
    )
    return SimpleNamespace(text=text, usage_metadata=usage)


class ApiError(Exception):
    def __init__(self, code: int) -> None:
        super().__init__(f"HTTP {code}")
        self.code = code


class FakeClient:
    """``script`` items are response objects or exceptions, consumed in order (last repeats)."""

    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []
        self.uploads: list[str] = []
        self.deleted: list[str] = []
        self.models = SimpleNamespace(generate_content=self._generate)
        self.files = SimpleNamespace(upload=self._upload, get=self._get, delete=self._delete)

    def _generate(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, Exception):
            raise item
        return item

    def _upload(self, file: str, config: Any = None) -> Any:
        self.uploads.append(file)
        return SimpleNamespace(
            name=f"files/{len(self.uploads)}",
            uri=f"https://files/{len(self.uploads)}",
            state=SimpleNamespace(name="PROCESSING"),
        )

    def _get(self, name: str) -> Any:
        return SimpleNamespace(
            name=name, uri="https://" + name, state=SimpleNamespace(name="ACTIVE")
        )

    def _delete(self, name: str) -> None:
        self.deleted.append(name)
