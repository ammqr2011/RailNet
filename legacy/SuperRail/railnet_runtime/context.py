"""RuntimeContext: aktivasyonlar, pozisyon bilgisi, debug trace."""

from __future__ import annotations

from typing import Any

from .tensor import TensorValue


class RuntimeContext:
    def __init__(self):
        self.values: dict[str, TensorValue] = {}
        self.trace: list[dict] = []
        self.position_ids: Any = None

    def set(self, name: str, value: TensorValue) -> None:
        self.values[name] = value

    def get(self, name: str) -> TensorValue:
        try:
            return self.values[name]
        except KeyError:
            from .errors import RuntimeError as _RE

            raise _RE(f"unknown intermediate tensor: {name}") from None
