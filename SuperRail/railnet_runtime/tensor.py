"""TensorValue: executor ici tasanir deger + meta."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class TensorValue:
    name: str
    value: Any
    shape: tuple
    dtype: str
    device: str = "cpu"
