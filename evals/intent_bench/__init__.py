"""Objective coding benchmark suite for Vanilla (A) vs Actor-Intent (B) vs Closed-Loop+Jev (D)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class BenchTask:
    name: str
    suite: str
    files: dict[str, str]
    prompts: list[str]
    grade: Callable[[Path, dict[str, bool]], dict[str, bool]]
    readonly_turns: tuple[int, ...] = ()
    steer_after_step: int | None = None
    steer_text: str | None = None
    max_iterations: int = 24
