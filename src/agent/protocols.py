from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class Message:
    role: str
    content: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ToolCall:
    tool_name: str
    model_name: str
    video_source: str | Path
    clip_path: Path
    segment_id: str
    start_time: str
    end_time: str
    duration_sec: int
    prompt: str
    subquestion: str
    category: str
    input_modes: list[str]
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ToolResult:
    tool_name: str
    model_name: str
    segment_id: str
    ok: bool
    payload: dict[str, Any] | None
    raw_response: dict[str, Any] | None
    meta: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    duration_sec: int | None = None
    prompt: str | None = None
    subquestion: str | None = None
    category: str | None = None


@dataclass(slots=True)
class Plan:
    tool_calls: list[ToolCall]


@dataclass(slots=True)
class AgentState:
    question: str
    messages: list[Message] = field(default_factory=list)
    plan: Plan | None = None
    results: list[ToolResult] = field(default_factory=list)
    final_answer: str | None = None
