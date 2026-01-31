from __future__ import annotations

from typing import Protocol

from ..protocols import ToolCall, ToolResult


class Tool(Protocol):
    name: str

    def run(self, call: ToolCall) -> ToolResult:
        ...


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def run(self, call: ToolCall) -> ToolResult:
        tool = self.get(call.tool_name)
        if tool is None:
            return ToolResult(
                tool_name=call.tool_name,
                model_name=call.model_name,
                segment_id=call.segment_id,
                duration_sec=call.duration_sec,
                ok=False,
                payload=None,
                raw_response=None,
                prompt=call.prompt,
                subquestion=call.subquestion,
                category=call.category,
                error=f"tool_not_found: {call.tool_name}",
            )
        return tool.run(call)
