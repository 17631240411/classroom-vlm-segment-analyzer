from __future__ import annotations

from typing import Any, Protocol

from .protocols import AgentState, Plan, ToolCall, ToolResult
from .llm_client import QwenTextClient
from .tools.base import ToolRegistry
from .planner import render_prompt
from ..validator import validate_payload


class Planner(Protocol):
    def plan(
        self,
        question: str,
        segments: dict[str, Any],
        models: list[str],
        input_modes: list[str],
        durations: list[int],
        cfg: dict[str, Any],
    ) -> Plan:
        ...


class Worker:
    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry

    def execute(self, call: ToolCall) -> ToolResult:
        return self.registry.run(call)


class Critic:
    def review(self, result: ToolResult) -> ToolResult:
        if result.payload is None:
            result.ok = False
            result.error = result.error or "empty_payload"
            return result

        ok, err = validate_payload(result.payload)
        result.ok = ok
        if not ok:
            result.error = err or "validation_failed"
            result.meta["validation_error"] = err
        return result


class Aggregator:
    def aggregate(self, question: str, results: list[ToolResult]) -> str:
        lines = [f"Question: {question}", ""]
        for result in results:
            status = "ok" if result.ok else f"failed: {result.error}"
            summary = ""
            if result.payload:
                summary = result.payload.get("summary", "")
            lines.append(f"- {result.model_name} / {result.segment_id}: {status}")
            if summary:
                lines.append(f"  summary: {summary}")
        return "\n".join(lines)


class LLMAggregator:
    def __init__(self, client: QwenTextClient, template_path: str) -> None:
        self.client = client
        from pathlib import Path

        self._template = Path(template_path).read_text(encoding="utf-8")
        self.last_prompt: str | None = None
        self.last_raw_response: dict[str, Any] | None = None
        self.last_output_text: str | None = None

    def aggregate(self, question: str, results: list[ToolResult]) -> str:
        lines = []
        for result in results:
            status = "ok" if result.ok else f"failed: {result.error}"
            summary = ""
            if result.payload:
                summary = result.payload.get("summary", "")
            lines.append(
                {
                    "segment_id": result.segment_id,
                    "duration_sec": result.duration_sec,
                    "model_name": result.model_name,
                    "category": result.category,
                    "subquestion": result.subquestion,
                    "status": status,
                    "summary": summary,
                }
            )
        import json

        prompt = (
            self._template.replace("{QUESTION}", question)
            .replace("{RESULTS}", json.dumps(lines, ensure_ascii=False, indent=2))
        )
        messages = [
            {"role": "system", "content": "You are a careful summarizer."},
            {"role": "user", "content": prompt},
        ]
        self.last_prompt = prompt
        content, raw = self.client.chat_raw(messages)
        self.last_output_text = content
        self.last_raw_response = raw
        return content


class Expander:
    def __init__(self, client: QwenTextClient, template_path: str, max_subquestions: int | None = None) -> None:
        self.client = client
        from pathlib import Path

        self._template = Path(template_path).read_text(encoding="utf-8")
        self.max_subquestions = max_subquestions
        self.logs: list[dict[str, Any]] = []

    def _build_prompt(self, question: str, category: str, category_question: str) -> str:
        return (
            self._template.replace("{QUESTION}", question)
            .replace("{CATEGORY}", category)
            .replace("{CATEGORY_QUESTION}", category_question)
        )

    def _parse(self, content: str) -> list[str] | None:
        import json

        text = content.strip()
        if "```" in text:
            text = text.replace("```json", "").replace("```", "").strip()
        if not text.startswith("{") or not text.endswith("}"):
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end != -1 and end > start:
                text = text[start : end + 1]
        try:
            data = json.loads(text)
        except Exception:
            return None
        subquestions = data.get("subquestions")
        if not isinstance(subquestions, list) or not subquestions:
            return None
        cleaned = [str(q).strip() for q in subquestions if str(q).strip()]
        if not cleaned:
            return None
        if self.max_subquestions is not None:
            return cleaned[: self.max_subquestions]
        return cleaned

    def expand(self, question: str, category: str, category_question: str) -> list[str]:
        prompt = self._build_prompt(question, category, category_question)
        messages = [
            {"role": "system", "content": "You generate subquestions and return JSON only."},
            {"role": "user", "content": prompt},
        ]
        content, raw = self.client.chat_raw(messages)
        subquestions = self._parse(content) or [category_question]
        self.logs.append(
            {
                "category": category,
                "category_question": category_question,
                "prompt": prompt,
                "output_text": content,
                "raw_response": raw,
                "subquestions": subquestions,
            }
        )
        return subquestions


class Coordinator:
    def __init__(
        self,
        planner: Planner,
        worker: Worker,
        critic: Critic,
        aggregator: Aggregator,
        prompt_template: str,
        expander: Expander | None = None,
        enable_context_pass: bool = False,
        max_context_items: int = 3,
    ) -> None:
        self.planner = planner
        self.worker = worker
        self.critic = critic
        self.aggregator = aggregator
        self.expander = expander
        self.prompt_template = prompt_template
        self.enable_context_pass = enable_context_pass
        self.max_context_items = max_context_items

    def run(
        self,
        question: str,
        segments: dict[str, Any],
        models: list[str],
        input_modes: list[str],
        durations: list[int],
        cfg: dict[str, Any],
    ) -> AgentState:
        state = AgentState(question=question)
        state.plan = self.planner.plan(question, segments, models, input_modes, durations, cfg)
        results: list[ToolResult] = []
        seg_index = {s["segment_id"]: s for s in segments.get("segments", [])}
        tool_calls = state.plan.tool_calls
        if self.expander is not None:
            expanded: list[ToolCall] = []
            for call in tool_calls:
                category = call.category or "category"
                subquestions = self.expander.expand(question, category, call.subquestion)
                claim = seg_index.get(call.segment_id, {}).get("report_claim", "")
                for subq in subquestions:
                    expanded.append(
                        ToolCall(
                            tool_name=call.tool_name,
                            model_name=call.model_name,
                            video_source=call.video_source,
                            clip_path=call.clip_path,
                            segment_id=call.segment_id,
                            start_time=call.start_time,
                            end_time=call.end_time,
                            duration_sec=call.duration_sec,
                            prompt=render_prompt(self.prompt_template, claim, question, subq),
                            subquestion=subq,
                            category=category,
                            input_modes=call.input_modes,
                            meta=call.meta,
                        )
                    )
            tool_calls = expanded

        for call in tool_calls:
            if self.enable_context_pass and results:
                context_text = self._build_context_text(results)
                call.prompt = f"{call.prompt}\n\nPrior context:\n{context_text}"
            result = self.worker.execute(call)
            results.append(self.critic.review(result))
        state.results = results
        state.final_answer = self.aggregator.aggregate(question, results)
        return state

    def _build_context_text(self, results: list[ToolResult]) -> str:
        context_items = results[-self.max_context_items :]
        lines = []
        for item in context_items:
            summary = ""
            if item.payload:
                summary = item.payload.get("summary", "") or ""
            lines.append(f"- {item.category or 'unknown'}: {summary.strip()}")
        return "\n".join(lines)
