from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .planner import LLMPlanner, RulePlanner
from .llm_client import QwenTextClient, GLMTextClient
from .roles import Aggregator, Coordinator, Critic, Worker, LLMAggregator, Expander
from .tools.base import ToolRegistry
from .tools.vlm_tool import VLMTool
from ..config import load_config


def load_segments(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def format_readable(payload: dict[str, Any]) -> str:
    model_meta = payload.get("model_meta", {})
    header = [
        f"segment_id: {payload.get('segment_id', '')}",
        f"time_range: {payload.get('start_time', '')} - {payload.get('end_time', '')}",
        f"model: {model_meta.get('provider', '')} / {model_meta.get('model', '')}",
        f"input_mode: {model_meta.get('input_mode', '')}",
        f"latency_ms: {model_meta.get('latency_ms', '')}",
    ]
    body = payload.get("summary", "") or ""
    return "\n".join(header + ["", "content:", body])


class MASRunner:
    def __init__(
        self,
        cfg_path: Path,
        prompt_path: Path,
        plan_prompt_path: Path,
        aggregate_prompt_path: Path,
        expand_prompt_path: Path,
    ) -> None:
        self.cfg_path = cfg_path
        self.prompt_path = prompt_path
        self.plan_prompt_path = plan_prompt_path
        self.aggregate_prompt_path = aggregate_prompt_path
        self.expand_prompt_path = expand_prompt_path
        self.cfg = load_config(cfg_path)
        self.prompt_template = prompt_path.read_text(encoding="utf-8")

    def _load_prompt_templates(self) -> dict[str, str]:
        default_template = self.prompt_template
        base_dir = self.prompt_path.parent
        templates: dict[str, str] = {}
        for key in ("A", "B", "C", "D", "E", "F"):
            path = base_dir / f"prompt_{key}.txt"
            if path.exists():
                templates[key] = path.read_text(encoding="utf-8")
            else:
                templates[key] = default_template
        return templates

    def _build_registry(self, models: list[str]) -> ToolRegistry:
        registry = ToolRegistry()
        for model_name in models:
            provider_cfg = self.cfg["providers"][model_name]
            registry.register(VLMTool(model_name, provider_cfg, self.cfg))
        return registry

    def _build_text_client(self) -> QwenTextClient | GLMTextClient | None:
        agent_cfg = self.cfg.get("agent", {})
        provider_name = (agent_cfg.get("text_provider") or "qwen").lower()
        providers = self.cfg.get("providers", {})

        if provider_name == "glm":
            provider_cfg = providers.get("glm", {})
            api_key = provider_cfg.get("api_key") or ""
            if not api_key or (isinstance(api_key, str) and api_key.upper() == "ENV"):
                return None
            model = provider_cfg.get("text_model") or provider_cfg.get("model")
            if not model:
                return None
            return GLMTextClient(
                api_key=api_key,
                model=model,
                timeout=provider_cfg.get("timeout", 60),
                max_retries=provider_cfg.get("max_retries", 1),
                thinking_enabled=provider_cfg.get("text_thinking_enabled"),
            )

        provider_cfg = providers.get("qwen", {})
        api_key = provider_cfg.get("api_key") or ""
        if not api_key or (isinstance(api_key, str) and api_key.upper() == "ENV"):
            return None
        model = provider_cfg.get("text_model") or provider_cfg.get("model")
        if not model:
            return None
        return QwenTextClient(
            api_key=api_key,
            base_url=provider_cfg.get("base_url", ""),
            model=model,
            timeout=provider_cfg.get("timeout", 60),
            max_retries=provider_cfg.get("max_retries", 1),
            enable_thinking=provider_cfg.get("text_enable_thinking"),
            thinking_budget=provider_cfg.get("text_thinking_budget"),
        )

    def run(
        self,
        question: str,
        segments_path: Path,
        models: list[str],
        input_modes: list[str],
        durations: list[int],
    ) -> dict[str, Any]:
        segments = load_segments(segments_path)
        agent_cfg = self.cfg.get("agent", {})
        enable_cut = bool(agent_cfg.get("enable_cut", False))
        registry = self._build_registry(models)
        text_client = self._build_text_client()
        prompt_templates = self._load_prompt_templates()
        if text_client:
            planner = LLMPlanner(self.prompt_path, text_client, self.plan_prompt_path, prompt_templates)
            aggregator = LLMAggregator(text_client, str(self.aggregate_prompt_path))
        else:
            planner = RulePlanner(self.prompt_path, prompt_templates)
            aggregator = Aggregator()
        expander = None
        enable_context_pass = bool(agent_cfg.get("enable_context_pass", False))
        max_context_items = int(agent_cfg.get("max_context_items", 3))
        coordinator = Coordinator(
            planner,
            Worker(registry),
            Critic(),
            aggregator,
            self.prompt_template,
            expander,
            enable_context_pass=enable_context_pass,
            max_context_items=max_context_items,
        )
        state = coordinator.run(question, segments, models, input_modes, durations, self.cfg)

        outputs_root = Path(self.cfg.get("paths", {}).get("outputs_dir", "outputs"))
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = outputs_root / "mas" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        for result in state.results:
            model_dir = run_dir / result.model_name
            model_dir.mkdir(parents=True, exist_ok=True)
            duration = result.duration_sec or 0
            base_name = f"{result.segment_id}_{duration}s.json"
            json_out = model_dir / base_name
            raw_out = model_dir / f"{result.segment_id}_{duration}s.raw.txt"
            readable_out = model_dir / f"{result.segment_id}_{duration}s.readable.txt"
            json_out.write_text(json.dumps(result.payload or {}, ensure_ascii=False, indent=2), encoding="utf-8")
            raw_out.write_text(json.dumps(result.raw_response or {}, ensure_ascii=False, indent=2), encoding="utf-8")
            if result.payload:
                readable_out.write_text(format_readable(result.payload), encoding="utf-8")

        final_out = run_dir / "final.txt"
        final_out.write_text(state.final_answer or "", encoding="utf-8")

        summary_lines = [
            "Run Summary",
            f"question: {state.question}",
        ]
        if isinstance(planner, LLMPlanner):
            summary_lines.extend(
                [
                    "",
                    "planner_input:",
                    planner.last_prompt or "",
                    "",
                    "planner_output:",
                    planner.last_output_text or "",
                ]
            )
        categories_used = sorted({r.category for r in state.results if r.category})
        summary_lines.extend(
            [
                "",
                f"tools_used: {', '.join(categories_used) if categories_used else 'none'}",
                "",
                "tool_calls:",
            ]
        )
        for result in state.results:
            summary_lines.append(
                f"- {result.category or 'unknown'} | {result.model_name} | {result.segment_id} | {result.subquestion or ''}"
            )
        if enable_context_pass:
            summary_lines.extend(
                [
                    "",
                    "context_pass:",
                ]
            )
            for result in state.results:
                summary = ""
                if result.payload:
                    summary = result.payload.get("summary", "") or ""
                summary_lines.append(
                    f"- {result.category or 'unknown'} | {summary.strip()}"
                )
        summary_lines.extend(
            [
                "",
                "tool_summaries:",
            ]
        )
        for result in state.results:
            summary = ""
            if result.payload:
                summary = result.payload.get("summary", "") or ""
            summary_lines.append(
                f"- {result.category or 'unknown'} | {result.model_name} | {result.segment_id} | {summary.strip()}"
            )
        summary_lines.extend(
            [
                "",
                "final_answer:",
                state.final_answer or "",
            ]
        )
        (run_dir / "readable.txt").write_text("\n".join(summary_lines), encoding="utf-8")

        concise_lines = [
            "Key Results",
            f"question: {state.question}",
            f"tools_used: {', '.join(categories_used) if categories_used else 'none'}",
            "",
            "final_answer:",
            state.final_answer or "",
        ]
        (run_dir / "readable_brief.txt").write_text("\n".join(concise_lines), encoding="utf-8")

        logs_dir = run_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        if isinstance(planner, LLMPlanner):
            (logs_dir / "planner.json").write_text(
                json.dumps(
                    {
                        "prompt": planner.last_prompt,
                        "output_text": planner.last_output_text,
                        "raw_response": planner.last_raw_response,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        if expander is not None:
            (logs_dir / "expander.json").write_text(
                json.dumps(expander.logs, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        if isinstance(aggregator, LLMAggregator):
            (logs_dir / "aggregator.json").write_text(
                json.dumps(
                    {
                        "prompt": aggregator.last_prompt,
                        "output_text": aggregator.last_output_text,
                        "raw_response": aggregator.last_raw_response,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        for result in state.results:
            log_payload = {
                "tool_name": result.tool_name,
                "model_name": result.model_name,
                "segment_id": result.segment_id,
                "duration_sec": result.duration_sec,
                "ok": result.ok,
                "error": result.error,
                "prompt": result.prompt,
                "subquestion": result.subquestion,
                "category": result.category,
                "meta": result.meta,
                "payload": result.payload,
                "raw_response": result.raw_response,
            }
            log_name = f"tool_{result.model_name}_{result.segment_id}_{result.duration_sec or 0}s.json"
            (logs_dir / log_name).write_text(
                json.dumps(log_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        return {"run_id": run_id, "output_dir": run_dir, "final_answer": state.final_answer}

