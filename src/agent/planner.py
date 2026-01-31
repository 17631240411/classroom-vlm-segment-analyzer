from __future__ import annotations

from pathlib import Path
from typing import Any

from .protocols import Plan, ToolCall
from .llm_client import QwenTextClient
from ..video_utils import compute_window


def render_prompt(prompt_template: str, claim: str, question: str, subquestion: str) -> str:
    prompt = prompt_template.replace("{REPORT_CLAIM}", claim or "")
    if "{QUESTION}" in prompt_template:
        prompt = prompt.replace("{QUESTION}", question)
    else:
        prompt = f"{prompt}\n\nQuestion: {question}"
    if "{SUBQUESTION}" in prompt_template:
        return prompt.replace("{SUBQUESTION}", subquestion)
    return f"{prompt}\n\nSubquestion: {subquestion}"


class RulePlanner:
    def __init__(self, prompt_template_path: Path, prompt_templates: dict[str, str] | None = None) -> None:
        self.prompt_template_path = prompt_template_path
        self._prompt_template = prompt_template_path.read_text(encoding="utf-8")
        self._prompt_templates = prompt_templates or {}

    def _resolve_video_source(self, video_path_raw: str, raw_videos_dir: Path) -> tuple[str | Path, bool]:
        if video_path_raw.startswith(("http://", "https://")):
            return video_path_raw, False

        video_path_cfg = Path(video_path_raw)
        if video_path_cfg.is_absolute():
            return video_path_cfg, True
        if video_path_cfg.parts and video_path_cfg.parts[0] == raw_videos_dir.name:
            return video_path_cfg, True
        return raw_videos_dir / video_path_cfg, True

    def _template_for(self, category: str) -> str:
        return self._prompt_templates.get(category, self._prompt_template)

    def _render_prompt(self, claim: str, question: str, subquestion: str, category: str) -> str:
        return render_prompt(self._template_for(category), claim, question, subquestion)

    def plan(
        self,
        question: str,
        segments: dict[str, Any],
        models: list[str],
        input_modes: list[str],
        durations: list[int],
        cfg: dict[str, Any],
    ) -> Plan:
        agent_cfg = cfg.get("agent", {})
        enable_cut = bool(agent_cfg.get("enable_cut", False))
        raw_videos_dir = Path(cfg.get("paths", {}).get("raw_videos_dir", "raw_videos"))
        clips_dir = Path(cfg.get("paths", {}).get("clips_dir", "clips"))
        tool_calls: list[ToolCall] = []

        for segment in segments.get("segments", []):
            center = segment.get("center_time")
            start_override = segment.get("start_time")
            end_override = segment.get("end_time")
            claim = segment.get("report_claim", "")
            for duration in durations:
                if start_override and end_override:
                    start, end = start_override, end_override
                else:
                    start, end = compute_window(center, duration // 2, duration // 2)
                clip_path = clips_dir / segments["video_id"] / f"{segment['segment_id']}_{duration}s.mp4"
                category = "A"
                prompt = self._render_prompt(claim, question, question, category)
                video_source, allow_fallback = self._resolve_video_source(
                    str(segments["video_path"]),
                    raw_videos_dir,
                )
                for model_name in models:
                    tool_calls.append(
                        ToolCall(
                            tool_name=f"vlm.{model_name}",
                            model_name=model_name,
                            video_source=video_source,
                            clip_path=clip_path,
                            segment_id=segment["segment_id"],
                            start_time=start,
                            end_time=end,
                            duration_sec=duration,
                            prompt=prompt,
                            subquestion=question,
                            category=category,
                            input_modes=input_modes,
                            meta={"allow_fallback": allow_fallback, "enable_cut": enable_cut},
                        )
                    )

        return Plan(tool_calls=tool_calls)


class LLMPlanner:
    def __init__(
        self,
        prompt_template_path: Path,
        client: QwenTextClient,
        plan_template_path: Path,
        prompt_templates: dict[str, str] | None = None,
    ) -> None:
        self.prompt_template_path = prompt_template_path
        self._prompt_template = prompt_template_path.read_text(encoding="utf-8")
        self._plan_template = plan_template_path.read_text(encoding="utf-8")
        self.client = client
        self._prompt_templates = prompt_templates or {}
        self.last_prompt: str | None = None
        self.last_raw_response: dict[str, Any] | None = None
        self.last_output_text: str | None = None

    def _resolve_video_source(self, video_path_raw: str, raw_videos_dir: Path) -> tuple[str | Path, bool]:
        if video_path_raw.startswith(("http://", "https://")):
            return video_path_raw, False

        video_path_cfg = Path(video_path_raw)
        if video_path_cfg.is_absolute():
            return video_path_cfg, True
        if video_path_cfg.parts and video_path_cfg.parts[0] == raw_videos_dir.name:
            return video_path_cfg, True
        return raw_videos_dir / video_path_cfg, True

    def _template_for(self, category: str) -> str:
        return self._prompt_templates.get(category, self._prompt_template)

    def _render_prompt(self, claim: str, question: str, subquestion: str, category: str) -> str:
        return render_prompt(self._template_for(category), claim, question, subquestion)

    def _build_llm_prompt(
        self,
        question: str,
        segments: dict[str, Any],
        models: list[str],
        input_modes: list[str],
        durations: list[int],
    ) -> str:
        segment_lines = []
        for seg in segments.get("segments", []):
            segment_lines.append(
                f"- id: {seg.get('segment_id')} center: {seg.get('center_time')} claim: {seg.get('report_claim', '')}"
            )
        segment_ids = [s.get("segment_id", "") for s in segments.get("segments", []) if s.get("segment_id")]
        return (
            self._plan_template.replace("{QUESTION}", question)
            .replace("{MODELS}", ", ".join(models))
            .replace("{DURATIONS}", ", ".join(str(d) for d in durations))
            .replace("{INPUT_MODES}", ", ".join(input_modes))
            .replace("{SEGMENTS}", "\n".join(segment_lines))
            .replace("{SEGMENT_IDS}", ", ".join(segment_ids))
        )

    def _parse_plan(
        self,
        content: str,
        segments: dict[str, Any],
        models: list[str],
        input_modes: list[str],
        durations: list[int],
        cfg: dict[str, Any],
        question: str,
    ) -> Plan | None:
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

        calls = data.get("tool_calls")
        if not calls:
            return None

        raw_videos_dir = Path(cfg.get("paths", {}).get("raw_videos_dir", "raw_videos"))
        clips_dir = Path(cfg.get("paths", {}).get("clips_dir", "clips"))
        agent_cfg = cfg.get("agent", {})
        enable_cut = bool(agent_cfg.get("enable_cut", False))
        seg_index = {s["segment_id"]: s for s in segments.get("segments", [])}
        tool_calls: list[ToolCall] = []

        def normalize_segment_id(raw_value: Any) -> str | None:
            if raw_value is None:
                return None
            text = str(raw_value).strip()
            if text in seg_index:
                return text
            if "id:" in text:
                import re

                match = re.search(r"id:\s*([^\s,;]+)", text)
                if match and match.group(1) in seg_index:
                    return match.group(1)
            token = text.split()[0] if text else ""
            if token in seg_index:
                return token
            return None

        if not isinstance(calls, list) or not calls:
            return None
        segment_ids = list(seg_index.keys())
        for item in calls:
            segment_id = normalize_segment_id(item.get("segment_id"))
            if not segment_id and len(segment_ids) == 1:
                segment_id = segment_ids[0]
            if not segment_id or segment_id not in seg_index:
                continue
            duration = int(item.get("duration_sec") or 0)
            if duration not in durations:
                continue
            model_name = item.get("model_name")
            if model_name not in models:
                continue
            requested_modes = item.get("input_modes") or []
            if not isinstance(requested_modes, list):
                requested_modes = []
            normalized_modes = [m for m in requested_modes if m in input_modes] or input_modes
            subquestion = item.get("question") or question
            category = (item.get("semantic") or "").strip().upper()
            if category not in {"A", "B", "C", "D", "E", "F"}:
                continue

            segment = seg_index[segment_id]
            start_override = segment.get("start_time")
            end_override = segment.get("end_time")
            if start_override and end_override:
                start, end = start_override, end_override
            else:
                start, end = compute_window(segment["center_time"], duration // 2, duration // 2)
            clip_path = clips_dir / segments["video_id"] / f"{segment_id}_{duration}s.mp4"
            prompt = self._render_prompt(segment.get("report_claim", ""), question, subquestion, category)
            video_source, allow_fallback = self._resolve_video_source(
                str(segments["video_path"]),
                raw_videos_dir,
            )
            tool_calls.append(
                ToolCall(
                    tool_name=f"vlm.{model_name}",
                    model_name=model_name,
                    video_source=video_source,
                    clip_path=clip_path,
                    segment_id=segment_id,
                    start_time=start,
                    end_time=end,
                    duration_sec=duration,
                    prompt=prompt,
                    subquestion=subquestion,
                    category=category,
                    input_modes=normalized_modes,
                    meta={"allow_fallback": allow_fallback, "enable_cut": enable_cut},
                )
            )

        if not tool_calls:
            return None
        tool_calls = self._enforce_semantic_coverage(question, tool_calls, segments, models, input_modes, durations, cfg)
        return Plan(tool_calls=tool_calls)

    def _enforce_semantic_coverage(
        self,
        question: str,
        tool_calls: list[ToolCall],
        segments: dict[str, Any],
        models: list[str],
        input_modes: list[str],
        durations: list[int],
        cfg: dict[str, Any],
    ) -> list[ToolCall]:
        keywords = {
            "A": ["场景", "区域", "位置", "布局", "环境"],
            "B": ["物体", "文字", "黑板", "投影", "标题", "关键词"],
            "C": ["外观", "属性", "状态", "着装", "服饰", "眼镜", "朝向"],
            "D": ["关系", "互动", "空间关系", "师生关系", "群体", "小组"],
            "E": ["动作", "事件", "行为", "举手", "走动", "站起", "离座", "打哈欠"],
            "F": ["教学", "教学环节", "提问", "反馈", "线索", "课堂环节"],
        }
        required = {k for k, terms in keywords.items() if any(t in question for t in terms)}
        existing = {c.category for c in tool_calls}
        missing = [k for k in sorted(required) if k not in existing]
        if not missing:
            return tool_calls

        seg_index = {s["segment_id"]: s for s in segments.get("segments", [])}
        if not seg_index:
            return tool_calls
        segment_id = next(iter(seg_index.keys()))
        segment = seg_index[segment_id]
        raw_videos_dir = Path(cfg.get("paths", {}).get("raw_videos_dir", "raw_videos"))
        clips_dir = Path(cfg.get("paths", {}).get("clips_dir", "clips"))
        model_name = models[0] if models else "glm"
        duration = durations[0] if durations else 60
        start, end = compute_window(segment["center_time"], duration // 2, duration // 2)
        video_source, allow_fallback = self._resolve_video_source(
            str(segments["video_path"]),
            raw_videos_dir,
        )
        for category in missing:
            subquestion = question
            clip_path = clips_dir / segments["video_id"] / f"{segment_id}_{duration}s.mp4"
            prompt = self._render_prompt(segment.get("report_claim", ""), question, subquestion, category)
            tool_calls.append(
                ToolCall(
                    tool_name=f"vlm.{model_name}",
                    model_name=model_name,
                    video_source=video_source,
                    clip_path=clip_path,
                    segment_id=segment_id,
                    start_time=start,
                    end_time=end,
                    duration_sec=duration,
                    prompt=prompt,
                    subquestion=subquestion,
                    category=category,
                    input_modes=input_modes,
                    meta={"allow_fallback": allow_fallback},
                )
            )
        return tool_calls

    def plan(
        self,
        question: str,
        segments: dict[str, Any],
        models: list[str],
        input_modes: list[str],
        durations: list[int],
        cfg: dict[str, Any],
    ) -> Plan:
        prompt = self._build_llm_prompt(question, segments, models, input_modes, durations)
        self.last_prompt = prompt
        messages = [
            {"role": "system", "content": "You are a careful planner that outputs JSON only."},
            {"role": "user", "content": prompt},
        ]
        content, raw = self.client.chat_raw(messages)
        self.last_output_text = content
        self.last_raw_response = raw
        plan = self._parse_plan(content, segments, models, input_modes, durations, cfg, question)
        if plan is None:
            return RulePlanner(self.prompt_template_path).plan(
                question, segments, models, input_modes, durations, cfg
            )
        return plan
