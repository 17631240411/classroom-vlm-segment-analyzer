from __future__ import annotations

import argparse
from pathlib import Path

from .agent.runner import MASRunner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-agent VLM runner")
    parser.add_argument("--question", required=True, help="User question to analyze")
    parser.add_argument("--segments", required=True, type=Path)
    parser.add_argument("--models", required=True, help="Comma-separated model names")
    parser.add_argument("--input-modes", default="video", help="Comma-separated input modes (video,multiframe,image)")
    parser.add_argument("--durations", default="60", help="Comma-separated durations in seconds")
    parser.add_argument("--config", default="config.yaml", type=Path)
    parser.add_argument("--prompt", default="prompts/prompt_af.txt", type=Path)
    parser.add_argument("--plan-prompt", default="prompts/agent_plan.txt", type=Path)
    parser.add_argument("--aggregate-prompt", default="prompts/agent_aggregate.txt", type=Path)
    parser.add_argument("--expand-prompt", default="prompts/agent_expand.txt", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    input_modes = [m.strip() for m in args.input_modes.split(",") if m.strip()]
    durations = [int(d) for d in args.durations.split(",") if d.strip()]
    runner = MASRunner(args.config, args.prompt, args.plan_prompt, args.aggregate_prompt, args.expand_prompt)
    runner.run(
        question=args.question,
        segments_path=args.segments,
        models=models,
        input_modes=input_modes,
        durations=durations,
    )


if __name__ == "__main__":
    main()
