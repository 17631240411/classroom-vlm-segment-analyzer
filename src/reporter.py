from pathlib import Path
import pandas as pd


def append_summary_row(summary_csv: Path, row: dict) -> None:
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    if summary_csv.exists():
        df = pd.read_csv(summary_csv)
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(summary_csv, index=False)


def write_report(report_md: Path, rows: list[dict]) -> None:
    report_md.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Model Comparison Report", ""]
    for row in rows:
        lines.append(f"## {row.get('segment_id')} / {row.get('model')}")
        lines.append(f"- input_mode: {row.get('input_mode')}")
        lines.append(f"- latency_ms: {row.get('latency_ms')}")
        lines.append(f"- status: {row.get('status')}")
        lines.append("")
    report_md.write_text("\n".join(lines), encoding="utf-8")
