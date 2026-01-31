import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.validator import validate_payload, extract_json  # noqa: E402


def _valid_payload():
    return {
        "segment_id": "s1",
        "start_time": "00:00:00",
        "end_time": "00:01:00",
        "summary": "test summary",
        "observations": ["fact1", "fact2"],
        "evidence": [
          {"time": "00:00:10", "description": "e1"},
          {"time": "00:00:20", "description": "e2", "fuzzy_time": "around 00:00:20"},
          {"time": "00:00:30", "description": "e3"}
        ],
        "student_engagement_findings": [
            {"who": "front row", "behavior": "taking notes", "duration_estimate": "10s", "confidence": 0.8}
        ],
        "teacher_activity": ["writing on board"],
        "inferences": [{"hypothesis": "students attentive", "support_evidence_ids": [0, 1], "confidence": 0.7}],
        "recommendations": ["keep pacing"],
        "uncertainty": [],
        "model_meta": {
            "provider": "dummy",
            "model": "test",
            "input_mode": "video",
            "latency_ms": 123,
            "retries": 0,
        },
    }


def test_validate_payload_accepts_valid_payload():
    ok, err = validate_payload(_valid_payload())
    assert ok, f"Expected payload to be valid, got error: {err}"


def test_extract_json_from_wrapped_text():
    payload = _valid_payload()
    wrapped = f"ignore text\n{json.dumps(payload)}\nmore text"
    extracted = extract_json(wrapped)
    assert extracted == payload
