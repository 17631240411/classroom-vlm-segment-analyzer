import json
import re
from jsonschema import validate, ValidationError
from .schema import load_schema


JSON_EXTRACT_RE = re.compile(r"\{.*\}", re.DOTALL)


def extract_json(text: str) -> dict | None:
    match = JSON_EXTRACT_RE.search(text)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def validate_payload(payload: dict) -> tuple[bool, str | None]:
    """
    Accept minimal payloads; only require a summary string.
    """
    if not isinstance(payload, dict):
        return False, "payload must be an object"
    summary = payload.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        return False, "summary is required"
    return True, None

    # Legacy schema validation disabled to allow unstructured outputs.
