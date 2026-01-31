from pathlib import Path
import json

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schema.json"


def load_schema() -> dict:
    with SCHEMA_PATH.open('r', encoding='utf-8-sig') as f:
        return json.load(f)
