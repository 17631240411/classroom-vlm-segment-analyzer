import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.video_utils import (  # noqa: E402
    parse_time_to_seconds,
    format_seconds,
    compute_window,
    evenly_spaced_times,
)


def test_parse_and_format_roundtrip():
    original = "01:02:03"
    seconds = parse_time_to_seconds(original)
    assert seconds == 3723
    assert format_seconds(seconds) == original


def test_compute_window():
    start, end = compute_window("00:10:00", before=30, after=45)
    assert start == "00:09:30"
    assert end == "00:10:45"


def test_evenly_spaced_times():
    times = evenly_spaced_times(start="00:00:00", duration=60, count=4)
    assert len(times) == 4
    # should be strictly increasing and within the window
    assert times[0] < times[-1]
    assert times[0] >= "00:00:01"
    assert times[-1] <= "00:01:00"
