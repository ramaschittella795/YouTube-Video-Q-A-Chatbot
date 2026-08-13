"""
test_transcript.py
-------------------
Unit tests for the pure-logic helpers in transcript.py (URL parsing and
timestamp formatting). These don't hit the network, so they run fast and
don't need an API key — a good example to point to given a JUnit/TDD
background on the Java side.

Run with:
    pytest test_transcript.py
"""

import pytest

from transcript import extract_video_id, format_timestamp


class TestExtractVideoId:
    def test_standard_watch_url(self):
        assert extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    def test_short_youtu_be_url(self):
        assert extract_video_id("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    def test_embed_url(self):
        assert extract_video_id("https://www.youtube.com/embed/dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    def test_url_with_extra_query_params(self):
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s&list=PL123"
        assert extract_video_id(url) == "dQw4w9WgXcQ"

    def test_bare_video_id(self):
        assert extract_video_id("dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    def test_invalid_url_returns_none(self):
        assert extract_video_id("https://example.com/not-a-video") is None

    def test_empty_string_returns_none(self):
        assert extract_video_id("") is None


class TestFormatTimestamp:
    def test_seconds_only(self):
        assert format_timestamp(45) == "00:45"

    def test_minutes_and_seconds(self):
        assert format_timestamp(125) == "02:05"

    def test_hours_minutes_seconds(self):
        assert format_timestamp(3725) == "01:02:05"

    def test_zero(self):
        assert format_timestamp(0) == "00:00"

    def test_float_input_truncates(self):
        assert format_timestamp(65.9) == "01:05"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
