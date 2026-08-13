"""
transcript.py
-------------
Utilities for turning a YouTube URL into a fetched, timestamped transcript.
No LangChain/embedding logic lives here — this module only knows about
YouTube and raw text/time formatting, so it's easy to unit test in isolation.
"""

import re
from dataclasses import dataclass

import streamlit as st
from youtube_transcript_api import YouTubeTranscriptApi


@dataclass
class TranscriptSegment:
    text: str
    start: float


def extract_video_id(url: str) -> str | None:
    """Pull the 11-character YouTube video ID out of a variety of URL formats."""
    patterns = [
        r"(?:v=|\/videos\/|embed\/|youtu\.be\/|\/v\/|\/e\/|watch\?v=|watch\?.+&v=)([^#&?]{11})",
        r"^([^#&?]{11})$",  # bare video ID
    ]
    for pattern in patterns:
        match = re.search(pattern, url.strip())
        if match:
            return match.group(1)
    return None


def format_timestamp(seconds: float) -> str:
    """Format a float number of seconds as MM:SS or HH:MM:SS."""
    seconds = int(seconds)
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


@st.cache_data(show_spinner=False)
def fetch_transcript(video_id: str) -> list[TranscriptSegment]:
    """Fetch the raw transcript segments for a video. Cached per video ID.

    Raises whatever youtube_transcript_api raises (TranscriptsDisabled,
    NoTranscriptFound, VideoUnavailable, etc.) — the caller is responsible
    for catching and presenting those to the user.
    """
    raw = YouTubeTranscriptApi.get_transcript(video_id)
    return [TranscriptSegment(text=seg["text"], start=seg["start"]) for seg in raw]
