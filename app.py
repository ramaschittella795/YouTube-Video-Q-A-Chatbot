"""
app.py
------
Streamlit UI for the YouTube Video Q&A Chatbot. Talks only to the user
(via Streamlit) and to the transcript/rag_pipeline modules — no YouTube
or LangChain calls happen directly in this file.

Run with:
    streamlit run app.py
"""

import os

import streamlit as st
from youtube_transcript_api._errors import (
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
)

from transcript import extract_video_id, fetch_transcript
from rag_pipeline import build_documents, build_vectorstore, build_qa_chain

st.set_page_config(page_title="YouTube Video Q&A Chatbot", page_icon="🎥", layout="centered")


def render_sidebar() -> str:
    with st.sidebar:
        st.header("Settings")
        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            value=os.environ.get("OPENAI_API_KEY", ""),
            help="Your key is used only for this session and is never stored.",
        )
        st.markdown("---")
        st.markdown(
            "**How it works**\n"
            "1. Transcript is pulled from YouTube\n"
            "2. Split into chunks + embedded with OpenAI\n"
            "3. Stored in an in-memory FAISS index\n"
            "4. Your question retrieves the most relevant chunks\n"
            "5. GPT-4 answers using only those chunks"
        )
    return api_key


def load_video(video_url: str, api_key: str) -> None:
    """Fetch + index a video's transcript, storing results in session_state."""
    video_id = extract_video_id(video_url)
    if not video_id:
        st.error("Couldn't parse a video ID from that URL. Check the link and try again.")
        st.stop()

    with st.spinner("Fetching transcript..."):
        try:
            segments = fetch_transcript(video_id)
        except TranscriptsDisabled:
            st.error("Transcripts are disabled for this video.")
            st.stop()
        except NoTranscriptFound:
            st.error("No transcript found for this video (try one with captions enabled).")
            st.stop()
        except VideoUnavailable:
            st.error("This video is unavailable.")
            st.stop()
        except Exception as e:
            st.error(f"Couldn't fetch transcript: {e}")
            st.stop()

    with st.spinner("Chunking and embedding transcript..."):
        docs = build_documents(segments)
        vectorstore = build_vectorstore(video_id, docs, api_key)

    st.session_state.video_id = video_id
    st.session_state.vectorstore = vectorstore
    st.session_state.messages = []
    st.success(f"Loaded video `{video_id}` — {len(docs)} chunks indexed. Ask away below!")


def render_chat(api_key: str) -> None:
    st.video(f"https://www.youtube.com/watch?v={st.session_state.video_id}")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input("Ask a question about this video...")
    if not question:
        return

    if not api_key:
        st.error("Please enter your OpenAI API key in the sidebar first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            qa_chain = build_qa_chain(st.session_state.vectorstore, api_key)
            result = qa_chain.invoke({"query": question})
            answer = result["result"]
            sources = result.get("source_documents", [])

            st.markdown(answer)
            if sources:
                with st.expander("Sources used"):
                    for doc in sources:
                        ts = doc.metadata.get("timestamp", "unknown")
                        snippet = doc.page_content[:200].strip()
                        st.markdown(f"**[{ts}]** {snippet}...")

    st.session_state.messages.append({"role": "assistant", "content": answer})


def main():
    st.title("🎥 YouTube Video Q&A Chatbot")
    st.caption("Paste a YouTube link, then ask questions grounded in the video's transcript.")

    api_key = render_sidebar()

    video_url = st.text_input("YouTube video URL", placeholder="https://www.youtube.com/watch?v=...")
    load_clicked = st.button("Load video", type="primary", disabled=not video_url)

    if "video_id" not in st.session_state:
        st.session_state.video_id = None
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if load_clicked:
        if not api_key:
            st.error("Please enter your OpenAI API key in the sidebar first.")
            st.stop()
        load_video(video_url, api_key)

    if st.session_state.video_id:
        render_chat(api_key)


if __name__ == "__main__":
    main()
