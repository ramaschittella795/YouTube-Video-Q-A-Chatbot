# YouTube Video Q&A Chatbot

Paste a YouTube URL and chat with the video. The app pulls the transcript,
splits it into overlapping chunks, embeds them with OpenAI embeddings, and
stores them in an in-memory FAISS index. Every question is answered using
Retrieval-Augmented Generation (RAG): the app retrieves the most relevant
transcript chunks and asks GPT-4 to answer using **only** that retrieved
context — with approximate timestamp citations back to the source.

Built with Streamlit, LangChain, OpenAI, and FAISS.

## Project structure

```
youtube-qa-chatbot/
├── app.py                # Streamlit UI — talks only to the user and to the two modules below
├── transcript.py         # YouTube-facing logic: URL parsing, transcript fetching, timestamp formatting
├── rag_pipeline.py       # LangChain/FAISS logic: chunking, embedding, retrieval chain
├── test_transcript.py    # Unit tests for the pure-logic helpers in transcript.py
├── requirements.txt
└── README.md
```

Each module has a single responsibility, so the RAG pipeline could be reused
by a different front end (a CLI, a different UI) without touching Streamlit
code, and the URL-parsing / timestamp logic can be unit tested without any
network calls or API keys.

## How it works

1. **Extract video ID** (`transcript.py`) from the pasted YouTube URL.
2. **Fetch transcript** (`transcript.py`) via `youtube-transcript-api`.
3. **Chunk** (`rag_pipeline.py`) the transcript into ~1000-character
   overlapping windows, each tagged with the timestamp of where it starts.
4. **Embed** (`rag_pipeline.py`) each chunk with OpenAI embeddings and store
   in a FAISS vector index (in-memory, rebuilt per video).
5. **Retrieve** the top-k most relevant chunks for each question.
6. **Generate** an answer with GPT-4, constrained to the retrieved context,
   instructed to cite approximate timestamps and to say plainly if the
   transcript doesn't contain the answer (rather than guess).

## Setup

```bash
git clone <this-repo>
cd youtube-qa-chatbot
python -m venv venv
source venv/bin/activate  # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

Enter your OpenAI API key in the sidebar (used only for the session, never
stored or logged), paste a YouTube URL with captions enabled, click
**Load video**, and start asking questions.

## Tests

```bash
pytest test_transcript.py -v
```

Covers URL parsing (standard/short/embed URLs, extra query params, bare
video IDs, invalid input) and timestamp formatting (seconds, minutes,
hours, zero, float truncation) — all pure functions, no network or API key
required.

## Example questions

- "What are the main points made in this video?"
- "Did the speaker mention anything about pricing?"
- "What happens around the 5 minute mark?"

## Notes / limitations

- Only works on videos that have captions/transcripts available (auto-generated
  or manual).
- The FAISS index is in-memory and rebuilt each time a new video is loaded —
  there's no persistence across sessions. Swapping in a persistent store
  (e.g. Chroma with a local dir, or Pinecone) would be a natural next step.
- Timestamps are approximate — they mark the start of the transcript chunk
  that was used, not the exact sentence.
- Uses `gpt-4` and OpenAI embeddings by default; swap the `ChatOpenAI` /
  `OpenAIEmbeddings` calls in `rag_pipeline.py` for another provider (e.g.
  Bedrock, Azure OpenAI) if preferred.

## Possible extensions

- Multi-video mode: index several videos into one knowledge base and answer
  questions across all of them.
- Persist the FAISS index to disk so a video doesn't need to be re-embedded
  on every run.
- Add a confidence/guardrail step that flags low-similarity retrievals
  instead of answering anyway.
