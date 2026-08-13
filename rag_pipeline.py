"""
rag_pipeline.py
---------------
The RAG pipeline itself: turn transcript segments into chunked, timestamped
Documents, embed them into a FAISS vector store, and build a retrieval chain
that answers questions grounded only in the retrieved chunks.

Kept separate from transcript.py (which only talks to YouTube) and app.py
(which only talks to Streamlit), so this module could be reused by a
non-Streamlit caller (a CLI script, a test suite, a different UI) unchanged.
"""

import re

import streamlit as st
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

from transcript import TranscriptSegment, format_timestamp

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
RETRIEVER_K = 4

QA_PROMPT = PromptTemplate(
    template="""You are answering questions about a YouTube video using ONLY the transcript
excerpts provided below. Each excerpt is tagged with its approximate timestamp.

If the answer is not contained in the excerpts, say clearly:
"I couldn't find that in this video's transcript." Do not make anything up.

When you answer, mention the approximate timestamp(s) (e.g. "around 04:12")
that support your answer, based on the excerpts' [timestamp] tags.

Transcript excerpts:
{context}

Question: {question}

Answer:""",
    input_variables=["context", "question"],
)


def build_documents(segments: list[TranscriptSegment]) -> list[Document]:
    """
    Merge raw transcript segments into a single timestamped text stream,
    then split into overlapping chunks. Each chunk carries the timestamp
    of its first segment as metadata so answers can cite it.
    """
    full_text_parts = []
    for seg in segments:
        ts = format_timestamp(seg.start)
        full_text_parts.append(f"[{ts}] {seg.text}")
    full_text = " ".join(full_text_parts)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_text(full_text)

    docs = []
    for chunk in chunks:
        ts_match = re.search(r"\[(\d{2}:\d{2}(?::\d{2})?)\]", chunk)
        docs.append(
            Document(
                page_content=chunk,
                metadata={"timestamp": ts_match.group(1) if ts_match else "unknown"},
            )
        )
    return docs


@st.cache_resource(show_spinner=False)
def build_vectorstore(video_id: str, _docs: list[Document], api_key: str) -> FAISS:
    """Embed the transcript chunks into an in-memory FAISS index. Cached per video ID.

    (Leading underscore on `_docs` tells Streamlit's cache not to try
    hashing the Document objects — only `video_id` is used as the cache key.)
    """
    embeddings = OpenAIEmbeddings(openai_api_key=api_key)
    return FAISS.from_documents(_docs, embeddings)


def build_qa_chain(vectorstore: FAISS, api_key: str) -> RetrievalQA:
    """Build a RetrievalQA chain that answers using only retrieved chunks."""
    llm = ChatOpenAI(model="gpt-4", temperature=0, openai_api_key=api_key)
    retriever = vectorstore.as_retriever(search_kwargs={"k": RETRIEVER_K})
    return RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": QA_PROMPT},
        return_source_documents=True,
    )
