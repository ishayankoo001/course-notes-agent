from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv

from app.retrieval import retrieve

load_dotenv()
app = FastAPI()
client = OpenAI()

SYSTEM_PROMPT = (
    "Answer the question using ONLY the provided context from the course notes. "
    "Cite the source chunk(s) you used, e.g. [1], [2]. "
    "If the context does not contain the answer, respond exactly: "
    "\"I can't find this in the notes.\" Do not use outside knowledge."
)


class AskRequest(BaseModel):
    question: str


class RetrievedChunk(BaseModel):
    chunk_id: int
    similarity: float
    source_file: str


class AskResponse(BaseModel):
    answer: str
    retrieved_chunks: list[RetrievedChunk]


def build_context(chunks: list[dict]) -> str:
    return "\n\n".join(
        f"[{i + 1}] (chunk {c['chunk_id']}, {c['source_file']})\n{c['content']}"
        for i, c in enumerate(chunks)
    )


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    chunks = retrieve(req.question, k=5)
    context = build_context(chunks)

    response = client.chat.completions.create(
        model="gpt-5-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {req.question}"},
        ],
    )

    return AskResponse(
        answer=response.choices[0].message.content,
        retrieved_chunks=[
            RetrievedChunk(
                chunk_id=c["chunk_id"],
                similarity=c["similarity"],
                source_file=c["source_file"],
            )
            for c in chunks
        ],
    )


@app.get("/health")
def health():
    return {"status": "ok"}