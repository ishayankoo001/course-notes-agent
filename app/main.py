from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
app = FastAPI()
client = OpenAI()


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    response = client.chat.completions.create(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": req.question}],
    )
    return AskResponse(answer=response.choices[0].message.content)


@app.get("/health")
def health():
    return {"status": "ok"}