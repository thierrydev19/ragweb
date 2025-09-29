from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel
from app.rag_core import answer_question

app = FastAPI()

class AskRequest(BaseModel):
    question: str | None = None

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask")
def ask(req: AskRequest, x_api_key: str | None = Header(default=None)):
    import os, traceback
    expected = os.getenv("PUBLIC_API_KEY")
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="Unauthorized")
    try:
        return {"answer": answer_question((req.question or "").strip())}
    except Exception as e:
        # On renvoie l'erreur dans la réponse pour t'aider à voir la cause
        return {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}
