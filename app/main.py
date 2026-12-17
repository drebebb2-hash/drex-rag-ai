"""FastAPI entrypoint for drex-rag-ai."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.core import DocumentStore, answer_question

BASE_DIR = Path(__file__).resolve().parent.parent
store = DocumentStore()

app = FastAPI(title="drex-rag-ai", version="0.1.0", description="RAG document intelligence with cited answers.")


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class TextDocumentRequest(BaseModel):
    title: str = "Untitled"
    content: str = Field(min_length=1)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "documents": len(store.list_documents())}


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/documents")
def list_documents() -> list[dict]:
    return store.list_documents()


@app.post("/documents/text", status_code=201)
def add_text_document(body: TextDocumentRequest) -> dict:
    try:
        return store.add_document(body.title, body.content)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/documents/file", status_code=201)
async def add_file_document(file: UploadFile = File(...)) -> dict:
    raw = await file.read()
    try:
        content = raw.decode("utf-8")
    except UnicodeDecodeError:
        content = raw.decode("utf-8", errors="ignore")
    try:
        return store.add_document(file.filename or "Untitled", content)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/ask")
def ask(body: AskRequest) -> dict:
    return answer_question(store, body.question, top_k=body.top_k)
