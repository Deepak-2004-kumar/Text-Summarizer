
import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from gradio_client import Client

app = FastAPI(title="Text Summarizer API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://text-summarizer-eight-nu.vercel.app",
        "https://text-summarizer-itnclutiz-team-allied.vercel.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


GRADIO_URL = os.getenv("GRADIO_URL")

client = None

if GRADIO_URL:
    client = Client(GRADIO_URL)


class SummaryRequest(BaseModel):
    text: str


@app.get("/")
def home():
    return {"message": "Text Summarizer API is running"}


@app.get("/health")
def health():
    return {
        "status": "running",
        "model_connected": client is not None
    }


@app.post("/summarize/")
def summarize(request: SummaryRequest):

    if not request.text.strip():
        raise HTTPException(
            status_code=400,
            detail="Please enter some text."
        )

    if client is None:
        raise HTTPException(
            status_code=503,
            detail="Gradio model is not configured."
        )

    try:
        result = client.predict(
            request.text,
            api_name="/predict"
        )

        return {"summary": result}

    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail=f"Model inference failed: {str(e)}"
        )
