
import os
import re
import logging

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from huggingface_hub import InferenceClient

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# FastAPI
app = FastAPI(
    title="Text Summarizer API",
    description="Fine-tuned T5 Text Summarization using Hugging Face",
    version="4.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://text-summarizer-eight-nu.vercel.app"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)

# Hugging Face configuration
HF_TOKEN = os.getenv("HF_TOKEN")
MODEL_ID = os.getenv(
    "HF_MODEL_ID",
    "Deepakank/text-summarizer"
)
HF_INFERENCE_URL = os.getenv("HF_INFERENCE_URL")

client = None

if HF_TOKEN:
    if HF_INFERENCE_URL:
        client = InferenceClient(
            model=HF_INFERENCE_URL.rstrip("/"),
            token=HF_TOKEN,
            timeout=180
        )
        logger.info("Using dedicated Hugging Face endpoint")
    else:
        client = InferenceClient(
            provider="hf-inference",
            api_key=HF_TOKEN,
            timeout=180
        )
        logger.info("Using Hugging Face serverless inference")
else:
    logger.warning("HF_TOKEN is missing")

# Request model
class DialogueInput(BaseModel):
    dialogue: str = Field(
        ...,
        min_length=1,
        max_length=50000
    )

# Text cleaning
def clean_data(text: str) -> str:
    text = re.sub(r"\r\n", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    return text.strip().lower()

# Summarization

def summarize_dialogue(dialogue: str) -> str:

    if client is None:
        raise RuntimeError("HF_TOKEN is not configured in Render")

    dialogue = clean_data(dialogue)

    if not dialogue:
        raise ValueError("Please enter text to summarize")

    result = client.summarization(
        dialogue,
        model=HF_INFERENCE_URL if HF_INFERENCE_URL else MODEL_ID,
        generate_parameters={
            "max_length": 150,
            "min_length": 20,
            "num_beams": 4,
            "do_sample": False
        }
    )

    summary = getattr(result, "summary_text", None)

    if not summary and isinstance(result, dict):
        summary = (
            result.get("summary_text")
            or result.get("generated_text")
        )

    if not summary:
        raise RuntimeError(
            f"Unexpected Hugging Face response: {result}"
        )

    return summary.strip()


# Home
@app.get("/")
def home():
    return {
        "status": "success",
        "message": "Text Summarizer API is running!",
        "model": MODEL_ID,
        "inference": (
            "dedicated_endpoint"
            if HF_INFERENCE_URL
            else "serverless"
        )
    }

# Health
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "token_configured": bool(HF_TOKEN),
        "client_configured": client is not None,
        "endpoint_configured": bool(HF_INFERENCE_URL)
    }

# Summarize
@app.post("/summarize/")
def summarize(dialogue_input: DialogueInput):

    try:
        summary = summarize_dialogue(
            dialogue_input.dialogue
        )

        return {
            "status": "success",
            "summary": summary
        }

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:
        logger.exception("Hugging Face inference failed")

        raise HTTPException(
            status_code=502,
            detail=f"Hugging Face error: {str(e)[:1000]}"
        )
