
import os
import re

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from huggingface_hub import InferenceClient


# ==================================================
# 1. FASTAPI APPLICATION
# ==================================================

app = FastAPI(
    title="Text Summarizer API",
    description="Text Summarization using Hugging Face Hosted Inference",
    version="3.0.0"
)


# ==================================================
# 2. CORS CONFIGURATION
# ==================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://text-summarizer-eight-nu.vercel.app"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ==================================================
# 3. HUGGING FACE CONFIGURATION
# ==================================================

HF_TOKEN = os.getenv("HF_TOKEN")

MODEL_ID = os.getenv(
    "HF_MODEL_ID",
    "Deepakank/text-summarizer"
)

# Optional: URL of a dedicated Hugging Face Inference Endpoint.
# Leave unset when trying serverless Inference Providers.
HF_INFERENCE_URL = os.getenv("HF_INFERENCE_URL")

client = None

if HF_TOKEN:

    if HF_INFERENCE_URL:

        # Dedicated Hugging Face Inference Endpoint
        client = InferenceClient(
            model=HF_INFERENCE_URL,
            api_key=HF_TOKEN,
            timeout=120
        )

        print("Using dedicated Hugging Face Endpoint")

    else:

        # Hugging Face serverless Inference Provider
        client = InferenceClient(
            provider="hf-inference",
            api_key=HF_TOKEN,
            timeout=120
        )

        print("Using Hugging Face serverless inference")

else:

    print("WARNING: HF_TOKEN is not configured")


# ==================================================
# 4. REQUEST MODEL
# ==================================================

class DialogueInput(BaseModel):

    dialogue: str = Field(
        ...,
        min_length=1,
        max_length=50000
    )


# ==================================================
# 5. TEXT CLEANING
# ==================================================

def clean_data(text: str) -> str:

    text = re.sub(r"\r\n", " ", text)

    text = re.sub(r"\s+", " ", text)

    text = re.sub(r"<.*?>", " ", text)

    return text.strip().lower()


# ==================================================
# 6. SUMMARIZATION FUNCTION
# ==================================================

def summarize_dialogue(dialogue: str) -> str:

    if client is None:
        raise RuntimeError(
            "Hugging Face token is missing. "
            "Configure HF_TOKEN in Render."
        )

    dialogue = clean_data(dialogue)

    if not dialogue:
        raise ValueError("Please enter text to summarize.")

    # Use your fine-tuned model.
    # For a dedicated endpoint, the endpoint URL
    # is already configured in the client.

    inference_options = {
        "generate_parameters": {
            "max_length": 150,
            "min_length": 20,
            "num_beams": 4,
            "do_sample": False
        },
        "truncation": "longest_first",
        "clean_up_tokenization_spaces": True
    }

    if HF_INFERENCE_URL:

        result = client.summarization(
            dialogue,
            **inference_options
        )

    else:

        result = client.summarization(
            dialogue,
            model=MODEL_ID,
            **inference_options
        )

    # Handle different response representations.
    if isinstance(result, dict):

        summary = (
            result.get("summary_text")
            or result.get("generated_text")
        )

    else:

        summary = (
            getattr(result, "summary_text", None)
            or getattr(result, "generated_text", None)
        )

    if not summary:
        raise RuntimeError(
            "Hugging Face returned an empty summary."
        )

    return summary.strip()


# ==================================================
# 7. HOME ENDPOINT
# ==================================================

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


# ==================================================
# 8. HEALTH CHECK
# ==================================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "huggingface_token_configured": bool(HF_TOKEN),
        "inference_client_configured": client is not None
    }


# ==================================================
# 9. SUMMARIZATION API
# ==================================================

@app.post("/summarize/")
def summarize(dialogue_input: DialogueInput):

    try:

        if not dialogue_input.dialogue.strip():

            raise HTTPException(
                status_code=400,
                detail="Please enter text to summarize."
            )

        summary = summarize_dialogue(
            dialogue_input.dialogue
        )

        return {
            "status": "success",
            "summary": summary
        }

    except HTTPException:
        raise

    except ValueError as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:

        print("Hugging Face inference error:", str(e))

        raise HTTPException(
            status_code=502,
            detail=(
                "Hugging Face inference failed. "
                "Check your token, model availability, "
                "provider support and billing."
            )
        )
