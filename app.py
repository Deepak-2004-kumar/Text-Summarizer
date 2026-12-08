
import os
import re
import threading
import torch

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import T5ForConditionalGeneration, T5Tokenizer


# ==================================================
# 1. APPLICATION CONFIGURATION
# ==================================================

app = FastAPI(
    title="Text Summarizer API",
    description="Text Summarization using Fine-Tuned T5 Model",
    version="2.0.0"
)

MODEL_ID = "Deepakank/text-summarizer"

# Hugging Face repository must contain the model weights
# and tokenizer files in its root directory.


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
# 3. CPU MEMORY CONFIGURATION
# ==================================================

# Limit CPU threads to reduce overhead.
torch.set_num_threads(1)

# Use CPU on Render.
device = torch.device("cpu")

print("Using device:", device)


# ==================================================
# 4. LOAD TOKENIZER AND MODEL
# ==================================================

try:

    print("Loading tokenizer...")

    tokenizer = T5Tokenizer.from_pretrained(
        MODEL_ID
    )

    print("Loading T5 model...")

    model = T5ForConditionalGeneration.from_pretrained(
        MODEL_ID,
        low_cpu_mem_usage=True,
        use_safetensors=True
    )

    model.to(device)
    model.eval()

    print("T5 model loaded successfully!")

except Exception as e:

    print("MODEL LOADING ERROR:", str(e))

    raise RuntimeError(
        "Unable to load T5 model. "
        "Check Hugging Face model files and available memory."
    ) from e


# Prevent simultaneous generation requests
# from consuming excessive memory.
inference_lock = threading.Lock()


# ==================================================
# 5. REQUEST MODEL
# ==================================================

class DialogueInput(BaseModel):

    dialogue: str


# ==================================================
# 6. CLEAN TEXT
# ==================================================

def clean_data(text: str) -> str:

    text = re.sub(r"\r\n", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"<.*?>", " ", text)

    return text.strip().lower()


# ==================================================
# 7. SUMMARIZATION FUNCTION
# ==================================================

def summarize_dialogue(dialogue: str) -> str:

    dialogue = clean_data(dialogue)

    if not dialogue:
        raise ValueError("Please enter text to summarize.")

    # Keep input size limited to reduce memory usage.
    inputs = tokenizer(
        dialogue,
        padding="max_length",
        max_length=384,
        truncation=True,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        summary_ids = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=100,
            num_beams=2,
            early_stopping=True
        )

    summary = tokenizer.decode(
        summary_ids[0],
        skip_special_tokens=True
    )

    return summary


# ==================================================
# 8. HOME ENDPOINT
# ==================================================

@app.get("/")
async def home():

    return {
        "status": "success",
        "message": "Text Summarizer API is running!",
        "model": MODEL_ID,
        "device": str(device)
    }


# ==================================================
# 9. HEALTH CHECK
# ==================================================

@app.get("/health")
async def health():

    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


# ==================================================
# 10. SUMMARIZATION API
# ==================================================

@app.post("/summarize/")
def summarize(dialogue_input: DialogueInput):

    if not dialogue_input.dialogue.strip():

        raise HTTPException(
            status_code=400,
            detail="Please enter text to summarize."
        )

    try:

        with inference_lock:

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

        print("SUMMARIZATION ERROR:", str(e))

        raise HTTPException(
            status_code=500,
            detail="Error while generating summary."
        )
