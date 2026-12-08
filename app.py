
import re
import torch

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import T5ForConditionalGeneration, T5Tokenizer


# ==================================================
# 1. FASTAPI APPLICATION
# ==================================================

app = FastAPI(
    title="Text Summarizer API",
    description="Text Summarization using Fine-Tuned T5 Model",
    version="1.0.0"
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
# 3. HUGGING FACE MODEL CONFIGURATION
# ==================================================

MODEL_ID = "Deepakank/text-summarizer"


# ==================================================
# 4. DEVICE CONFIGURATION
# ==================================================

if torch.cuda.is_available():
    device = torch.device("cuda")

elif (
    hasattr(torch.backends, "mps")
    and torch.backends.mps.is_available()
):
    device = torch.device("mps")

else:
    device = torch.device("cpu")

print("Selected device:", device)


# ==================================================
# 5. LOAD TRAINED T5 MODEL
# ==================================================

try:

    print("Loading tokenizer from Hugging Face...")

    tokenizer = T5Tokenizer.from_pretrained(
        MODEL_ID
    )

    print("Loading T5 model from Hugging Face...")

    model = T5ForConditionalGeneration.from_pretrained(
        MODEL_ID
    )

    model.to(device)
    model.eval()

    print("Model loaded successfully!")
    print("Model repository:", MODEL_ID)

except Exception as e:

    print("ERROR WHILE LOADING MODEL:")
    print(str(e))

    raise RuntimeError(
        "Could not load the trained T5 model. "
        "Check that model.safetensors or "
        "pytorch_model.bin exists in your Hugging Face repository."
    ) from e


# ==================================================
# 6. REQUEST MODEL
# ==================================================

class DialogueInput(BaseModel):
    dialogue: str


# ==================================================
# 7. TEXT CLEANING FUNCTION
# ==================================================

def clean_data(text: str) -> str:

    text = re.sub(r"\r\n", " ", text)

    text = re.sub(r"\s+", " ", text)

    text = re.sub(r"<.*?>", " ", text)

    text = text.strip().lower()

    return text


# ==================================================
# 8. SUMMARIZATION FUNCTION
# ==================================================

def summarize_dialogue(dialogue: str) -> str:

    dialogue = clean_data(dialogue)

    if not dialogue:
        raise ValueError("Please enter text to summarize.")

    # Tokenize input text
    inputs = tokenizer(
        dialogue,
        padding="max_length",
        max_length=512,
        truncation=True,
        return_tensors="pt"
    )

    # Move tensors to selected device
    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    # Generate summary
    with torch.inference_mode():

        summary_ids = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=150,
            num_beams=4,
            early_stopping=True
        )

    # Decode generated tokens
    summary = tokenizer.decode(
        summary_ids[0],
        skip_special_tokens=True
    )

    return summary


# ==================================================
# 9. HOME ENDPOINT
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
# 10. HEALTH CHECK ENDPOINT
# ==================================================

@app.get("/health")
async def health():

    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


# ==================================================
# 11. SUMMARIZATION API
# ==================================================

@app.post("/summarize/")
async def summarize(dialogue_input: DialogueInput):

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

        print("Summarization error:", str(e))

        raise HTTPException(
            status_code=500,
            detail="Something went wrong while generating the summary."
        )
