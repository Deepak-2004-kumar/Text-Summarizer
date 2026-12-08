
import re
import torch

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import T5ForConditionalGeneration, T5Tokenizer


# --------------------------------------------------
# 1. FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="Text Summarizer API",
    description="Text Summarization using a fine-tuned T5 model",
    version="1.0.0"
)


# --------------------------------------------------
# 2. CORS configuration
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://text-summarizer-eight-nu.vercel.app"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# 3. Hugging Face model configuration
# --------------------------------------------------

MODEL_ID = "Deepakank/text-summarizer"

# Your repository currently shows a folder named
# text-summarizer, so load model files from that folder.
MODEL_SUBFOLDER = "text-summarizer"


# --------------------------------------------------
# 4. Select device
# --------------------------------------------------

if torch.cuda.is_available():
    device = torch.device("cuda")
elif (
    hasattr(torch.backends, "mps")
    and torch.backends.mps.is_available()
):
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("Using device:", device)


# --------------------------------------------------
# 5. Load model and tokenizer
# --------------------------------------------------

try:
    tokenizer = T5Tokenizer.from_pretrained(
        MODEL_ID,
        subfolder=MODEL_SUBFOLDER
    )

    model = T5ForConditionalGeneration.from_pretrained(
        MODEL_ID,
        subfolder=MODEL_SUBFOLDER
    )

    model.to(device)
    model.eval()

    print("T5 model loaded successfully!")

except Exception as e:
    print("Model loading error:", str(e))
    raise RuntimeError(
        "Unable to load the T5 model from Hugging Face."
    ) from e


# --------------------------------------------------
# 6. Request data model
# --------------------------------------------------

class DialogueInput(BaseModel):
    dialogue: str


# --------------------------------------------------
# 7. Clean input text
# --------------------------------------------------

def clean_data(text: str) -> str:

    text = re.sub(r"\r\n", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = text.strip().lower()

    return text


# --------------------------------------------------
# 8. Summarization function
# --------------------------------------------------

def summarize_dialogue(dialogue: str) -> str:

    dialogue = clean_data(dialogue)

    if not dialogue:
        raise ValueError("Please enter some text to summarize.")

    inputs = tokenizer(
        dialogue,
        padding="max_length",
        max_length=512,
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
            max_length=150,
            num_beams=4,
            early_stopping=True
        )

    summary = tokenizer.decode(
        summary_ids[0],
        skip_special_tokens=True
    )

    return summary


# --------------------------------------------------
# 9. Home / health endpoint
# --------------------------------------------------

@app.get("/")
async def home():

    return {
        "message": "Text Summarizer API is running!",
        "model": MODEL_ID
    }


# --------------------------------------------------
# 10. Summarization API endpoint
# --------------------------------------------------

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
            "summary": summary
        }

    except HTTPException:
        raise

    except Exception as e:

        print("Summarization error:", str(e))

        raise HTTPException(
            status_code=500,
            detail="Error while generating summary."
        )
