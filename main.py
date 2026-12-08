from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
import pickle

MODEL_PATH = Path(__file__).with_name("spam_model.pkl")

app = FastAPI(title="YUV ACADEMY AI SPAM CLASSIFIER")

# Temporary development setting. Restrict this to your Lovable website domain before production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

class MessageRequest(BaseModel):
    message: str

def load_model():
    if not MODEL_PATH.exists():
        raise RuntimeError(
            "spam_model.pkl is missing. Run train_model.py before starting the API."
        )
    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)

model = load_model()

@app.get("/")
def home():
    return {
        "message": "YUV ACADEMY AI SPAM CLASSIFIER is online"
    }

@app.post("/predict")
def predict(data: MessageRequest):
    message = data.message.strip()
    if not message:
        return {"error": "Please enter a message."}

    prediction = model.predict([message])[0]
    result = "SPAM" if prediction == "spam" else "NOT SPAM"

    return {
        "message": message,
        "prediction": str(prediction),
        "result": result
    }
