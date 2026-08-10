from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib

pipe = joblib.load("email_spam_model.pkl")

app = FastAPI(title="Spam Detection API")

class EmailRequest(BaseModel):
    subject: str
    body: str

class EmailResponse(BaseModel):
    label: str
    confidence: float

@app.post("/predict", response_model=EmailResponse)
def predict_email(email: EmailRequest):
    try:
        text = email.subject + " " + email.body
        prediction = pipe.predict([text])[0]          # returns 0 or 1
        probabilities = pipe.predict_proba([text])[0]
        confidence = round(max(probabilities), 4)

        label_map = {0: "ham", 1: "spam"}
        label = label_map.get(prediction, str(prediction))

        return EmailResponse(label=label, confidence=confidence)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
