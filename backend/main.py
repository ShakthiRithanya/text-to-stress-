from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
import re
import time
import logging
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("MindWatch-API")

# Download NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

app = FastAPI(
    title="MindWatch Pro API",
    description="Advanced Stress Detection and Mental Health Text Analytics",
    version="2.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model variable
MODEL = None
MODEL_PATH = os.path.join(os.path.dirname(__file__), "../model/stress_model.pkl")

@app.on_event("startup")
def load_model():
    global MODEL
    if os.path.exists(MODEL_PATH):
        logger.info(f"Loading model from {MODEL_PATH}...")
        MODEL = joblib.load(MODEL_PATH)
        logger.info("Model loaded successfully.")
    else:
        logger.error("Model file not found!")

# Helper for preprocessing
def preprocess_text(text):
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)

class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000, description="The text to analyze for stress.")

class PredictResponse(BaseModel):
    stress_level: str
    confidence: float
    important_words: list
    processing_time_ms: float
    safety_warning: bool
    description: str

@app.get("/")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": MODEL is not None,
        "version": "2.0.0"
    }

@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    start_time = time.time()
    
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model is not loaded on the server.")
    
    # Process
    cleaned = preprocess_text(request.text)
    prediction = MODEL.predict([cleaned])[0]
    probs = MODEL.predict_proba([cleaned])[0]
    confidence = float(max(probs))
    
    # Levels and descriptions
    levels = {0: "Low Stress", 1: "Mild Stress", 2: "High Stress"}
    descriptions = {
        0: "The text indicates a stable and relaxed emotional state.",
        1: "The text suggests slight pressure or anxiety. Self-care is recommended.",
        2: "The text shows high emotional strain or distress. Professional support may be helpful."
    }
    
    # Explainability
    tfidf = MODEL.named_steps['tfidf']
    feature_names = tfidf.get_feature_names_out()
    important_words = [w for w in cleaned.split() if w in feature_names]
    
    # Safety Flag
    toxic_keywords = ["kill", "die", "suicide", "hurt myself", "end it"]
    safety_warning = any(k in request.text.lower() for k in toxic_keywords)
    
    end_time = time.time()
    processing_time = (end_time - start_time) * 1000
    
    return {
        "stress_level": levels[prediction],
        "confidence": round(confidence, 4),
        "important_words": list(set(important_words)),
        "processing_time_ms": round(processing_time, 2),
        "safety_warning": safety_warning,
        "description": descriptions[prediction]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
