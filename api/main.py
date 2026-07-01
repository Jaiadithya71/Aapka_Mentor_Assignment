import os
import pickle
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from contextlib import asynccontextmanager

from api.schemas import PredictionRequest, PredictionResponse, CareerRecommendation
from src.confidence_scorer import CareerConfidenceScorer

# Global model bundle and scorer references
model_path = "model.pkl"
model_bundle = None
scorer = CareerConfidenceScorer(model_weight=0.8)

# Eager loading on import
if os.path.exists(model_path):
    try:
        with open(model_path, "rb") as f:
            model_bundle = pickle.load(f)
        print(f"Loaded ML model globally: {model_bundle.get('model_name')} (v{model_bundle.get('model_version')})")
    except Exception as e:
        print(f"Error loading model globally: {e}")

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_bundle
    # Load model on startup if it wasn't loaded on import
    if model_bundle is None and os.path.exists(model_path):
        try:
            with open(model_path, "rb") as f:
                model_bundle = pickle.load(f)
            print(f"Loaded ML model on lifespan startup: {model_bundle.get('model_name')} (v{model_bundle.get('model_version')})")
        except Exception as e:
            print(f"Error loading model during lifespan startup: {e}")
    yield

app = FastAPI(
    title="Career Recommendation Engine API",
    description="Microservice for matching user skills, interests, and traits to careers with confidence scores.",
    version="1.0.0",
    lifespan=lifespan
)

@app.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    """
    Checks API health and returns model metadata if loaded.
    """
    if model_bundle is None:
        return {
            "status": "unhealthy",
            "message": "Model bundle is not loaded.",
            "version": "1.0.0"
        }
    return {
        "status": "healthy",
        "model_name": model_bundle.get("model_name"),
        "model_version": model_bundle.get("model_version"),
        "metrics": model_bundle.get("metrics")
    }

@app.post("/predict", response_model=PredictionResponse, status_code=status.HTTP_200_OK)
def predict(request: PredictionRequest):
    """
    Predicts top 5 recommended careers based on user profile and skills.
    """
    global model_bundle, scorer
    if model_bundle is None:
        # Try to load on the fly if lifespan failed or model was just trained
        model_path = "model.pkl"
        if os.path.exists(model_path):
            try:
                with open(model_path, "rb") as f:
                    model_bundle = pickle.load(f)
            except Exception as e:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Model files exist but could not be loaded: {e}"
                )
        else:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Recommendation model is currently unavailable."
            )
            
    try:
        # 1. Unpack request parameters into pandas DataFrame for pipeline
        input_data = pd.DataFrame([{
            'skills': ','.join(request.skills),
            'interests': ','.join(request.interests),
            'analytical': request.personality.analytical,
            'creative': request.personality.creative,
            'social': request.personality.social,
            'education': request.education,
            'experience': request.experience
        }])
        
        # 2. Extract pipeline components
        preprocessor = model_bundle['preprocessor']
        mlb = model_bundle['mlb']
        model = model_bundle['model']
        
        # 3. Transform inputs
        X_transformed = preprocessor.transform(input_data)
        
        # 4. Get probability predictions for all label classes
        # multi-output model predict_proba returns a list of shape (n_labels, 1, 2)
        probs_list = model.predict_proba(X_transformed)
        
        model_probabilities = {}
        for idx, career_name in enumerate(mlb.classes_):
            # Column 1 corresponds to positive class probability
            model_probabilities[career_name] = float(probs_list[idx][0, 1])
            
        # 5. Compute blended confidence scores using heuristics
        user_profile = {
            'skills': request.skills,
            'interests': request.interests,
            'analytical': request.personality.analytical,
            'creative': request.personality.creative,
            'social': request.personality.social,
            'education': request.education,
            'experience': request.experience
        }
        
        recommendations = scorer.compute_confidence(user_profile, model_probabilities)
        
        # Format response
        careers_formatted = [
            CareerRecommendation(title=r['title'], confidence=r['confidence']) 
            for r in recommendations
        ]
        
        return PredictionResponse(
            careers=careers_formatted,
            model_version=model_bundle.get("model_version", "1.0")
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing prediction: {str(e)}"
        )
