from pydantic import BaseModel, Field
from typing import List, Literal

class PersonalitySchema(BaseModel):
    analytical: float = Field(..., ge=0.0, le=1.0, description="Analytical trait score between 0.0 and 1.0")
    creative: float = Field(..., ge=0.0, le=1.0, description="Creative trait score between 0.0 and 1.0")
    social: float = Field(..., ge=0.0, le=1.0, description="Social trait score between 0.0 and 1.0")

class PredictionRequest(BaseModel):
    skills: List[str] = Field(..., min_length=1, description="List of user skills")
    interests: List[str] = Field(..., min_length=1, description="List of user interests")
    personality: PersonalitySchema = Field(..., description="Personality trait scores")
    education: Literal["High School", "Bachelor", "Master", "PhD"] = Field(
        ..., description="Education level completed (High School, Bachelor, Master, or PhD)"
    )
    experience: int = Field(..., ge=0, le=50, description="Years of professional experience")

class CareerRecommendation(BaseModel):
    title: str = Field(..., description="Title of the recommended career")
    confidence: int = Field(..., ge=0, le=100, description="Confidence score percentage (0-100)")

class PredictionResponse(BaseModel):
    careers: List[CareerRecommendation] = Field(..., description="List of top 5 recommended careers with confidence scores")
    model_version: str = Field(..., description="Model version string")
