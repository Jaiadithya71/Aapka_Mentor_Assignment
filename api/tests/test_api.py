import pytest
from fastapi.testclient import TestClient
import os

from api.main import app

client = TestClient(app)

def test_health_endpoint():
    """
    Test that the /health endpoint is reachable.
    """
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    # It will be "healthy" if model.pkl exists, or "unhealthy" if it doesn't
    assert data["status"] in ["healthy", "unhealthy"]

def test_predict_endpoint_validation_errors():
    """
    Test that the /predict endpoint correctly validates invalid inputs.
    """
    # 1. Invalid education
    invalid_edu_payload = {
        "skills": ["Python", "SQL"],
        "interests": ["Technology"],
        "personality": {"analytical": 0.8, "creative": 0.5, "social": 0.6},
        "education": "Invalid Education Level",
        "experience": 3
    }
    response = client.post("/predict", json=invalid_edu_payload)
    assert response.status_code == 422
    
    # 2. Invalid personality (out of bounds)
    invalid_personality_payload = {
        "skills": ["Python", "SQL"],
        "interests": ["Technology"],
        "personality": {"analytical": 1.5, "creative": 0.5, "social": 0.6},
        "education": "Bachelor",
        "experience": 3
    }
    response = client.post("/predict", json=invalid_personality_payload)
    assert response.status_code == 422
    
    # 3. Missing personality fields
    missing_fields_payload = {
        "skills": ["Python"],
        "interests": ["Technology"],
        "personality": {"analytical": 0.8},
        "education": "Bachelor",
        "experience": 3
    }
    response = client.post("/predict", json=missing_fields_payload)
    assert response.status_code == 422

    # 4. Negative experience
    negative_exp_payload = {
        "skills": ["Python"],
        "interests": ["Technology"],
        "personality": {"analytical": 0.8, "creative": 0.5, "social": 0.6},
        "education": "Bachelor",
        "experience": -1
    }
    response = client.post("/predict", json=negative_exp_payload)
    assert response.status_code == 422

def test_predict_endpoint_success():
    """
    Test that /predict succeeds with valid data (if model.pkl exists).
    """
    if not os.path.exists("model.pkl"):
        pytest.skip("Skipping end-to-end test because model.pkl is not yet trained/saved.")
        
    valid_payload = {
        "skills": ["Python", "SQL", "Statistics"],
        "interests": ["Technology", "Science"],
        "personality": {"analytical": 0.9, "creative": 0.4, "social": 0.5},
        "education": "PhD",
        "experience": 5
    }
    
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 200
    data = response.json()
    
    # Verify response structure
    assert "careers" in data
    assert "model_version" in data
    assert data["model_version"] == "1.0"
    
    careers = data["careers"]
    assert len(careers) == 5
    
    # Verify elements and confidences
    total_confidence = 0
    for career in careers:
        assert "title" in career
        assert "confidence" in career
        assert isinstance(career["title"], str)
        assert isinstance(career["confidence"], int)
        assert 0 <= career["confidence"] <= 100
        total_confidence += career["confidence"]
        
    # Verify confidence scores sum to exactly 100%
    assert total_confidence == 100
