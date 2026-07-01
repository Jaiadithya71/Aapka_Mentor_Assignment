# **Assignment: Core AI/ML Components for Career Recommendation Engine**

---

**Objective**: Build and evaluate the core machine learning components for a career recommendation system that maps user attributes to career options with confidence scores. Focus on model development, evaluation, and deployment without full web scraping integration.

**Dataset Provided**:

- Synthetic user profiles dataset (CSV) with:
    - Skills (Python, SQL, Communication, etc.)
    - Interests (Technology, Arts, Business, etc.)
    - Personality traits (Analytical, Creative, Social scores)
    - Education level
    - Work experience
    - Target career labels (multi-label format)

---

### **Task 1: Data Engineering & Feature Development (25%)**

**Requirements**:

1. Load and analyze the provided dataset
2. Engineer features from user attributes:
    - Create skill clusters (e.g., "technical_skills", "soft_skills")
    - Develop interest profiles (e.g., "tech_oriented", "creative_oriented")
    - Normalize personality trait scores
    - Encode education level and experience
3. Handle class imbalance in career labels
4. Create a feature importance analysis

**Deliverables**:

- Jupyter notebook with data preprocessing pipeline
- Feature correlation matrix
- Visualization of feature importance
- Clean, documented preprocessing code

---

### **Task 2: Multi-Label Career Prediction Model (40%)**

**Requirements**:

1. Implement a multi-label classification model using scikit-learn
    - Test at least 2 algorithms (e.g., Random Forest, XGBoost)
    - Justify your final model choice
2. Optimize hyperparameters using cross-validation
3. Implement probability calibration for confidence scores
4. Evaluate using:
    - Hamming loss
    - Precision@k (top 3 careers)
    - Label ranking average precision
5. Perform error analysis on misclassifications

**Deliverables**:

- Model training and evaluation notebook
- Confusion matrix for top careers
- Probability calibration curve
- Error analysis report (common misclassifications)
- Saved model file (.pkl)

---

### **Task 3: Confidence Score Engineering (20%)**

**Requirements**:

1. Develop a confidence scoring system:
    - Combine model probabilities with feature-based heuristics
    - Implement a rule-based adjustment for edge cases
    - Ensure scores sum to 100% for top recommendations
2. Create a confidence validation framework:
    - Test against known career paths
    - Measure confidence vs. actual match quality
3. Document confidence calculation methodology

**Deliverables**:

- Confidence scoring algorithm
- Validation metrics for confidence scores
- Documentation of confidence calculation
- Sample confidence outputs for 5 test cases

---

### **Task 4: Model Deployment API (15%)**

**Requirements**:

1. Create a minimal Flask/FastAPI with:
    - `/predict` endpoint that accepts user features
    - Returns top 5 careers with confidence scores
    - Includes input validation
2. Implement model versioning
3. Create a simple test suite for the API
4. Write API documentation

**Sample API Flow**:

```python
# Input
POST /predict
{
  "skills": ["Python", "Communication"],
  "interests": ["Technology", "Management"],
  "personality": {"analytical": 0.8, "creative": 0.4, "social": 0.7},
  "education": "Bachelor",
  "experience": 3
}

# Output
{
  "careers": [
    {"title": "Data Scientist", "confidence": 87},
    {"title": "Product Manager", "confidence": 76},
    {"title": "Business Analyst", "confidence": 65},
    {"title": "UX Researcher", "confidence": 52},
    {"title": "Software Engineer", "confidence": 48}
  ],
  "model_version": "1.0"
}
```

**Deliverables**:

- API implementation code
- Test suite for API endpoints
- API documentation (Swagger/OpenAPI)
- Docker file (optional bonus)

---

### **Evaluation Rubric**

| **Component** | **Weight** | **Key Evaluation Criteria** |
| --- | --- | --- |
| **Data Engineering** | 25% | Feature creativity, analysis depth, code quality |
| **Model Development** | 40% | Algorithm selection, evaluation rigor, optimization |
| **Confidence Engineering** | 20% | Scoring logic, validation, documentation |
| **API Deployment** | 15% | Endpoint functionality, testing, documentation |
| **Code Quality** | Important | Readability, modularity, documentation, error handling |

---

### **Candidate Instructions**

> You have 48 hours to complete this assignment focused on the core AI/ML components of a career recommendation system. The assignment tests your ability to:
> 
> 1. *Engineer meaningful features from user attributes*
> 2. *Build and evaluate a multi-label classification model*
> 3. *Develop reliable confidence scoring for recommendations*
> 4. *Deploy the model as a production-ready API*
> 
> *Deliverables:*
> 
> - Jupyter notebooks for data analysis and model development
> - Python scripts for preprocessing and confidence scoring
> - API implementation with documentation
> - Saved model file
> - Brief report explaining your design decisions*
> 
> *Focus on:*
> 
> - Model performance and evaluation rigor
> - Confidence score reliability
> - Clean, maintainable code
> - Clear documentation of your approach*
