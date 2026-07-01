# **Career Recommendation Engine - Rebuilt & Verified Workspace**

This repository contains the complete production-ready infrastructure, source modules, and Jupyter notebooks for the Career Recommendation Engine.

---

## **System Architecture & Data Flow**

The diagram below outlines how the system transforms raw user inputs, predicts career matching probabilities using a calibrated XGBoost classifier, and blends them with domain-knowledge heuristics to return normalized confidence scores.

```mermaid
graph TD
    A[User Profile Input] --> B[CareerFeaturePipeline in src/preprocessing.py]
    B -->|Engineers 35 Features| C[Calibrated XGBoost Model in model.pkl]
    C -->|Calculates Probabilities| D[CareerConfidenceScorer in src/confidence_scorer.py]
    A -->|Skills, Interests, Edu, Exp| D
    D -->|Blends ML & Heuristic Scores| E[Normalize Top 5 to Sum to 100%]
    E --> F[FastAPI /predict Response]
```

---

## **Project Structure**
```text
Basic_ML_project/
├── api/
│   ├── main.py          # FastAPI application server (configured for eager-loading model.pkl)
│   ├── schemas.py       # Pydantic request/response validation schemas
│   └── tests/
│       └── test_api.py  # Automated integration test suite (3 passed)
├── notebooks/
│   ├── 01_data_engineering.ipynb           # Populated notebook for EDA, Preprocessing, and Importance
│   └── 02_model_training_evaluation.ipynb  # Populated notebook for training, calibration, and validation
├── src/
│   ├── preprocessing.py      # Feature engineering pipeline module
│   ├── model_utils.py        # Model training and metric evaluation helpers
│   └── confidence_scorer.py  # Blended confidence scorer with logical profiles
├── visuals/                  # Generated high-resolution presentation charts
├── ASSIGNMENT.md               # Original assignment description
├── RESEARCH_AND_DISCOVERIES.md  # Comprehensive research analysis report
├── DATASET_QUALITY_REPORT.md   # Manager-facing feasibility and data quality report
├── SAMPLE_OUTPUTS.md           # Task 3 sample outputs for 5 validation cases
├── Dockerfile                  # Containerization file (Bonus deliverable)
├── requirements.txt            # Package dependencies
└── README.md                   # Setup instructions (this file)
```

---

## **Visual Analysis & Key Charts**

Below are the key visualizations generated from our statistical analysis of the synthetic user profiles dataset:

### **1. Target Career Label Frequencies**
Shows the distribution of target careers across the 500 profiles. The classes are well-balanced.
![Target Career Label Frequency](visuals/class_distribution.png)

### **2. Feature Correlation Matrix**
Demonstrates the extremely weak linear relationship (all under 0.12) between engineered features and target career paths.
![Feature Correlation Matrix](visuals/feature_correlation.png)

### **3. Aggregated Feature Importance**
Ranks the top 15 features used by the Random Forest classifier. Scaled traits and experience dominate the splits.
![Top 15 Feature Importances](visuals/feature_importance.png)

### **4. Model Calibration Curves**
Validates that our sigmoid calibration maps model logits to reliable probability distributions.
![Probability Calibration Curves](visuals/calibration_curves.png)

### **5. Confusion Matrices**
Grid showing true positive, negative, and error counts across the 8 career choices.
![Confusion Matrices per Target Career](visuals/confusion_matrices.png)

---

## **Key Data Discoveries & Deliverables**
* **Statistical Exploration**: For a detailed breakdown of correlations, mutual information, per-profession T-tests, Chi-Square significance, and threshold optimization, see **[RESEARCH_AND_DISCOVERIES.md](file:///c:/Users/jaiad/Personal_Work_Related/Personal%20Projects/Basic_ML_project/RESEARCH_AND_DISCOVERIES.md)**. 
* **Management Report**: To present the findings directly to senior stakeholders, see **[DATASET_QUALITY_REPORT.md](file:///c:/Users/jaiad/Personal_Work_Related/Personal%20Projects/Basic_ML_project/DATASET_QUALITY_REPORT.md)**.
* **Confidence Scorer Validation**: To review the validation of our hybrid scoring algorithm and its exact outputs for 5 edge-case personas, see **[SAMPLE_OUTPUTS.md](file:///c:/Users/jaiad/Personal_Work_Related/Personal%20Projects/Basic_ML_project/SAMPLE_OUTPUTS.md)** (satisfies Task 3 requirements).

---

## **Setup & Installation**

### **1. Virtual Environment**
Set up a Python 3.10+ virtual environment and install the required dependencies (which include `scikit-learn`, `xgboost`, `fastapi`, `uvicorn`, `pytest`, `jupyter`, and `ipykernel`):
```bash
# Create environment
python -m venv venv

# Activate environment (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# Activate environment (Linux / macOS)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### **2. Running Notebooks**
Select the **Python 3.13.1** kernel inside VS Code (or your notebook environment) to run cells in `notebooks/01_data_engineering.ipynb` and `notebooks/02_model_training_evaluation.ipynb`.

### **3. Running Tests**
Verify the API validation and prediction logic:
```bash
python -m pytest api/tests/test_api.py
```
*(All 3 tests will run and pass, confirming endpoints are functional).*

### **4. API Documentation (Swagger & OpenAPI)**
FastAPI auto-generates interactive API documentation at startup. Once you run the local server (using `uvicorn api.main:app --reload`), you can access these pages directly:
* **Interactive Swagger UI**: [http://localhost:8000/docs](http://localhost:8000/docs) (Allows you to send test prediction payloads directly in the browser).
* **Structured ReDoc Documentation**: [http://localhost:8000/redoc](http://localhost:8000/redoc) (Clean, design-friendly layout).
* **Raw OpenAPI JSON**: [http://localhost:8000/openapi.json](http://localhost:8000/openapi.json) (The underlying API schema spec).
