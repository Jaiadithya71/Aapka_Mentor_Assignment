# **Career Recommendation Engine**

A microservice featuring a multi-label classification model combined with a domain-based heuristic blending algorithm that matches user attributes to target careers with normalized confidence scores.

---

## **Project Structure**
```text
Basic_ML_project/
├── api/
│   ├── main.py          # FastAPI application server
│   ├── schemas.py       # Pydantic request/response validation models
│   └── tests/
│       └── test_api.py  # Unit and integration test suite
├── notebooks/
│   ├── 01_data_engineering.ipynb           # EDA and preprocessing notebook
│   └── 02_model_training_evaluation.ipynb  # Modeling and evaluation notebook
├── src/
│   ├── preprocessing.py      # Feature engineering pipeline
│   ├── model_utils.py        # Model training, calibration, and evaluation
│   └── confidence_scorer.py  # Hybrid model-heuristic confidence scorer
├── static/
│   ├── feature_correlation.png  # EDA feature correlation plot
│   ├── feature_importance.png   # RandomForest feature importances plot
│   ├── calibration_curves.png   # Sigmoid probability calibration curves
│   └── confusion_matrices.png   # Multi-label confusion matrices
├── ASSIGNMENT.md         # Original task description
├── REPORT.md             # Detailed engineering and ML report
├── Dockerfile            # Container configuration file
├── requirements.txt      # Project library dependencies
└── README.md             # Setup and running instructions (this file)
```

---

## **Setup & Installation**

### **1. Virtual Environment**
We recommend Python 3.10+ to run this project. Set up a virtual environment and install the dependencies:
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

---

## **Running the Project**

### **1. Train and Calibrate the Model**
To execute the data processing pipeline, fit the models (comparing Random Forest & XGBoost), generate validation charts, and save the serialized model bundle `model.pkl`, run the training script:
```bash
python scratch/run_training.py
```
This updates all the visualization figures in the `static/` directory and serializes the model to the root folder.

### **2. Run the FastAPI App**
Start the API locally using uvicorn:
```bash
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```
- **Interactive Documentation**: Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) in your browser to access the Swagger UI.
- **Health Check Endpoint**: `GET http://127.0.0.1:8000/health`
- **Prediction Endpoint**: `POST http://127.0.0.1:8000/predict`

### **3. Run the Automated Tests**
Run the pytest test suite to verify endpoint responses and validations:
```bash
python -m pytest api/tests/test_api.py
```

---

## **Docker Integration**

To containerize the service, build and run the Docker image:

```bash
# Build the container
docker build -t career-recommender:1.0 .

# Run the container
docker run -p 8000:8000 career-recommender:1.0
```
The microservice will be available at `http://localhost:8000`.

---

## **Sample API Payloads**

### **Request Body (`POST /predict`)**
```json
{
  "skills": ["Python", "SQL", "Statistics", "Machine Learning"],
  "interests": ["Technology", "Science"],
  "personality": {
    "analytical": 0.9,
    "creative": 0.45,
    "social": 0.5
  },
  "education": "PhD",
  "experience": 5
}
```

### **Response Body (`200 OK`)**
```json
{
  "careers": [
    {
      "title": "Research Scientist",
      "confidence": 32
    },
    {
      "title": "Data Scientist",
      "confidence": 25
    },
    {
      "title": "Business Analyst",
      "confidence": 17
    },
    {
      "title": "Software Engineer",
      "confidence": 17
    },
    {
      "title": "Financial Analyst",
      "confidence": 9
    }
  ],
  "model_version": "1.0"
}
```
*Note: The returned confidence scores represent the relative confidence among the top 5 recommendations and strictly sum to 100%.*
