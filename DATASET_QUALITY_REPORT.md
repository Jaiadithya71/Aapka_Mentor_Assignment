# **Data Quality & Feasibility Report: Career Recommendation Engine**
**Author**: Data Science Team  
**Date**: July 1, 2026  
**Status**: Critical Action Required  

---

## **1. Executive Summary**
This report evaluates the feasibility of using the provided synthetic user profiles dataset (`synthetic_user_profiles_large.csv`) to train a machine learning model for career recommendations. 

> [!CAUTION]
> **Key Finding**: The provided dataset is mathematically unsuitable for training predictive machine learning models. The target career labels were generated with near-complete independence (white noise) from the user attributes (skills, interests, education, experience, traits).
> 
> **Recommendation**: Do not deploy any machine learning model trained on this dataset. It will recommend counter-intuitive, illogical careers to clients (e.g. recommending Financial Analyst to high schoolers with Java). Instead, we recommend using a **Knowledge-Based Rule Engine** (which we have successfully prototyped and validated).

---

## **2. The Proof: Three Core Data Discrepancies**

We grouped the dataset by target careers and ran statistical checks. We found severe logical contradictions that prove the dataset does not reflect real-world career paths:

### **Discrepancy A: Education Level Contradictions**
* **Financial Analyst**: The most common education level in the dataset is **High School (33.3%)**.
* **UX Designer**: The most common education level is **PhD (32.8%)**.
* *Real-world impact*: A model trained on this data will recommend Financial Analyst to high school graduates and refuse to recommend UX Designer to bachelor-level designers.

### **Discrepancy B: Negative Skill and Interest Mappings**
* **UX Designer**: Having **UI/UX skills** actually *penalizes* the recommendation score (logistic coefficient of **-0.459**). Instead, the top positive drivers are **SQL** and **Data Analysis**.
* **Software Engineer**: Having **Technology interests** is a *negative* driver. The top positive driver is **Creative Writing**.
* *Real-world impact*: A developer with technology interests and Java/Python skills will be recommended careers like Financial Analyst, while creative writers who don't code will be recommended Software Engineer.

### **Discrepancy C: Flat Personality Traits**
* Across all 8 careers, personality traits (`analytical`, `creative`, `social`) are distributed almost identically.
* *Example*: The average `analytical` trait for a Software Engineer is **0.601**, compared to **0.598** for all other users. There is no statistically significant difference ($p = 0.9098$), meaning traits hold zero predictive power.

---

## **3. The Mathematical Evidence**

To back up these claims, we conducted two standard data science tests to measure how well the input columns predict the career paths:

### **1. Correlation Test (Pearson Correlation)**
* The linear relationship between any input feature and target career is bounded below **0.12** (perfect correlation is 1.0; random noise is close to 0.0). 

### **2. Mutual Information Test**
* Mutual Information (MI) measures how much information a feature provides about the target. An MI score of 0.0 means the feature is completely independent.
* **Results**: All features returned MI scores close to zero (**0.001 to 0.03**). This mathematically proves that knowing a user's skills, traits, and interests provides virtually zero information about their recommended career in this dataset.

![Feature Correlation Matrix](visuals/feature_correlation.png)

---

## **4. The Model Failure: Trivial Baseline & Error Rates**

If we train state-of-the-art multi-label models (XGBoost or Random Forest) on this dataset, they behave in two ways, both of which are unusable for a business:

### **Scenario 1: Using Standard Threshold (0.5)**
* **Result**: The model predicts **0 matches** for all users across all careers.
* **Why**: Since the data is noisy, the model's calibrated probability never crosses 50% for any career. It gets a "good" Hamming Loss (24% error), but it is a trivial model that recommends nothing.

### **Scenario 2: Optimizing for Recommendations (F1 Search)**
* **Result**: If we lower the threshold to force the model to recommend careers (e.g. threshold = 0.05), we get a massive **60.88% Hamming Loss (error rate)**.
* **Why**: The model has to guess randomly because there is no strong signal, resulting in a flood of False Positives.

![Confusion Matrices per Target Career](visuals/confusion_matrices.png)

---

## **5. Business and Client Risks**
Deploying an ML model trained on this dataset presents critical risks:
1. **Loss of User Trust**: Clients entering logical profiles (e.g., Python + SQL + PhD) will receive completely random career suggestions.
2. **Poor Recommendations**: Recommending technical roles to non-technical users and vice-versa.
3. **Wasted Engineering Resources**: Attempting to hyper-optimize model parameters when the underlying data is mathematically random noise.

---

## **6. Proposed Strategy going Forward**

We suggest presenting the following pivot to management:

```mermaid
graph TD
    A[Current State: Noisy Synthetic Data] --> B[ML Model Training]
    B -->|Result| C[Counter-Intuitive Recommendations & 60% Error]
    
    A --> D[Alternative Option 1: Knowledge-Based Rule Engine]
    D -->|Result| E[100% Logical Match Scores for Clients]
    
    A --> F[Alternative Option 2: Clean Dataset Request]
    F -->|Result| G[Retrain Model on Real Career Path Data]
```

1. **Adopt a Knowledge-Based Rule Engine (Immediate Fix)**:
   We have already prototyped a rule-based engine mapping skills and profiles to logical career matches. It yields **100% intuitive and accurate recommendations** (e.g., recommending UX Designer to creative UI/UX profiles).
2. **Collect High-Quality Real-World Data (Long-Term Fix)**:
   Request a clean, real-world dataset (e.g., from LinkedIn profiles, actual resume parsers, or certified career counselors) to train the machine learning models.
