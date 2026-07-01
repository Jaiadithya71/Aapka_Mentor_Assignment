# **Research and Discoveries Report: Career Recommendation Engine**

---

## **1. Executive Summary**
This document preserves the data discoveries, statistical evaluations, and model experiments performed on the synthetic user profiles dataset. These findings explain the mathematical characteristics of the dataset, outline the behavior of multi-label classification on it, and serve as a baseline for future exploration.

---

## **2. Baseline Model Performance & The "Trivial Predictor"**

During initial training using an 80/20 train/test split:
* **Models Evaluated**: Multi-Output Random Forest and XGBoost.
* **Evaluation Metrics**:
  * **LRAP**: XGBoost achieved **0.4664** (compared to a random baseline of **0.243**), proving the model has learned ranking structures.
  * **Precision@3**: XGBoost achieved **0.2733** (meaning 27.33% of the top 3 recommendations are actual matches).
  * **Hamming Loss**: Both models got **0.2412** (24.12% error rate).
* **The Discrepancy**:
  When using a standard binary classification threshold of **0.5**, the models returned **0 True Positives (TP)** and **0 False Positives (FP)** across all 8 careers. 
  * *Reason*: The base rate of active careers is low (~24%). Because the data contains heavy noise, the calibrated models correctly refused to output probabilities $\ge 0.5$. Since all probabilities remained under 50%, they were all rounded down to `0` (inactive), resulting in a trivial model that recommended nothing.

![Probability Calibration Curves](visuals/calibration_curves.png)

---

## **3. Statistical Discoveries & Data Profiling**

To understand why the signals were so flat, we performed a series of statistical tests on the dataset:

### **A. Low Linear Correlation**
Pearson correlations between the raw engineered features (skill flags, interest densities) and the target career labels are extremely weak, bounded below **0.12** in absolute value.

### **B. Mutual Information (MI) Analysis**
We calculated Mutual Information scores (an information-theoretic, scale-independent metric for capturing non-linear dependencies):
* **Result**: All MI scores are close to zero (ranging from **0.001 to 0.035**).
* **Interpretation**: There is almost no direct statistical dependency between individual raw features and target career assignments.

### **C. Empirical Career Profiling**
We grouped the 500 users by their recommended target careers and analyzed their averages:
* **Personality Traits**: Analytical (avg: `0.58–0.62`), Creative (avg: `0.59–0.61`), and Social (avg: `0.61–0.65`) are almost identical across all 8 careers.
* **Experience**: Averages `4.6–5.3 years` across all careers.
* **Education**: Uniformly distributed (about 25% each for High School, Bachelor, Master, PhD) across all careers.
* **Discrepancy Findings**:
  * For **Financial Analyst**, the most common education level is **High School (33.3%)**.
  * For **UX Designer**, the most common education level is **PhD (32.8%)**.
  * For **UX Designer**, the top skills are **SQL** and **Data Analysis**.
  * For **Software Engineer**, the top skill is **Statistics**.
  * For **Financial Analyst**, the top skills are **Python** and **Java**.

These findings confirm that **the synthetic dataset labels were generated with high random noise relative to the features.**

![Target Career Label Frequency](visuals/class_distribution.png)

![Feature Correlation Matrix](visuals/feature_correlation.png)

---

## **4. Hypothesis Testing Per Profession**

We performed two-sample **T-tests** (continuous variables) and **Chi-Square tests** (categorical/binary variables) comparing users recommended for a specific career (Group A) vs. all other users (Group B).

| Career | Statistically Significant Features ($p < 0.05$) | Key Empirical Means / Proportions |
| :--- | :--- | :--- |
| **Data Scientist** | Interest: `Technology` ($p = 0.0258$) | Group A: **32.8%** possess \| Group B: **22.2%** possess |
| **Software Engineer**| Skill: `Creative Writing` ($p = 0.0398$, Negative) | Group A: **17.0%** possess \| Group B: **27.1%** possess |
| **UX Designer** | *None* | No significant traits, skills, or interests. |
| **Research Scientist**| *None* | No significant traits, skills, or interests. |
| **Product Manager** | *None* | No significant traits, skills, or interests. |
| **Marketing Specialist**| Trait: `Social` ($p = 0.0409$) <br> Education Level ($p = 0.0275$) <br> Skill: `UI/UX` ($p = 0.0064$) <br> Skill: `Python` ($p = 0.0269$, Negative) | Social Mean: Group A = **0.650** \| Group B = **0.600** <br> High School: Group A = **32.2%** \| Group B = **21.6%** <br> UI/UX: Group A = **33.0%** \| Group B = **20.3%** <br> Python: Group A = **15.7%** \| Group B = **26.2%** |
| **Financial Analyst** | Education Level ($p = 0.0471$) | High School: Group A = **33.3%** \| Group B = **21.3%** |
| **Business Analyst** | *None* | No significant traits, skills, or interests. |

![Top 15 Feature Importances](visuals/feature_importance.png)

---

## **5. Threshold Optimization Experiment**

To solve the "all 0s" prediction issue, we ran an experiment to optimize decision thresholds class-by-class on a validation set to maximize F1-scores.

### **Optimal Thresholds Found**
* **Business Analyst**: 0.05
* **Data Scientist**: 0.10
* **Financial Analyst**: 0.15
* **Marketing Specialist**: 0.05
* **Product Manager**: 0.05
* **Research Scientist**: 0.10
* **Software Engineer**: 0.05
* **UX Designer**: 0.05

### **Evaluation on Test Set**
* **Hamming Loss**: **0.6088** (increased from 0.2412 due to False Positives).
* **Precision@3**: **0.2600** (stable ranking performance).
* **LRAP**: **0.4489** (stable ranking performance).
* **Confusion Matrix Result**:
  By lowering the thresholds, the model successfully generated True Positives and achieved **high Recall** (low False Negatives). For example:
  * Business Analyst: **30** TPs out of 31 actual targets (only 1 FN).
  * Software Engineer: **15** TPs out of 19 actual targets (only 4 FNs).
  * *Trade-off*: Due to noise, it predicted many False Positives (FPs), which explains the higher Hamming Loss.

![Confusion Matrices per Target Career](visuals/confusion_matrices.png)

---

## **6. Multivariate Joint Analysis (All 35 Columns)**

When evaluating all 35 features simultaneously (traits, experience, education, skills, and interests), we uncovered how classifiers combine columns to detect recommendations:

### **A. Software Engineer**
* **Positive Drivers**: `skill_ui_ux` (+0.3270), `interest_management` (+0.2967), `skill_cloud_computing` (+0.2893).
* **Negative Drivers**: `skill_business_strategy` (-0.5403), `skill_creative_writing` (-0.5345), `social` trait (-0.3417).
* **Decision Rules**: Splits on `Creative Writing <= 0.50`, then `Experience <= 0.50`, then `Analytical <= 0.58` to predict presence.

### **B. UX Designer**
* **Positive Drivers**: `skill_sql` (+0.3309), `skill_creative_writing` (+0.3074), `interest_science` (+0.2937).
* **Negative Drivers**: `skill_ui_ux` (-0.4594), `interest_sports` (-0.3292), `interest_technology` (-0.2801).
* **Decision Rules**: Splits on `Creative > 0.41`, `Education > 2.50` (PhD/Master), and `Creative <= 0.57`.

### **C. Product Manager**
* **Positive Drivers**: `interest_science` (+0.4129), `skill_excel` (+0.3054), `social` (+0.2689).
* **Negative Drivers**: `analytical` (-0.3956), `skill_machine_learning` (-0.2617).
* **Decision Rules**: Splits on `Social > 0.23`, `Experience <= 6.50`, and `Creative > 0.37`.

### **D. Research Scientist**
* **Positive Drivers**: `social` (+0.6585), `skill_machine_learning` (+0.4627), `skill_java` (+0.4384).
* **Negative Drivers**: `analytical` (-0.3479), `skill_leadership` (-0.2945).
* **Decision Rules**: Splits on `Social > 0.53`, `Analytical > 0.44`, and `Creative > 0.28`.

---

## **7. Strategic Conclusions for Next Steps**

1. **Ranking Over Classification**: Because raw probabilities are compressed, using the model to **rank** careers (sorting top 5) is statistically robust, whereas applying a strict binary threshold is noisy.
2. **Synthetic Data Real-world Limitation**: The multivariate associations learned by the model (e.g. UX Designers penalized by UI/UX skills, Software Engineers penalized by Technology interest) are counter-intuitive and differ from real-world career paths because of synthetic generation noise.
3. **Value of Hybrid Heuristics**: To build a product that real clients find relatable and helpful, combining the ML model's ranking with **logical real-world heuristics** (e.g., boosting UX Designer if the user has UI/UX skills) is essential to override synthetic noise.

