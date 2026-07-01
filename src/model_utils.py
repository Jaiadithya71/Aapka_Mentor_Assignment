import numpy as np
import pandas as pd
from sklearn.multioutput import MultiOutputClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import hamming_loss, label_ranking_average_precision_score, confusion_matrix
from sklearn.model_selection import GridSearchCV
import pickle

def get_base_model(model_type='rf', random_state=42):
    if model_type == 'rf':
        return RandomForestClassifier(random_state=random_state, n_jobs=-1)
    elif model_type == 'xgb':
        from xgboost import XGBClassifier
        # use eval_metric='logloss' to avoid warnings
        return XGBClassifier(random_state=random_state, eval_metric='logloss', n_jobs=-1)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

def train_and_calibrate(X_train, y_train, model_type='rf', calibrate=True, cv=5, random_state=42):
    """
    Trains a multi-label classification model.
    If calibrate=True, wraps the base estimator inside CalibratedClassifierCV 
    and then wraps it in MultiOutputClassifier.
    """
    base_est = get_base_model(model_type, random_state)
    
    if calibrate:
        # Wrap the base estimator in calibration, then wrap in MultiOutputClassifier
        calibrated_est = CalibratedClassifierCV(estimator=base_est, method='sigmoid', cv=cv)
        model = MultiOutputClassifier(calibrated_est)
    else:
        model = MultiOutputClassifier(base_est)
        
    model.fit(X_train, y_train)
    return model

def tune_hyperparameters(X_train, y_train, model_type='rf', cv=5, random_state=42):
    """
    Performs grid search to find the best hyperparameters.
    """
    base_est = get_base_model(model_type, random_state)
    # We wrap in MultiOutputClassifier for grid search
    model = MultiOutputClassifier(base_est)
    
    if model_type == 'rf':
        param_grid = {
            'estimator__n_estimators': [50, 100, 200],
            'estimator__max_depth': [5, 10, None],
            'estimator__min_samples_split': [2, 5]
        }
    elif model_type == 'xgb':
        param_grid = {
            'estimator__n_estimators': [50, 100, 150],
            'estimator__max_depth': [3, 5, 7],
            'estimator__learning_rate': [0.05, 0.1, 0.2]
        }
        
    grid_search = GridSearchCV(model, param_grid, cv=cv, scoring='f1_micro', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    return grid_search.best_estimator_, grid_search.best_params_

def precision_at_k(y_true, y_pred_probs, k=3):
    """
    Computes the Precision@K metric: for each sample, look at the top K predicted labels
    and count what fraction of them are correct, then average over all samples.
    """
    y_true = np.array(y_true)
    y_pred_probs = np.array(y_pred_probs)
    n_samples = y_true.shape[0]
    
    precision_scores = []
    for i in range(n_samples):
        # Sort indices by prediction probability in descending order, take top k
        top_k_indices = np.argsort(y_pred_probs[i])[-k:]
        hits = np.sum(y_true[i, top_k_indices])
        precision_scores.append(hits / k)
        
    return np.mean(precision_scores)

def evaluate_model(model, X_test, y_test, threshold=0.5):
    """
    Evaluates the multi-label model on test data.
    """
    # Predict probabilities (list of 2D arrays, one per label, from MultiOutputClassifier)
    probs_list = model.predict_proba(X_test)
    
    # Standard scikit-learn MultiOutputClassifier.predict_proba returns a list of length n_classes.
    # For binary classification per output, each element in the list has shape (n_samples, 2).
    # We want to extract the probability of the positive class (column 1) for each label.
    y_pred_probs = np.column_stack([p[:, 1] for p in probs_list])
    
    # Threshold to get binary predictions
    y_pred = (y_pred_probs >= threshold).astype(int)
    
    # Calculate metrics
    h_loss = hamming_loss(y_test, y_pred)
    lrap = label_ranking_average_precision_score(y_test, y_pred_probs)
    pat3 = precision_at_k(y_test, y_pred_probs, k=3)
    
    return {
        'hamming_loss': h_loss,
        'lrap': lrap,
        'precision_at_3': pat3,
        'pred_probabilities': y_pred_probs,
        'predictions': y_pred
    }

def get_confusion_matrices(y_true, y_pred, class_names):
    """
    Calculates the binary confusion matrix for each class label.
    """
    cms = {}
    for idx, name in enumerate(class_names):
        cms[name] = confusion_matrix(y_true[:, idx], y_pred[:, idx])
    return cms

def perform_error_analysis(y_true, y_pred, y_pred_probs, class_names):
    """
    Analyzes common misclassifications and outputs a report dict.
    """
    n_samples = y_true.shape[0]
    n_labels = len(class_names)
    
    # 1. Class-wise false positives and false negatives
    error_summary = []
    for idx, name in enumerate(class_names):
        true_labels = y_true[:, idx]
        pred_labels = y_pred[:, idx]
        
        fp = np.sum((true_labels == 0) & (pred_labels == 1))
        fn = np.sum((true_labels == 1) & (pred_labels == 0))
        tp = np.sum((true_labels == 1) & (pred_labels == 1))
        tn = np.sum((true_labels == 0) & (pred_labels == 0))
        
        error_summary.append({
            'career': name,
            'true_positives': int(tp),
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'total_errors': int(fp + fn)
        })
        
    # 2. Find common co-occurring errors (pairs of careers where the model swaps them)
    # e.g., predicting career A when career B was true, but A was false
    co_occurrences = {}
    for i in range(n_samples):
        for j in range(n_labels):
            for k in range(n_labels):
                if j == k:
                    continue
                # Case: career j predicted instead of career k
                # (j is FP, k is FN)
                if y_pred[i, j] == 1 and y_true[i, j] == 0 and y_pred[i, k] == 0 and y_true[i, k] == 1:
                    pair = (class_names[j], class_names[k])
                    co_occurrences[pair] = co_occurrences.get(pair, 0) + 1
                    
    sorted_pairs = sorted(co_occurrences.items(), key=lambda x: x[1], reverse=True)
    pair_reports = [{'predicted_instead': p[0], 'actual_target': p[1], 'count': c} for p, c in sorted_pairs[:10]]
    
    return {
        'class_errors': error_summary,
        'common_misclassifications': pair_reports
    }
