import numpy as np
import pandas as pd
from sklearn.multioutput import MultiOutputClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import hamming_loss, label_ranking_average_precision_score, confusion_matrix
import xgboost as xgb

def train_and_calibrate(X_train, y_train, model_type='xgb', calibrate=True, cv=5, random_state=42):
    """
    Trains a MultiOutputClassifier with optional probability calibration.
    """
    if model_type == 'rf':
        base_estimator = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=random_state)
    elif model_type == 'xgb':
        base_estimator = xgb.XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, 
                                            eval_metric='logloss', random_state=random_state)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
        
    if calibrate:
        # Wrap base estimator in calibration
        calibrated_estimator = CalibratedClassifierCV(estimator=base_estimator, method='sigmoid', cv=cv)
        model = MultiOutputClassifier(calibrated_estimator)
    else:
        model = MultiOutputClassifier(base_estimator)
        
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test, threshold=0.5):
    """
    Evaluates a trained MultiOutputClassifier model on test data.
    """
    # Predict probabilities for each class
    probs_list = model.predict_proba(X_test)
    
    # Pack into array of shape (n_samples, n_classes)
    pred_probabilities = np.column_stack([p[:, 1] for p in probs_list])
    
    # Make predictions based on threshold
    predictions = (pred_probabilities >= threshold).astype(int)
    
    # Calculate metrics
    h_loss = hamming_loss(y_test, predictions)
    lrap = label_ranking_average_precision_score(y_test, pred_probabilities)
    
    # Precision@3 calculation
    n_samples = y_test.shape[0]
    p_at_3_scores = []
    for i in range(n_samples):
        # Sort indices of probabilities in descending order and pick top 3
        top_3_indices = np.argsort(pred_probabilities[i])[-3:]
        hits = np.sum(y_test[i, top_3_indices])
        p_at_3_scores.append(hits / 3.0)
    precision_at_3 = np.mean(p_at_3_scores)
    
    return {
        'predictions': predictions,
        'pred_probabilities': pred_probabilities,
        'hamming_loss': h_loss,
        'lrap': lrap,
        'precision_at_3': precision_at_3
    }

def perform_error_analysis(y_test, predictions, pred_probabilities, class_names):
    """
    Calculates detailed class-wise metrics like true positives, negatives, and errors.
    """
    class_errors = []
    for idx, name in enumerate(class_names):
        cm = confusion_matrix(y_test[:, idx], predictions[:, idx])
        tn, fp, fn, tp = cm.ravel()
        class_errors.append({
            'career': name,
            'true_positives': int(tp),
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'total_errors': int(fp + fn)
        })
        
    return {
        'class_errors': class_errors
    }

def get_confusion_matrices(y_test, predictions, class_names):
    """
    Generates a dict of confusion matrices for each career path.
    """
    matrices = {}
    for idx, name in enumerate(class_names):
        matrices[name] = confusion_matrix(y_test[:, idx], predictions[:, idx])
    return matrices
