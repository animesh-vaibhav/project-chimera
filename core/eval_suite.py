import numpy as np
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
    matthews_corrcoef, cohen_kappa_score, brier_score_loss, log_loss, roc_auc_score
)
from scipy import stats
import json
import time

def compute_ece(probs, labels, n_bins=10):
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = predictions == labels
    
    ece = 0.0
    mce = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(accuracies[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            diff = np.abs(avg_confidence_in_bin - accuracy_in_bin)
            ece += diff * prop_in_bin
            mce = max(mce, diff)
    return float(ece), float(mce)

def evaluate_classification(y_true, y_probs, class_names=None):
    y_true = np.asarray(y_true)
    y_probs = np.asarray(y_probs)
    y_pred = np.argmax(y_probs, axis=1)
    
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    p_micro, r_micro, f1_micro, _ = precision_recall_fscore_support(y_true, y_pred, average='micro', zero_division=0)
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    
    per_class_f1 = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)[2].tolist()
    
    # ECE and MCE
    ece, mce = compute_ece(y_probs, y_true, n_bins=10)
    
    # Log loss (NLL)
    try:
        nll = float(log_loss(y_true, y_probs))
    except Exception:
        nll = 0.0
        
    return {
        'accuracy': float(acc),
        'balanced_accuracy': float(bal_acc),
        'mcc': float(mcc),
        'kappa': float(kappa),
        'f1_macro': float(f1_macro),
        'f1_micro': float(f1_micro),
        'f1_weighted': float(f1_weighted),
        'per_class_f1': per_class_f1,
        'ece_10bin': float(ece),
        'mce': float(mce),
        'nll': float(nll)
    }
