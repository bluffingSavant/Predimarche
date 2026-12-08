"""
This file serves as a placeholder for few metrics definition that could be used
in the context of gps and gait prediction.
"""
import numpy as np
import torch 
from sklearn.metrics import f1_score

def accuracy_within_tolerance(y_true, y_pred, tolerance=1):
    return np.mean(np.abs(y_pred - y_true) <= tolerance)

def rmse(y_true, y_pred):
    diff = y_pred.squeeze() - y_true
    return torch.sqrt(torch.mean(diff ** 2)).item()

def f1_score_per_class(y_true, y_pred):
    return f1_score(y_true, y_pred, average=None)

def soft_balanced_accuracy(y_true_soft, y_pred_prob):
    """
    y_true_soft: (N,) in [0,1]
    y_pred_prob: (N,) in [0,1]
    """
    y_pred_prob = y_pred_prob.squeeze()  # Ensure (N,) shape
    # TP, FN pour classe 1
    TP = torch.sum(y_true_soft * y_pred_prob)
    FN = torch.sum(y_true_soft * (1 - y_pred_prob))

    # TN, FP pour classe 0
    TN = torch.sum((1 - y_true_soft) * (1 - y_pred_prob))
    FP = torch.sum((1 - y_true_soft) * y_pred_prob)

    recall_pos = TP / (TP + FN + 1e-8)
    recall_neg = TN / (TN + FP + 1e-8)

    return 0.5 * (recall_pos + recall_neg)

def soft_f1(y_true_soft, y_pred_prob):
    TP = torch.sum(y_true_soft * y_pred_prob)
    FP = torch.sum((1 - y_true_soft) * y_pred_prob)
    FN = torch.sum(y_true_soft * (1 - y_pred_prob))

    return 2 * TP / (2 * TP + FP + FN + 1e-8)

def soft_f1_per_class(y_true_soft, y_pred_prob):
    f1_pos = soft_f1(y_true_soft, y_pred_prob)
    f1_neg = soft_f1(1 - y_true_soft, 1 - y_pred_prob)
    return [f1_neg, f1_pos]