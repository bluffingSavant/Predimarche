import torch
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, cohen_kappa_score

def ordinal_targets(y, num_classes=3):
    # y: (B,)
    # return: (B, K-1)
    B = y.size(0)
    targets = torch.zeros(B, num_classes - 1, device=y.device)
    for k in range(num_classes - 1):
        targets[:, k] = (y > k).float()
    return targets

def ordinal_prediction(logits):
    probs = torch.sigmoid(logits)
    y_pred = (probs > 0.5).sum(dim=1)
    return y_pred

def ordinal_class_probabilities(logits):
    probs = torch.sigmoid(logits)  # P(y > k)
    B, K_minus_1 = probs.shape
    K = K_minus_1 + 1

    probs_class = torch.zeros(B, K, device=logits.device)

    probs_class[:, 0] = 1.0 - probs[:, 0]
    for k in range(1, K-1):
        probs_class[:, k] = probs[:, k-1] - probs[:, k]

    probs_class[:, K-1] = probs[:, K-2]

    return probs_class

def ordinal_metrics(y_true, y_pred, epoch, hparams):
    """
    Compute metrics for ordinal classification.
    TODO: rework this function to handle metrics given in hparams?
    - should be more generic.
    """
    if epoch >hparams["switchCoral"]:
        y_pred = ordinal_prediction(y_pred)
    else:
        y_pred = y_pred.argmax(dim=-1).detach() if y_pred.ndim > 1 else y_pred.detach()
    y_pred = y_pred.cpu().numpy()
    y_true = y_true.cpu().numpy()

    metrics = {
        "mae": np.mean(np.abs(y_pred - y_true)),
        "acc_tol_1": np.mean(np.abs(y_pred - y_true) <= 1),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "qwk": cohen_kappa_score(y_true, y_pred, weights="quadratic")
    }
    return metrics