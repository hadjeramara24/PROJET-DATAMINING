"""Métriques d'évaluation."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, auc, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_curve)


def compute_metrics(y_true, y_pred) -> dict:
    """Précision, rappel et F1 en moyenne macro : chaque classe a le même poids."""
    options = {"average": "macro", "zero_division": 0}
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, **options),
        "Recall": recall_score(y_true, y_pred, **options),
        "F1-score": f1_score(y_true, y_pred, **options),
    }


def confusion(y_true, y_pred, classes):
    return confusion_matrix(y_true, y_pred, labels=classes)


def report_table(y_true, y_pred, classes) -> pd.DataFrame:
    report = classification_report(y_true, y_pred, labels=classes, output_dict=True, zero_division=0)
    rows = {name: report[name] for name in list(classes) + ["macro avg", "weighted avg"]}
    return pd.DataFrame(rows).T


def roc_data(y_true, proba, classes) -> list:
    """Courbes ROC. Binaire : 2e classe positive. Multi-classes : une classe contre les autres."""
    y_true = np.asarray(y_true)
    indexes = [1] if len(classes) == 2 else range(len(classes))
    curves = []
    for i in indexes:
        truth = y_true == classes[i]
        if truth.all() or not truth.any():
            continue  # ROC impossible si la classe est absente du test (ou seule présente)
        fpr, tpr, _ = roc_curve(truth, proba[:, i])
        curves.append({"classe": classes[i], "fpr": fpr, "tpr": tpr, "auc": auc(fpr, tpr)})
    return curves
