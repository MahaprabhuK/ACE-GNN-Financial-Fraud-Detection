"""
Evaluation Module for ACE-GNN Financial Fraud Detection

This module calculates the performance metrics of the trained
Graph Neural Network (GNN) model.
"""
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import RocCurveDisplay
from sklearn.metrics import PrecisionRecallDisplay

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


def evaluate_model(y_true, y_pred, y_prob=None):
    """
    Evaluate the model predictions.

    Parameters
    ----------
    y_true : list or array
        Actual class labels.

    y_pred : list or array
        Predicted class labels.

    y_prob : list or array, optional
        Prediction probabilities for the positive class.
        Required only for ROC-AUC.

    Returns
    -------
    dict
        Dictionary containing evaluation metrics.
    """

    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1 Score": f1_score(y_true, y_pred),
        "Confusion Matrix": confusion_matrix(y_true, y_pred),
    }

    if y_prob is not None:
        metrics["ROC-AUC"] = roc_auc_score(y_true, y_prob)

    return metrics

def plot_confusion_matrix(y_true, y_pred):
    """
    Plot and save the confusion matrix.
    """

    try:
        project_root = Path(__file__).resolve().parents[2]
        output_dir = project_root / "results" / "figures"
        output_dir.mkdir(parents=True, exist_ok=True)

        cm = confusion_matrix(y_true, y_pred)

        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(cmap="Blues")

        plt.title("Confusion Matrix")

        save_path = output_dir / "confusion_matrix.png"
        plt.savefig(save_path, dpi=300)

        plt.close()

        print(f"\n✅ Confusion matrix saved successfully!")
        print(f"Location: {save_path}")

    except Exception as e:
        print("\n❌ Error while saving confusion matrix:")
        print(e)

def plot_roc_curve(y_true, y_prob):
    """
    Plot and save the ROC Curve.
    """

    project_root = Path(__file__).resolve().parents[2]
    output_dir = project_root / "results" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    RocCurveDisplay.from_predictions(y_true, y_prob)

    plt.title("ROC Curve")

    save_path = output_dir / "roc_curve.png"
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"ROC curve saved to: {save_path}")

def plot_precision_recall_curve(y_true, y_prob):
    """
    Plot and save the Precision-Recall Curve.
    """

    project_root = Path(__file__).resolve().parents[2]
    output_dir = project_root / "results" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    PrecisionRecallDisplay.from_predictions(y_true, y_prob)

    plt.title("Precision-Recall Curve")

    save_path = output_dir / "precision_recall_curve.png"
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Precision-Recall curve saved to: {save_path}")

def save_metrics(metrics):
    """
    Save evaluation metrics to a CSV file.
    """

    project_root = Path(__file__).resolve().parents[2]
    output_dir = project_root / "results" / "metrics"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    for key, value in metrics.items():

        if key == "Confusion Matrix":
            value = value.tolist()

        rows.append({
            "Metric": key,
            "Value": str(value)
        })

    import pandas as pd

    df = pd.DataFrame(rows)

    save_path = output_dir / "evaluation_metrics.csv"

    df.to_csv(save_path, index=False)

    print(f"Metrics saved to: {save_path}")

if __name__ == "__main__":

    # Example data (for testing only)
    y_true = [1, 0, 1, 0, 1, 0, 1, 1]
    y_pred = [1, 0, 0, 0, 1, 0, 1, 1]
    y_prob = [0.95, 0.20, 0.40, 0.10, 0.88, 0.12, 0.97, 0.91]

    results = evaluate_model(y_true, y_pred, y_prob)

    print("=" * 50)
    print("MODEL EVALUATION RESULTS")
    print("=" * 50)

    for key, value in results.items():
        print(f"{key}:")
        print(value)
        print()

    plot_confusion_matrix(y_true, y_pred)
    plot_roc_curve(y_true, y_prob)
    plot_precision_recall_curve(y_true, y_prob)
    save_metrics(results)
