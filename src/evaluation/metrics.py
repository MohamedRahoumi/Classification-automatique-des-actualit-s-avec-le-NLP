import os
import json
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

def metrics(y_true, y_pred, labels, model_name, save_dir="results/reports"):

    os.makedirs(save_dir, exist_ok=True)

    class_ids = list(range(len(labels)))

    metrics_dict = {
        "model": model_name,

        "accuracy": accuracy_score(y_true, y_pred),

        "precision": precision_score(
            y_true, y_pred,
            average="weighted",
            zero_division=0
        ),

        "recall": recall_score(
            y_true, y_pred,
            average="weighted",
            zero_division=0
        ),

        "f1_score": f1_score(
            y_true, y_pred,
            average="weighted",
            zero_division=0
        ),

        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=class_ids,
            target_names=labels,
            zero_division=0
        ),

        "cm": confusion_matrix(
            y_true,
            y_pred,
            labels=class_ids
        ).tolist()
    }

    # Save JSON
    with open(f"{save_dir}/{model_name}_metrics.json", "w") as f:
        json.dump(metrics_dict, f, indent=4)

    # Save CSV
    summary = {
        key: metrics_dict[key]
        for key in ["model", "accuracy", "precision", "recall", "f1_score"]
    }

    csv_path = f"{save_dir}/models_comparison.csv"

    df = pd.DataFrame([summary])

    df.to_csv(
        csv_path,
        mode="a" if os.path.exists(csv_path) else "w",
        header=not os.path.exists(csv_path),
        index=False
    )

    print(f"\n===== {model_name} =====")
    print(metrics_dict["classification_report"])
    print("Confusion Matrix:\n", metrics_dict["cm"])

    return metrics_dict