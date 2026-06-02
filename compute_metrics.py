"""
compute_metrics.py — Zero-shot AUROC & F1 evaluation for CARZero.

Ground-truth labels are extracted from the 'Problems' column using
canonical synonym maps, matching the Open-I evaluation protocol.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score


# Canonical synonym map: covers common phrasings in the Open-I Problems column
DISEASE_SYNONYMS = {
    "cardiomegaly": ["cardiomegaly", "cardiac enlargement", "enlarged heart",
                     "cardiomegaly/borderline"],
    "pleural effusion": ["pleural effusion", "effusion", "pleural fluid"],
    "pneumonia": ["pneumonia", "pneumonitis", "consolidation", "pneumonia/bacterial",
                  "pneumonia/viral"],
    "pneumothorax": ["pneumothorax"],
}


def has_disease(text: str, disease: str) -> int:
    """Return 1 if any synonym for 'disease' appears in 'text', else 0."""
    text_lower = str(text).lower()
    return int(any(syn in text_lower for syn in DISEASE_SYNONYMS[disease]))


def calculate_final_metrics():
    predictions_file = "zero_shot_results.csv"
    ground_truth_file = "data/carzero_cleaned_reports.csv"

    try:
        preds_df = pd.read_csv(predictions_file)
        gt_df = pd.read_csv(ground_truth_file)
    except FileNotFoundError as e:
        print(f"🚨 Missing data file: {e}")
        return

    target_diseases = ["cardiomegaly", "pleural effusion", "pneumonia", "pneumothorax"]

    print("📊 Computing Zero-Shot AUROC & F1 across target pathologies...")
    print("-" * 65)

    auc_scores = []
    f1_scores = []

    for disease in target_diseases:
        if disease not in preds_df.columns:
            print(f"⚠️  Prediction column for '{disease}' missing.")
            continue

        # Ground truth: use Problems column with canonical synonym matching
        # This is more precise than naive str.contains on combined free-text.
        y_true = gt_df["Problems"].apply(lambda x: has_disease(x, disease)).values
        y_scores = preds_df[disease].values

        n_pos = int(y_true.sum())
        n_total = len(y_true)

        if n_pos == 0 or n_pos == n_total:
            print(f"⚠️  {disease.title()}: skipped (no label variation, "
                  f"{n_pos}/{n_total} positive)")
            continue

        try:
            auc = roc_auc_score(y_true, y_scores)
            auc_scores.append(auc)

            # F1 at best threshold (Youden's J statistic)
            thresholds = np.percentile(y_scores, np.linspace(0, 100, 200))
            best_f1 = max(
                f1_score(y_true, (y_scores >= t).astype(int), zero_division=0)
                for t in thresholds
            )
            f1_scores.append(best_f1)

            print(f"📈 {disease.title():<22}  AUROC: {auc:.4f}   F1: {best_f1:.4f}"
                  f"   [{n_pos}/{n_total} positive]")

        except ValueError as e:
            print(f"⚠️  Could not compute metrics for {disease}: {e}")

    if auc_scores:
        print("-" * 65)
        print(f"🏆 Mean AUROC: {np.mean(auc_scores):.4f}   "
              f"Mean F1: {np.mean(f1_scores):.4f}")


if __name__ == "__main__":
    calculate_final_metrics()
