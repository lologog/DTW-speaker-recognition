from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay
)


# Calculate binary classification metrics for each speaker
def calculate_binary_metrics(matrix, speakers):
    metrics = []

    for index, speaker in enumerate(speakers):
        tp = int(matrix[index, index])
        fn = int(matrix[index, :].sum() - tp)
        fp = int(matrix[:, index].sum() - tp)
        tn = int(matrix.sum() - tp - fn - fp)

        metrics.append((speaker, tp, fn, tn, fp))

    return metrics


# Display binary classification metrics
def print_binary_metrics(metrics):
    print("\nBinary classification metrics:")
    print("-" * 45)

    print(
        f"{'Speaker':<10}"
        f"{'TP':>8}"
        f"{'FN':>8}"
        f"{'TN':>8}"
        f"{'FP':>8}"
    )

    for speaker, tp, fn, tn, fp in metrics:
        print(
            f"{speaker:<10}"
            f"{tp:>8}"
            f"{fn:>8}"
            f"{tn:>8}"
            f"{fp:>8}"
        )


# Save binary metrics to a CSV file
def save_binary_metrics(metrics, output_path):
    with open(output_path, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow(
            ["Speaker", "TP", "FN", "TN", "FP"]
        )

        writer.writerows(metrics)


# Visualize and save the confusion matrix
def plot_confusion_matrix(
    matrix, speakers, title, output_path
):
    fig, ax = plt.subplots(figsize=(10, 8))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=speakers
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d"
    )

    ax.set_title(title)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)

    plt.close(fig)


# Evaluate classification predictions
def evaluate_classification(
    labels, predictions, name, results_dir
):
    speakers = np.unique(labels)

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=speakers
    )

    accuracy = np.mean(labels == predictions) * 100

    print(f"\nEvaluation: {name}")
    print(f"Overall accuracy: {accuracy:.2f}%")

    print("\nConfusion matrix:")
    print(matrix)

    metrics = calculate_binary_metrics(
        matrix, speakers
    )

    print_binary_metrics(metrics)

    save_binary_metrics(
        metrics,
        results_dir / f"binary_metrics_{name}.csv"
    )

    plot_confusion_matrix(
        matrix,
        speakers,
        f"Confusion Matrix - {name}",
        results_dir / f"confusion_matrix_{name}.png"
    )

    np.save(
        results_dir / f"confusion_matrix_{name}.npy",
        matrix
    )


def main():
    results_dir = Path("results")

    labels = np.load(
        results_dir / "labels.npy"
    )

    predictions_k19 = np.load(
        results_dir / "predictions_k19.npy"
    )

    predictions_k5 = np.load(
        results_dir / "predictions_k5.npy"
    )

    evaluate_classification(
        labels,
        predictions_k19,
        "DTW_k19",
        results_dir
    )

    evaluate_classification(
        labels,
        predictions_k5,
        "DTW_k5",
        results_dir
    )

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
