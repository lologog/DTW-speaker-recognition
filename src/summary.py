from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


RESULTS_DIR = Path("results")


# Calculate classification accuracy
def calculate_accuracy(labels, predictions):
    return np.mean(labels == predictions) * 100


# Visualize classification results
def plot_accuracy_comparison(methods, accuracies):
    fig, ax = plt.subplots(figsize=(12, 6))

    bars = ax.barh(
        methods,
        accuracies,
        color=[
            "steelblue",
            "seagreen",
            "seagreen",
            "seagreen",
            "steelblue"
        ]
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=5
    )

    ax.set_xlim(0, 115)
    ax.set_xlabel("Accuracy [%]")
    ax.set_title("Speaker Recognition - Method Comparison")
    ax.invert_yaxis()

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.3
    )

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "accuracy_comparison.png",
        dpi=300
    )

    plt.show()


def main():
    labels = np.load(
        RESULTS_DIR / "labels.npy"
    )

    strict_results = np.load(
        RESULTS_DIR / "strict_results.npy"
    )

    predictions_k19 = np.load(
        RESULTS_DIR / "predictions_k19.npy"
    )

    predictions_k5 = np.load(
        RESULTS_DIR / "predictions_k5.npy"
    )

    predictions_mfcc = np.load(
        RESULTS_DIR / "predictions_mfcc.npy"
    )

    predictions_chroma = np.load(
        RESULTS_DIR / "predictions_chroma.npy"
    )

    methods = [
        "Strict DTW (k=19)",
        "DTW + kNN (k=19)",
        "DTW + kNN (k=5)",
        "Mean MFCC + kNN (k=5)",
        "Mean Chroma + kNN (k=5)"
    ]

    accuracies = [
        np.mean(strict_results) * 100,
        calculate_accuracy(labels, predictions_k19),
        calculate_accuracy(labels, predictions_k5),
        calculate_accuracy(labels, predictions_mfcc),
        calculate_accuracy(labels, predictions_chroma)
    ]

    print("Classification summary:")

    for method, accuracy in zip(methods, accuracies):
        print(f"{method}: {accuracy:.2f}%")

    plot_accuracy_comparison(methods, accuracies)


if __name__ == "__main__":
    main()
