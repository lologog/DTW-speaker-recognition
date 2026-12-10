from pathlib import Path
from collections import Counter

import numpy as np


# Find the nearest neighbors excluding the test recording
def find_nearest_neighbors(distance_matrix, index, k):
    distances = distance_matrix[index].copy()

    distances[index] = np.inf

    return np.argsort(distances, kind="stable")[:k]


# Perform strict leave-one-out classification
def classify_strict(distance_matrix, labels, k=19):
    results = []

    for index in range(len(labels)):
        neighbors = find_nearest_neighbors(
            distance_matrix, index, k
        )

        neighbor_labels = labels[neighbors]

        correct = np.all(
            neighbor_labels == labels[index]
        )

        results.append(correct)

    return np.array(results)


# Perform kNN leave-one-out classification
def classify_knn(distance_matrix, labels, k):
    predictions = []

    for index in range(len(labels)):
        neighbors = find_nearest_neighbors(
            distance_matrix, index, k
        )

        neighbor_labels = labels[neighbors]

        votes = Counter(neighbor_labels)

        predicted_speaker = votes.most_common(1)[0][0]

        predictions.append(predicted_speaker)

    return np.array(predictions)


# Display classification accuracy for each speaker
def print_accuracy(labels, correct, title):
    print(f"\n{title}")
    print("-" * 40)

    for speaker in np.unique(labels):
        mask = labels == speaker

        speaker_correct = np.sum(correct[mask])
        total = np.sum(mask)

        accuracy = np.mean(correct[mask]) * 100

        print(
            f"{speaker}: {speaker_correct}/{total} "
            f"({accuracy:.2f}%)"
        )

    overall_accuracy = np.mean(correct) * 100

    print("-" * 40)
    print(f"Overall accuracy: {overall_accuracy:.2f}%")


def main():
    results_dir = Path("results")

    distance_matrix = np.load(
        results_dir / "dtw_distance_matrix.npy"
    )

    labels = np.load(
        results_dir / "labels.npy"
    )

    # Strict classification
    strict_results = classify_strict(
        distance_matrix, labels, k=19
    )

    print_accuracy(
        labels,
        strict_results,
        "Strict DTW classification (k=19)"
    )

    # Standard kNN classification
    predictions_k19 = classify_knn(
        distance_matrix, labels, k=19
    )

    print_accuracy(
        labels,
        predictions_k19 == labels,
        "kNN classification (k=19)"
    )

    predictions_k5 = classify_knn(
        distance_matrix, labels, k=5
    )

    print_accuracy(
        labels,
        predictions_k5 == labels,
        "kNN classification (k=5)"
    )

    # Save classification results
    np.save(
        results_dir / "strict_results.npy",
        strict_results
    )

    np.save(
        results_dir / "predictions_k19.npy",
        predictions_k19
    )

    np.save(
        results_dir / "predictions_k5.npy",
        predictions_k5
    )

    print("\nClassification results saved successfully.")


if __name__ == "__main__":
    main()
