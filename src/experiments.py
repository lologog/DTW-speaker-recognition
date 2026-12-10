from pathlib import Path

import numpy as np

from sklearn.model_selection import (
    LeaveOneOut,
    cross_val_predict
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from src.audio import discover_recordings, load_audio

from src.features import (
    extract_mfcc,
    normalize_mfcc,
    extract_chroma,
    average_features
)

from src.classification import print_accuracy
from src.evaluation import evaluate_classification


# Experiment parameters
DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
K = 5


# Extract averaged MFCC and chroma feature vectors
def extract_average_features(recordings):
    mfcc_features = []
    chroma_features = []
    labels = []

    print("\nExtracting averaged features...")

    for file_path, speaker, audio_format in recordings:
        signal, sr = load_audio(file_path)

        # MFCC features
        mfcc = extract_mfcc(signal, sr)
        mfcc = normalize_mfcc(mfcc)

        mfcc_vector = average_features(mfcc)

        # Chroma features
        chroma = extract_chroma(signal, sr)

        chroma_vector = average_features(chroma)

        mfcc_features.append(mfcc_vector)
        chroma_features.append(chroma_vector)

        labels.append(speaker)

    return (
        np.array(mfcc_features),
        np.array(chroma_features),
        np.array(labels)
    )


# Perform kNN leave-one-out cross-validation
def classify_features(features, labels, k):
    classifier = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(
            n_neighbors=k,
            metric="euclidean",
            weights="uniform"
        )
    )

    predictions = cross_val_predict(
        classifier,
        features,
        labels,
        cv=LeaveOneOut()
    )

    return predictions


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    # Discover recordings
    recordings = discover_recordings(DATA_DIR)

    # Extract averaged feature vectors
    mfcc_features, chroma_features, labels = (
        extract_average_features(recordings)
    )

    print("\nFeature matrices:")
    print(f"Mean MFCC: {mfcc_features.shape}")
    print(f"Mean chroma: {chroma_features.shape}")

    # Save feature matrices
    np.save(
        RESULTS_DIR / "mean_mfcc_features.npy",
        mfcc_features
    )

    np.save(
        RESULTS_DIR / "mean_chroma_features.npy",
        chroma_features
    )

    # MFCC classification
    mfcc_predictions = classify_features(
        mfcc_features, labels, K
    )

    print_accuracy(
        labels,
        mfcc_predictions == labels,
        f"Mean MFCC kNN (k={K})"
    )

    evaluate_classification(
        labels,
        mfcc_predictions,
        f"MFCC_k{K}",
        RESULTS_DIR
    )

    # Chroma classification
    chroma_predictions = classify_features(
        chroma_features, labels, K
    )

    print_accuracy(
        labels,
        chroma_predictions == labels,
        f"Mean chroma kNN (k={K})"
    )

    evaluate_classification(
        labels,
        chroma_predictions,
        f"Chroma_k{K}",
        RESULTS_DIR
    )

    # Save predictions
    np.save(
        RESULTS_DIR / "predictions_mfcc.npy",
        mfcc_predictions
    )

    np.save(
        RESULTS_DIR / "predictions_chroma.npy",
        chroma_predictions
    )

    print("\nAdditional experiments completed.")


if __name__ == "__main__":
    main()
