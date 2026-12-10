from pathlib import Path
from collections import Counter

import numpy as np

from src.audio import discover_recordings, load_audio
from src.features import extract_mfcc, normalize_mfcc
from src.dtw import calculate_distance_matrix
from src.visualization import plot_distance_matrix
from src.classification import main as run_classification
from src.evaluation import main as run_evaluation
from src.experiments import main as run_experiments
from src.summary import main as run_summary


# Directory paths
DATA_DIR = Path("data")
RESULTS_DIR = Path("results")


# Display basic dataset information
def print_dataset_info(recordings):
    speakers = Counter(
        speaker for _, speaker, _ in recordings
    )

    formats = Counter(
        audio_format for _, _, audio_format in recordings
    )

    print("Dataset information:")
    print(f"Number of speakers: {len(speakers)}")
    print(f"Number of recordings: {len(recordings)}")

    print("\nRecordings per speaker:")

    for speaker, count in sorted(speakers.items()):
        print(f"{speaker}: {count}")

    print("\nAudio formats:")

    for audio_format, count in sorted(formats.items()):
        print(f"{audio_format}: {count}")


# Load recordings and extract normalized MFCC features
def process_recordings(recordings):
    features = []
    labels = []

    print("\nExtracting MFCC features...")

    for file_path, speaker, audio_format in recordings:
        signal, sr = load_audio(file_path)

        mfcc = extract_mfcc(signal, sr)
        mfcc = normalize_mfcc(mfcc)

        features.append(mfcc)
        labels.append(speaker)

    print(f"Successfully processed {len(features)} recordings.")

    return features, labels


# Display MFCC information
def print_mfcc_info(features, labels):
    print("\nMFCC information:")
    print(f"Number of feature matrices: {len(features)}")
    print(f"First MFCC matrix shape: {features[0].shape}")
    print(f"Number of labels: {len(labels)}")


# Display DTW distance matrix information
def print_dtw_info(distance_matrix):
    print("\nDTW information:")
    print(f"Distance matrix shape: {distance_matrix.shape}")
    print(f"Minimum distance: {distance_matrix.min():.4f}")
    print(f"Maximum distance: {distance_matrix.max():.4f}")

    print(
        f"Symmetric matrix: "
        f"{np.allclose(distance_matrix, distance_matrix.T)}"
    )

    print(
        f"Zero diagonal: "
        f"{np.allclose(np.diag(distance_matrix), 0)}"
    )


# Save DTW results and speaker labels
def save_dtw_results(distance_matrix, labels):
    np.save(
        RESULTS_DIR / "dtw_distance_matrix.npy",
        distance_matrix
    )

    np.save(
        RESULTS_DIR / "labels.npy",
        np.array(labels)
    )

    print("\nDTW results saved successfully.")


def main():
    print("=" * 60)
    print("DTW SPEAKER RECOGNITION")
    print("=" * 60)

    # Create results directory
    RESULTS_DIR.mkdir(exist_ok=True)

    # Discover audio recordings
    recordings = discover_recordings(DATA_DIR)

    # Display dataset information
    print_dataset_info(recordings)

    # Extract and normalize MFCC features
    features, labels = process_recordings(recordings)

    print_mfcc_info(features, labels)

    # Calculate pairwise DTW distances
    distance_matrix = calculate_distance_matrix(features)

    # Display DTW information
    print_dtw_info(distance_matrix)

    # Save distance matrix and labels
    save_dtw_results(distance_matrix, labels)

    # Perform speaker classification
    print("\n" + "=" * 60)
    print("SPEAKER CLASSIFICATION")
    print("=" * 60)

    run_classification()

    # Evaluate classification results
    print("\n" + "=" * 60)
    print("CLASSIFICATION EVALUATION")
    print("=" * 60)

    run_evaluation()

    # Perform additional experiments
    print("\n" + "=" * 60)
    print("ADDITIONAL EXPERIMENTS")
    print("=" * 60)

    run_experiments()

    # Visualize DTW distance matrix
    print("\n" + "=" * 60)
    print("RESULTS VISUALIZATION")
    print("=" * 60)

    plot_distance_matrix(
        distance_matrix,
        labels,
        RESULTS_DIR / "dtw_distance_matrix.png"
    )

    # Visualize classification summary
    run_summary()

    # Display completion message
    print("\n" + "=" * 60)
    print("ALL EXPERIMENTS COMPLETED SUCCESSFULLY")
    print(f"Results directory: {RESULTS_DIR.resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
