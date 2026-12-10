import librosa
import numpy as np


# Calculate normalized DTW distance between two recordings
def calculate_dtw_distance(mfcc_1, mfcc_2):
    D, wp = librosa.sequence.dtw(
        X=mfcc_1,
        Y=mfcc_2,
        metric="euclidean"
    )

    dtw_distance = D[-1, -1]
    normalized_distance = dtw_distance / len(wp)

    return normalized_distance


# Calculate pairwise DTW distance matrix
def calculate_distance_matrix(features):
    n = len(features)

    distance_matrix = np.zeros((n, n))

    total_pairs = n * (n - 1) // 2
    completed_pairs = 0

    print("\nCalculating DTW distance matrix...")

    for i in range(n):
        for j in range(i + 1, n):
            distance = calculate_dtw_distance(
                features[i],
                features[j]
            )

            distance_matrix[i, j] = distance
            distance_matrix[j, i] = distance

            completed_pairs += 1

        progress = completed_pairs / total_pairs * 100

        print(
            f"\rProgress: {completed_pairs}/{total_pairs} "
            f"({progress:.1f}%)",
            end="",
            flush=True
        )

    print("\nDTW distance matrix completed.")

    return distance_matrix
