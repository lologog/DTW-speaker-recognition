from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# Visualize and save the DTW distance matrix
def plot_distance_matrix(distance_matrix, labels, output_path):
    labels = np.asarray(labels)

    speakers = np.unique(labels)

    positions = [
        np.where(labels == speaker)[0].mean()
        for speaker in speakers
    ]

    fig, ax = plt.subplots(figsize=(12, 10))

    image = ax.imshow(
        distance_matrix,
        cmap="viridis",
        interpolation="nearest",
        vmin=0
    )

    ax.set_xticks(positions)
    ax.set_yticks(positions)

    ax.set_xticklabels(speakers, rotation=45)
    ax.set_yticklabels(speakers)

    # Separate speaker groups
    boundaries = np.where(labels[1:] != labels[:-1])[0]

    for boundary in boundaries:
        ax.axhline(
            boundary + 0.5,
            color="white",
            linewidth=0.5,
            alpha=0.6
        )

        ax.axvline(
            boundary + 0.5,
            color="white",
            linewidth=0.5,
            alpha=0.6
        )

    ax.set_title("Normalized DTW Distance Matrix")
    ax.set_xlabel("Speaker")
    ax.set_ylabel("Speaker")

    fig.colorbar(
        image,
        ax=ax,
        label="Normalized DTW distance"
    )

    fig.tight_layout()

    fig.savefig(output_path, dpi=300)

    plt.show()


if __name__ == "__main__":
    results_dir = Path("results")

    distance_matrix = np.load(
        results_dir / "dtw_distance_matrix.npy"
    )

    labels = np.load(
        results_dir / "labels.npy"
    )

    plot_distance_matrix(
        distance_matrix,
        labels,
        results_dir / "dtw_distance_matrix.png"
    )
