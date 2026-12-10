# DTW Speaker Recognition

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Librosa](https://img.shields.io/badge/Audio-Librosa-orange)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Validation](https://img.shields.io/badge/Validation-Leave--One--Out-64748b)

A Python project for **speaker recognition** using Mel-Frequency Cepstral Coefficients (MFCC), Dynamic Time Warping (DTW), chroma features and k-Nearest Neighbors (kNN).

The project compares sequence-based audio matching with classification based on fixed-length, time-averaged feature vectors. It evaluates each approach using leave-one-out cross-validation (LOOCV), per-speaker accuracy, confusion matrices and one-vs-rest classification metrics.

## Features

- Automatic discovery and validation of speaker-labelled WAV recordings.
- Audio loading at 8 kHz in mono, with FFmpeg fallback for the non-seekable-file decoding error.
- MFCC extraction, removal of the zeroth coefficient and frame-wise L2 normalization.
- Exact DTW with Euclidean local distance and warping-path length normalization.
- Strict nearest-neighbor evaluation and conventional kNN classification.
- Additional experiments using averaged MFCC and chroma features.
- Automatic generation of plots, NumPy arrays and CSV metrics.
- Modular implementation with a single entry point and independently runnable analysis stages.

## Analysis pipeline

```mermaid
flowchart TD
    A[PCM and GSM WAV recordings] --> B[Audio loading: 8 kHz mono]
    B --> C[MFCC extraction]
    C --> D[Remove C0 and normalize L2]
    D --> E[Pairwise DTW distances]
    E --> F[Strict evaluation and kNN]
    D --> G[Mean MFCC vectors]
    B --> H[Chroma extraction and averaging]
    G --> I[Standardization and kNN]
    H --> I
    F --> J[Leave-one-out evaluation]
    I --> J
    J --> K[Accuracy, confusion matrices and binary metrics]
    K --> L[Plots and result files]
```

## Getting started

### Prerequisites

- Python 3 (the development environment uses Python 3.13).
- FFmpeg available on `PATH`.
- A labelled dataset of WAV recordings arranged as described below.

On Debian or Ubuntu:

```bash
sudo apt install python3-venv ffmpeg
```

On macOS, with Homebrew:

```bash
brew install ffmpeg
```

On Windows, install FFmpeg from its [official download page](https://ffmpeg.org/download.html) and add it to `PATH`.

### Installation

Clone the repository and enter its directory (access is required if the repository is private):

```bash
git clone https://github.com/lologog/DTW-speaker-recognition.git
cd DTW-speaker-recognition
```

Create and activate a virtual environment on Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows (PowerShell):

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

Verify that FFmpeg is available:

```bash
ffmpeg -version
```

### Prepare your own dataset

Place your recordings in `data/`, with one directory per speaker and two subdirectories named `PCM` and `GSM`:

```text
data/
├── Speaker_A/
│   ├── PCM/      # 10 WAV files
│   └── GSM/      # 10 WAV files
├── Speaker_B/
│   ├── PCM/      # 10 WAV files
│   └── GSM/      # 10 WAV files
└── ...
```

The current dataset validator expects exactly **10 WAV files in each format directory**, i.e. 20 per speaker. Speaker directory names become class labels. The number of speakers is not hard-coded; use at least two speakers for a meaningful recognition experiment. The `PCM` and `GSM` folder names indicate the dataset's recording groups, not necessarily the codec stored in each WAV header.

Use recordings you have permission to process and share. Do not publish other people's recordings or derived speaker-specific data without appropriate authorization.

### Run the complete experiment

From the repository root, with the virtual environment active:

```bash
python main.py
```

The program extracts features, computes the DTW distance matrix, performs classification, evaluates the predictions and saves the results to `results/`. Existing output files with the same names are overwritten. Plot windows open sequentially; close them to finish the run.

### Run individual stages

Once the DTW distance matrix and labels have been generated, the following modules can be run independently:

| Command | Purpose |
| --- | --- |
| `python -m src.visualization` | Plot the saved DTW distance matrix |
| `python -m src.classification` | Perform strict and conventional kNN evaluation |
| `python -m src.evaluation` | Generate DTW confusion matrices and binary metrics |
| `python -m src.experiments` | Extract averaged features and evaluate MFCC/chroma classifiers |
| `python -m src.summary` | Generate the final method comparison from saved predictions |

Run classification before evaluation, and both classification and the additional experiments before summary. Recompute the full pipeline when the dataset or feature parameters change so that stored labels and results remain consistent.

## Methodology

### Analysis parameters

| Parameter | MFCC | Chroma |
| --- | ---: | ---: |
| Sampling rate | 8,000 Hz | 8,000 Hz |
| Channels | Mono | Mono |
| FFT size / window length | 256 samples | 1,024 samples |
| Hop length | 128 samples | 128 samples |
| Frame duration | 32 ms | 128 ms |
| Frame overlap | 16 ms (50%) | 112 ms (87.5%) |
| FFT bin spacing | 31.25 Hz | 7.8125 Hz |
| Window function | Hann | Hann |
| Mel filters | 40 | — |
| Retained features | 12 (C1–C12) | 12 pitch classes |
| Frame normalization | L2 | L2 |

### MFCC feature extraction

MFCCs describe the spectral envelope of speech. The program extracts 13 coefficients and discards C0, retaining 12 coefficients per frame. Each nonzero frame vector is then normalized to unit Euclidean norm:

$$\widehat{\mathbf{x}}_t = \frac{\mathbf{x}_t}{\lVert\mathbf{x}_t\rVert_2}$$

The DCT normalization used internally by Librosa is distinct from this explicit feature-vector normalization.

### Dynamic Time Warping

DTW aligns feature sequences with different durations by finding a path of minimum accumulated cost. The local distance between two 12-dimensional MFCC vectors is Euclidean:

$$d(i,j)=\sqrt{\sum_{c=1}^{12}(x_{c,i}-y_{c,j})^2}$$

The resulting cost is normalized by the number of points in the optimal warping path $W$:

$$D_{\mathrm{norm}}=\frac{D_{\mathrm{DTW}}}{|W|}$$

For $N$ recordings, the implementation computes $N(N-1)/2$ unordered pairs and mirrors the results into a symmetric $N\times N$ distance matrix with a zero diagonal. This normalization reports the mean local cost along the minimum-total-cost path.

### Speaker classification

Each recording is held out once, with all remaining recordings acting as references. The test recording itself is excluded from neighbor selection.

| Method | Decision or evaluation rule |
| --- | --- |
| Strict DTW (k=19) | All 19 nearest neighbors must have the true speaker label |
| DTW + kNN (k=19) | Most frequent speaker label among the 19 nearest neighbors |
| DTW + kNN (k=5) | Most frequent speaker label among the 5 nearest neighbors |
| Mean MFCC + kNN (k=5) | Euclidean kNN on standardized, time-averaged MFCC vectors |
| Mean Chroma + kNN (k=5) | Euclidean kNN on standardized, time-averaged chroma vectors |

The strict criterion measures neighborhood purity rather than conventional predicted-class accuracy. Multiclass confusion matrices are generated for the conventional classifiers, which output a predicted speaker label.

For the averaged-feature experiments, each recording is represented by a 12-dimensional vector, obtained by averaging each coefficient over time. A `StandardScaler` is fitted within each training fold using a scikit-learn pipeline, avoiding leakage from fitting the scaler on the test sample.

## Example experiment

The following results come from one development experiment with 10 speakers and 200 recordings (100 PCM-group and 100 GSM-group recordings). The dataset is balanced, with 20 recordings per speaker, yielding 19,900 pairwise DTW comparisons and 200 leave-one-out iterations. Results will vary with the dataset.

| Method | Correct / total | Result |
| --- | ---: | ---: |
| Strict DTW (k=19) | 159 / 200 | 79.50% |
| DTW + kNN (k=19) | 200 / 200 | 100.00% |
| DTW + kNN (k=5) | 200 / 200 | 100.00% |
| Mean MFCC + kNN (k=5) | 200 / 200 | 100.00% |
| Mean Chroma + kNN (k=5) | 174 / 200 | 87.00% |

### Method comparison

![Comparison of recognition results](results/accuracy_comparison.png)

The strict score should be interpreted separately because it requires every neighbor to belong to the correct class. In this experiment, averaged MFCC matched conventional DTW-based kNN accuracy, while averaged chroma features achieved lower accuracy.

### Normalized DTW distance matrix

![Normalized DTW distance matrix](results/dtw_distance_matrix.png)

Darker diagonal blocks indicate smaller distances among recordings grouped by speaker. Smaller distances suggest greater acoustic similarity under the selected feature representation and metric.

### Confusion matrices

Rows represent true speakers; columns represent predicted speakers.

| DTW + kNN (k=19) | DTW + kNN (k=5) |
| --- | --- |
| ![DTW k19 confusion matrix](results/confusion_matrix_DTW_k19.png) | ![DTW k5 confusion matrix](results/confusion_matrix_DTW_k5.png) |

| Mean MFCC + kNN (k=5) | Mean Chroma + kNN (k=5) |
| --- | --- |
| ![Mean MFCC confusion matrix](results/confusion_matrix_MFCC_k5.png) | ![Mean chroma confusion matrix](results/confusion_matrix_Chroma_k5.png) |

### Evaluation metrics

For each speaker, the multiclass confusion matrix is converted into one-vs-rest counts:

| Metric | Meaning |
| --- | --- |
| TP | Recordings correctly assigned to the selected speaker |
| FN | Recordings of the selected speaker assigned to another speaker |
| TN | Recordings of other speakers correctly assigned outside the selected class |
| FP | Recordings of other speakers incorrectly assigned to the selected class |

The program prints per-speaker and overall results and exports binary metrics to CSV.

## Project structure

```text
DTW-speaker-recognition/
├── data/                       # Local speaker-labelled recordings
├── results/                    # Generated PNG, CSV and NPY outputs
├── src/
│   ├── __init__.py
│   ├── audio.py                # Audio discovery, validation and decoding
│   ├── features.py             # MFCC, chroma and feature normalization
│   ├── dtw.py                  # Pairwise DTW distances
│   ├── classification.py       # Strict evaluation and kNN
│   ├── evaluation.py           # Confusion matrices and binary metrics
│   ├── experiments.py          # Averaged-feature experiments
│   ├── visualization.py        # DTW matrix heatmap
│   └── summary.py              # Method comparison
├── main.py                     # Complete experiment pipeline
├── requirements.txt            # Python dependencies
├── .gitignore
└── README.md
```

## Generated outputs

| File or pattern (in `results/`) | Description |
| --- | --- |
| `dtw_distance_matrix.npy` | Normalized pairwise distances |
| `labels.npy` | Speaker labels in dataset order |
| `strict_results.npy` | Strict evaluation success flags |
| `predictions_k19.npy`, `predictions_k5.npy` | DTW-based kNN predictions |
| `mean_mfcc_features.npy`, `mean_chroma_features.npy` | Averaged feature matrices |
| `predictions_mfcc.npy`, `predictions_chroma.npy` | Averaged-feature predictions |
| `confusion_matrix_*.npy`, `confusion_matrix_*.png` | Confusion matrices and plots |
| `binary_metrics_*.csv` | Per-speaker TP, FN, TN and FP |
| `dtw_distance_matrix.png` | Pairwise distance heatmap |
| `accuracy_comparison.png` | Comparison of all evaluated methods |

## Limitations

- **Paired recordings:** if PCM and GSM files are versions of the same original utterance, ordinary leave-one-recording-out evaluation can leave a near-duplicate in the reference set. This may inflate accuracy. A stronger follow-up would hold out both versions together using group-based validation.
- **Generalization:** the example scores describe this particular dataset and protocol, not performance on unseen speakers or independent recording sessions. This is closed-set identification, not an open-set or production-grade voice authentication system.
- **Computational cost:** pairwise exact DTW requires a quadratic number of comparisons in the dataset size and quadratic time in the lengths of two feature sequences (for comparable lengths).
- **Dataset assumptions:** the current validator expects 10 files per format per speaker; the strict k=19 criterion relies on that balance.
- **Feature averaging:** mean feature vectors discard the temporal ordering of speech frames.

## Technologies and references

- [Python](https://docs.python.org/3/) — implementation and orchestration.
- [Librosa](https://librosa.org/doc/latest/index.html) — audio loading, MFCC, chroma and DTW.
- [NumPy](https://numpy.org/doc/) and [SciPy](https://docs.scipy.org/doc/scipy/) — numerical computation.
- [scikit-learn](https://scikit-learn.org/stable/) — kNN, validation, scaling and evaluation.
- [Matplotlib](https://matplotlib.org/stable/) — visualizations.
- [FFmpeg](https://ffmpeg.org/documentation.html) — fallback audio decoding.

---

Developed as an academic project in multimedia and biometric technologies, with a reproducible experimental pipeline for exploring speaker recognition.