import librosa
import numpy as np


# Analysis parameters
N_MFCC = 13
N_MELS = 40
N_FFT = 256
HOP_LENGTH = 128
WINDOW = "hann"


# Extract MFCC features without the zero coefficient
def extract_mfcc(signal, sr):
    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sr,
        n_mfcc=N_MFCC,
        n_mels=N_MELS,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        window=WINDOW
    )

    return mfcc[1:, :]


# Normalize MFCC feature vectors
def normalize_mfcc(mfcc):
    return librosa.util.normalize(
        mfcc,
        norm=2,
        axis=0
    )

# Calculate mean feature vector across all frames
def average_features(features):
    return np.mean(features, axis=1)


# Extract chromagram features
def extract_chroma(signal, sr):
    return librosa.feature.chroma_stft(
        y=signal,
        sr=sr,
        n_fft=1024,
        hop_length=HOP_LENGTH,
        n_chroma=12,
        window=WINDOW,
        norm=2
    )
