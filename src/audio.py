from pathlib import Path

import librosa
import numpy as np
import subprocess


SAMPLE_RATE = 8000
RECORDINGS_PER_FORMAT = 10
AUDIO_FORMATS = ("PCM", "GSM")


# Discover audio recordings and assign speaker labels
def discover_recordings(data_dir):
    data_dir = Path(data_dir)
    recordings = []

    for speaker_dir in sorted(data_dir.iterdir()):
        if not speaker_dir.is_dir():
            continue

        speaker = speaker_dir.name

        for audio_format in AUDIO_FORMATS:
            audio_dir = speaker_dir / audio_format

            files = sorted(audio_dir.glob("*.wav"))

            if len(files) != RECORDINGS_PER_FORMAT:
                raise ValueError(
                    f"{speaker}/{audio_format}: "
                    f"expected {RECORDINGS_PER_FORMAT} recordings, "
                    f"found {len(files)}"
                )

            for file_path in files:
                recordings.append(
                    (file_path, speaker, audio_format)
                )

    if not recordings:
        raise ValueError("No audio recordings found")

    return recordings


# Decode audio using FFmpeg
def load_audio_ffmpeg(file_path):
    result = subprocess.run(
        [
            "ffmpeg",
            "-v", "error",
            "-i", str(file_path),
            "-ac", "1",
            "-ar", str(SAMPLE_RATE),
            "-acodec", "pcm_f32le",
            "-f", "f32le",
            "pipe:1"
        ],
        capture_output=True,
        check=True
    )

    signal = np.frombuffer(
        result.stdout,
        dtype="<f4"
    )

    return signal, SAMPLE_RATE


# Load an audio recording as a mono signal
def load_audio(file_path):
    try:
        signal, sr = librosa.load(
            file_path,
            sr=SAMPLE_RATE,
            mono=True
        )

    except ValueError as error:
        if "non-seekable" not in str(error):
            raise

        print(f"Using FFmpeg fallback: {file_path}")
        signal, sr = load_audio_ffmpeg(file_path)

    if signal.size == 0 or not np.isfinite(signal).all():
        raise ValueError(f"Invalid audio signal: {file_path}")

    return signal, sr

