from pathlib import Path
from collections import Counter

from src.audio import discover_recordings, load_audio


DATA_DIR = Path("data")


def main():
    # Discover audio recordings
    recordings = discover_recordings(DATA_DIR)

    # Count recordings and speakers
    speakers = Counter(
        speaker for _, speaker, _ in recordings
    )

    formats = Counter(
        audio_format for _, _, audio_format in recordings
    )

    # Display dataset information
    print("Dataset information:")
    print(f"Number of speakers: {len(speakers)}")
    print(f"Number of recordings: {len(recordings)}")

    print("\nRecordings per speaker:")

    for speaker, count in sorted(speakers.items()):
        print(f"{speaker}: {count}")

    print("\nAudio formats:")

    for audio_format, count in sorted(formats.items()):
        print(f"{audio_format}: {count}")

    # Verify that all recordings can be loaded
    print("\nLoading audio recordings...")

    for file_path, speaker, audio_format in recordings:
        signal, sr = load_audio(file_path)

    print(f"Successfully loaded {len(recordings)} recordings.")


if __name__ == "__main__":
    main()
