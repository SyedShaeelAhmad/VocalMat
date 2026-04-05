import os
import librosa
import numpy as np
import matplotlib.pyplot as plt


def generate_highres_segment(audio_path, output_path, start_time=290.0, duration=0.2):
    """
    Generate a high-resolution spectrogram for a selected audio segment.

    Parameters
    ----------
    audio_path : str
        Path to the input .wav audio file.

    output_path : str
        Path where the spectrogram image will be saved.

    start_time : float, optional
        Start time (in seconds) of the segment to extract. Default is 290.0.

    duration : float, optional
        Duration (in seconds) of the segment. Default is 0.2.

    Notes
    -----
    - Uses Short-Time Fourier Transform (STFT) for time-frequency analysis.
    - Applies contrast normalization and gamma correction for improved visibility.
    - Restricts frequency range to ultrasonic band (50–125 kHz), relevant for mouse vocalizations.
    """

    # Load audio file (preserve original sampling rate)
    y, sr = librosa.load(audio_path, sr=None)

    # Convert time range to sample indices
    start_sample = int(start_time * sr)
    end_sample = int((start_time + duration) * sr)
    segment = y[start_sample:end_sample]

    # STFT parameters for higher frequency resolution
    n_fft = 4096
    hop_length = 256

    # Compute magnitude spectrogram and convert to decibel scale
    D = np.abs(librosa.stft(segment, n_fft=n_fft, hop_length=hop_length))
    D_db = librosa.amplitude_to_db(D, ref=np.max)

    # Apply contrast normalization (suppress low-intensity noise)
    D_db = np.clip(D_db, -60, 0)
    D_db = (D_db + 60) / 60

    # Apply gamma correction to enhance signal visibility
    D_db = D_db ** 0.8

    # Compute frequency bins
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    # Filter to ultrasonic frequency range (50 kHz – 125 kHz)
    fmin = 50000
    fmax = 125000
    freq_mask = (freqs >= fmin) & (freqs <= fmax)

    D_db = D_db[freq_mask, :]
    freqs = freqs[freq_mask]

    # Generate corresponding time axis
    times = librosa.frames_to_time(
        np.arange(D_db.shape[1]), sr=sr, hop_length=hop_length
    )

    # Create high-resolution figure
    plt.figure(figsize=(23.34, 17.5))

    plt.imshow(
        D_db,
        aspect='auto',
        origin='lower',
        cmap='gray',
        vmin=0,
        vmax=1,
        interpolation='nearest'
    )

    # Label axes
    plt.xlabel("Time (s)", fontsize=20)
    plt.ylabel("Frequency (Hz)", fontsize=20)

    # Use scientific notation for frequency axis
    plt.ticklabel_format(axis='y', style='sci', scilimits=(4, 4))

    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)

    plt.tight_layout()

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Save figure
    plt.savefig(output_path, dpi=100)
    plt.close()


if __name__ == "__main__":
    audio_file = "audios/audio_example.wav"
    output_file = ".dataset/highres_spectrogram.png"

    generate_highres_segment(audio_file, output_file)