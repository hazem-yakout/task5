import numpy as np
import matplotlib.pyplot as plt

from scipy.io import wavfile
from scipy import signal

from IPython.display import Audio, display


# ==========================================
# Settings
# ==========================================

INPUT_FILE = "input.wav"
OUTPUT_FILE = "cleaned_audio.wav"


# ==========================================
# Read audio
# ==========================================

sample_rate, audio = wavfile.read(INPUT_FILE)

print("Sample rate:", sample_rate)
print("Audio shape:", audio.shape)


# ==========================================
# Convert stereo -> mono
# ==========================================

if len(audio.shape) == 2:
    audio = audio.mean(axis=1)


# Convert to float
audio = audio.astype(np.float64)

# Normalize
audio = audio / np.max(np.abs(audio))


# ==========================================
# Analyze frequency spectrum
# ==========================================

n = len(audio)

frequencies = np.fft.rfftfreq(
    n,
    1 / sample_rate
)

spectrum = np.abs(
    np.fft.rfft(audio)
)

# Ignore DC
spectrum[0] = 0

# Find strongest frequencies
indices = np.argsort(spectrum)[-10:][::-1]

print("\nStrongest frequencies:")

for i in indices:
    print(
        f"{frequencies[i]:.2f} Hz"
    )


# ==========================================
# Plot spectrum
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(
    frequencies,
    spectrum
)

plt.xlim(0, 5000)

plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.title("Frequency Spectrum")

plt.grid()

plt.show()


# ==========================================
# Notch filter
# ==========================================

def notch_filter(
    data,
    fs,
    frequency,
    quality=30
):

    b, a = signal.iirnotch(
        frequency,
        quality,
        fs
    )

    return signal.filtfilt(
        b,
        a,
        data
    )


# ==========================================
# Find possible buzz frequencies
# ==========================================

filtered_audio = audio.copy()

# Find dominant low-frequency peaks
peaks, properties = signal.find_peaks(
    spectrum,
    prominence=np.max(spectrum) * 0.01
)

peak_frequencies = frequencies[peaks]

# Only consider frequencies where buzz
# is likely to exist
buzz_candidates = []

for f in peak_frequencies:

    if 20 <= f <= 1000:
        buzz_candidates.append(f)


# Sort according to magnitude
buzz_candidates = sorted(
    buzz_candidates,
    key=lambda x: spectrum[
        np.argmin(
            np.abs(frequencies - x)
        )
    ],
    reverse=True
)


print("\nPossible buzz frequencies:")

for f in buzz_candidates[:10]:
    print(f"{f:.2f} Hz")


# ==========================================
# Remove strongest buzz frequencies
# ==========================================

# We take the strongest candidate.
# You can manually change this if needed.

if len(buzz_candidates) > 0:

    main_buzz = buzz_candidates[0]

    print(
        f"\nRemoving buzz at "
        f"{main_buzz:.2f} Hz"
    )

    # Remove fundamental + harmonics
    for harmonic in range(1, 6):

        frequency = main_buzz * harmonic

        if frequency >= sample_rate / 2:
            break

        filtered_audio = notch_filter(
            filtered_audio,
            sample_rate,
            frequency,
            quality=35
        )


# ==========================================
# Speech band-pass filter
# ==========================================

low_cut = 80
high_cut = min(
    4000,
    sample_rate / 2 - 100
)

b, a = signal.butter(
    5,
    [low_cut, high_cut],
    btype="bandpass",
    fs=sample_rate
)

filtered_audio = signal.filtfilt(
    b,
    a,
    filtered_audio
)


# ==========================================
# Normalize
# ==========================================

filtered_audio = filtered_audio / (
    np.max(np.abs(filtered_audio)) + 1e-12
)

# Increase volume slightly
filtered_audio *= 0.95


# ==========================================
# Save cleaned audio
# ==========================================

wavfile.write(
    OUTPUT_FILE,
    sample_rate,
    np.int16(
        filtered_audio * 32767
    )
)

print(
    f"\nCleaned audio saved as: "
    f"{OUTPUT_FILE}"
)


# ==========================================
# Play cleaned audio
# ==========================================

display(
    Audio(
        OUTPUT_FILE
    )
)