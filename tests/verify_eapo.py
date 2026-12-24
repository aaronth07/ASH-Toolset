"""Verify a loaded ASH export through an explicitly selected WASAPI cable.

This utility never edits Equalizer APO settings. Only use a dedicated virtual
cable with no physical monitoring or other audio clients.
"""
import argparse
from pathlib import Path
import time

import numpy as np
from scipy.signal import correlate, fftconvolve
import sounddevice as sd
import soundfile as sf


def capture(playback, recording, stimulus, rate):
    blocks = []
    errors = []

    def collect(data, frames, timing, status):
        if status:
            errors.append(str(status))
        blocks.append(data.copy())

    with sd.InputStream(device=recording, channels=stimulus.shape[1], samplerate=rate,
                        dtype="float32", latency=0.1, callback=collect):
        time.sleep(0.2)
        sd.play(stimulus, rate, device=playback, latency=0.1, blocking=True)
        time.sleep(0.3)
    if errors or not blocks:
        raise RuntimeError(f"Capture failed or dropped samples: {errors}")
    return np.concatenate(blocks)


def verify(folder, playback, recording):
    bank, rate = sf.read(folder / "BRIR.wav", dtype="float64")
    count = bank.shape[1] // 2
    output = sd.query_devices(playback, "output")
    source = sd.query_devices(recording, "input")
    width = output["max_output_channels"]
    for device in (output, source):
        if sd.query_hostapis(device["hostapi"])["name"] != "Windows WASAPI":
            raise ValueError("Select Windows WASAPI device indices.")
        if device["default_samplerate"] != rate:
            raise ValueError("The export and both devices must have the same sample rate.")
    if not max(2, count) <= width <= 32 or source["max_input_channels"] != width:
        raise ValueError("Use matching cable widths with enough channels for the export.")

    # Independently excite every physical slot, including any unused slots.
    # Finish with overlapping inputs to check summation and filter tails.
    stride = len(bank) + 2048
    mix_frames = rate // 4
    start = rate // 2
    mix_start = start + width * stride
    end = mix_start + mix_frames + len(bank) - 1
    x = np.zeros((end + start, width), dtype=np.float32)
    indices = np.arange(width)
    x[start + indices * stride, indices] = 0.125
    mix = np.random.default_rng(42).uniform(-0.006, 0.006, (mix_frames, width)).astype("f")
    x[mix_start:mix_start + mix_frames] = mix
    y = capture(playback, recording, x, rate)
    expected = np.zeros((end - start, 2))
    for i in range(count):
        pair = bank[:, 2*i:2*i+2]
        expected[i*stride:i*stride+len(bank)] = 0.125 * pair
        expected[width*stride:] += fftconvolve(mix[:, i:i+1], pair, axes=0)
    expected /= np.sqrt(count)

    # Fit one transport delay and one scalar for the whole cable. Never align
    # individual ears or channels, which could conceal a routing or timing bug.
    lag = correlate(y[:, 0], expected[:, 0], mode="valid", method="fft").argmax()
    observed = y[lag:lag+len(expected), :2]
    gain = np.sum(observed * expected) / np.sum(expected ** 2)
    if not 0.01 < gain < 2:
        raise AssertionError(f"Unexpected cable gain {gain:g}")
    error = np.abs(observed - gain * expected)
    isolated = error[:width*stride].reshape(width, stride, 2)
    peaks = np.abs(gain * expected[:width*stride]).reshape(width, stride, 2).max(axis=1)
    leakage = float(np.max(np.abs(y[:, 2:]), initial=0))
    print(f"{count} inputs, {width} cable channels, {rate} Hz, common gain {gain:.7f}")
    print(f"Peak error per input (left, right)\n{isolated.max(axis=1)}")
    print(f"Simultaneous peak error {error[width*stride:].max():.3g}, leakage {leakage:.3g}")
    if np.any(peaks[:count] < 1e-5) or np.max(error) > 1e-6 or leakage > 1e-6:
        raise AssertionError("A route is too quiet to verify or exceeds the error tolerance.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--playback", type=int, required=True)
    parser.add_argument("--recording", type=int, required=True)
    args = parser.parse_args()
    verify(args.folder, args.playback, args.recording)
