"""Export ordered speaker feeds as a stereo Equalizer APO convolution."""

import csv
import math
from pathlib import Path
from uuid import uuid4

import numpy as np
import soundfile as sf

from ash_toolset import brir_export, constants as CN, helper_functions as hf


def default_layout(channels):
    """Return (azimuth, elevation) in degrees, positive right and up."""
    if type(channels) is not int or not 1 <= channels <= 32:
        raise ValueError("Choose 1 to 32 input channels.")
    front = [(-30, 0), (30, 0)]
    center = [(0, 0)]
    rear = [(-135, 0), (135, 0)]
    sides = [(-90, 0), (90, 0)]
    if channels <= 3:
        return {1: center, 2: front, 3: front + center}[channels]
    if channels <= 5:
        return front + (center if channels == 5 else []) + rear
    # The LFE feed uses the center BRIR. Its source supplies the band limit.
    bed = front + center + center
    if channels == 6:
        return bed + rear
    if channels == 7:
        return bed + [(180, 0)] + sides
    ring = (-45, 45, -135, 135, -90, 90, 0, 180)
    heights = [(a, e) for e in (30, -30) for a in ring]
    extra = [(a, 0) for a in (-60, 60, -120, 120, -150, 150, -15, 15)]
    return (bed + rear + sides + heights + extra)[:channels]


def read_layout(channels, layout_csv=None):
    preset = default_layout(channels)
    if not layout_csv:
        return preset
    result = []
    with Path(layout_csv).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, skipinitialspace=True)
        if next(rows, None) != ["azimuth", "elevation"]:
            raise ValueError("Layout CSV must start with azimuth,elevation.")
        for line, row in enumerate(rows, 2):
            if not row:
                continue
            try:
                az, el = map(float, row)
                if not (-180 <= az <= 180 and -90 <= el <= 90):
                    raise ValueError
            except ValueError as exc:
                raise ValueError(f"Invalid azimuth or elevation on CSV line {line}.") from exc
            result.append((az, el))
            if len(result) > channels:
                break
    if len(result) != channels:
        raise ValueError(f"Layout CSV must contain exactly {channels} directions.")
    return result


def _vectors(angles):
    az, el = np.deg2rad(angles).T
    return np.column_stack((np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)))


def _select(brirs, spatial_res, layout):
    if type(spatial_res) is not int or not 0 <= spatial_res <= CN.SPATIAL_RES_HIGH_INDEX:
        raise ValueError("Select Low, Medium or High BRIR processing resolution.")
    mask = brir_export.generate_direction_matrix(spatial_res=spatial_res, variant=1)[:, :, 0, 0]
    data = np.asarray(brirs)
    if (data.ndim != 4 or data.shape[:3] != (*mask.shape, 2)
            or not data.shape[3] or data.dtype.kind != "f"):
        raise ValueError("Expected a stereo BRIR grid for the selected resolution.")
    # ASH indexes azimuth counterclockwise. Only use post-processed directions.
    e, a = np.nonzero(mask)
    az = (180 - a * CN.SPATIAL_RES_AZIM_NEAREST_IN[spatial_res]) % 360 - 180
    el = CN.SPATIAL_RES_ELEV_MIN_IN[spatial_res] + e * CN.SPATIAL_RES_ELEV_NEAREST_IN[spatial_res]
    angles = np.column_stack((az, el))
    nearest = np.argmax(_vectors(layout) @ _vectors(angles).T, axis=1)
    pairs = data[e[nearest], a[nearest]]
    if not np.isfinite(pairs).all() or not np.all(np.any(pairs, axis=2)):
        raise ValueError("A selected BRIR contains a silent ear or non-finite samples.")
    return pairs.reshape(-1, data.shape[-1]).T, angles[nearest]


def _configuration(count, rate):
    # Numeric indices also address channels on endpoints without a speaker mask.
    names = [f"ASH{i}{ear}" for i in range(1, count + 1) for ear in "LR"]
    sources = " ".join(f"{name}={i // 2 + 1}" for i, name in enumerate(names))
    left, right = ("+".join(names[i::2]) for i in (0, 1))
    lines = [
        "# ASH binaural output on channels 1 and 2",
        "Stage: post-mix",
        f"If: inputChannelCount >= {count} && outputChannelCount >= 2 && sampleRate == {rate}",
        "Copy: " + sources,
        "Channel: " + " ".join(names),
        f"Preamp: {-10 * math.log10(count):.6f} dB",
        "Convolution: BRIR.wav",
        f"Copy: 1={left} 2={right}",
    ]
    # A smaller layout may be carried in a wider endpoint. Silence unused feeds.
    for i in range(3, 33):
        lines.extend([f"If: outputChannelCount >= {i}", f"Copy: {i}=0", "EndIf:"])
    lines.extend(["Channel: all", "EndIf:"])
    return "\n".join(lines) + "\n"


def export_eapo(brirs, directory, layout, spatial_res, direct_gain_db,
                resample_mode, sample_rate, cancelled=None):
    """Write a self-contained filter bank, channel map and includable config."""
    channels = len(layout)
    if not 1 <= channels <= 32 or any(not (-180 <= az <= 180 and -90 <= el <= 90) for az, el in layout):
        raise ValueError("Expected 1 to 32 valid speaker directions.")
    if (type(sample_rate) is not int or sample_rate not in CN.SAMPLE_RATE_DICT.values()
            or resample_mode not in CN.RESAMPLE_MODE_LIST):
        raise ValueError("Unsupported WAV sample rate or resampling mode.")
    if not CN.DIRECT_GAIN_MIN <= direct_gain_db <= CN.DIRECT_GAIN_MAX:
        raise ValueError("Direct sound gain is outside the supported range.")
    bank, actual = _select(brirs, spatial_res, layout)
    # Match ASH directional WAV gain without normalizing ears independently.
    peak = max(abs(float(np.min(brirs))), abs(float(np.max(brirs))))
    if not np.isfinite(peak):
        raise ValueError("The BRIR grid contains non-finite samples.")
    gain = 10 ** ((direct_gain_db - CN.DIRECT_GAIN_MAX) / 40) / peak
    bank = hf.resample_signal(bank * gain, original_rate=CN.SAMP_FREQ,
                              new_rate=sample_rate, axis=0, mode=resample_mode)
    bank = np.asarray(bank, dtype=np.float32)
    if not np.isfinite(bank).all() or not np.all(np.any(bank, axis=0)):
        raise ValueError("Invalid resampled BRIR coefficients.")

    directory = Path(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    # Publish all three files together. Preserve existing and active exports.
    # TemporaryDirectory uses private permissions on Windows, which can block
    # the audio service. Inherit the export folder's ACL on the same volume.
    staging = directory.with_name(f".ash-{uuid4().hex}")
    staging.mkdir()
    try:
        sf.write(staging / "BRIR.wav", bank, sample_rate, subtype="FLOAT")
        with (staging / "channels.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["input", "left", "right", "azimuth", "elevation",
                             "actual_azimuth", "actual_elevation"])
            for i, (request, selected) in enumerate(zip(layout, actual), 1):
                writer.writerow([i, 2 * i - 1, 2 * i, *request, *selected])
        (staging / "Binaural.txt").write_text(_configuration(channels, sample_rate), encoding="ascii")
        target = directory
        version = 1
        while target.exists():
            version += 1
            target = directory.with_name(f"{directory.name}_{version}")
        if cancelled and cancelled():
            raise InterruptedError("Export cancelled.")
        staging.rename(target)
    except BaseException:
        for name in ("BRIR.wav", "channels.csv", "Binaural.txt"):
            (staging / name).unlink(missing_ok=True)
        staging.rmdir()
        raise
    return target / "Binaural.txt"
