"""Lossless task assembly apart from resampling, edge fades and gain."""

import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .schemas import SLOT_IDS

SAMPLE_RATE = 48_000
SUBTYPE = "PCM_24"
FADE_SEC = 0.010
TARGET_RMS_DBFS = -20.0
PEAK_CEILING_DBFS = -1.5
CHECK_PEAK_DBFS = -1.0
MAX_DURATION_SEC = 180.0
WAV_NAMES = tuple(f"{track}.wav" for track in (*SLOT_IDS, "strip_01", "strip_02"))


def dbfs(amplitude: float) -> float:
    return 20 * math.log10(amplitude) if amplitude > 0 else -math.inf


def amplitude(level_db: float) -> float:
    return 10 ** (level_db / 20)


def rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0


def peak(samples: np.ndarray) -> float:
    return float(np.max(np.abs(samples), initial=0.0))


def resample(samples: np.ndarray, source_rate: int, target_rate: int = SAMPLE_RATE) -> np.ndarray:
    if source_rate == target_rate:
        return samples
    divisor = math.gcd(source_rate, target_rate)
    return resample_poly(samples, target_rate // divisor, source_rate // divisor)


def load_clip(path: Path) -> np.ndarray:
    """Read source audio, downmix channels with equal weights and resample to 48 kHz."""
    audio, source_rate = sf.read(path, always_2d=True, dtype="float64")
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError(f"Empty or non-finite source audio: {path}")
    return resample(np.mean(audio, axis=1), source_rate)


def fade_edges(samples: np.ndarray) -> np.ndarray:
    result = samples.copy()
    frames = min(round(FADE_SEC * SAMPLE_RATE), result.size // 2)
    if frames:
        envelope = np.sin(np.linspace(0, np.pi / 2, frames)) ** 2
        result[:frames] *= envelope
        result[-frames:] *= envelope[::-1]
    return result


def _peak_limited_gain(maximum: float, desired_gain: float) -> float:
    # Leave a small margin for PCM quantization, including the negative full-scale step.
    return min(desired_gain, amplitude(PEAK_CEILING_DBFS - 0.001) / maximum) if maximum else 1.0


def normalize_rms(samples: np.ndarray) -> np.ndarray:
    level = rms(samples)
    return samples * _peak_limited_gain(peak(samples), amplitude(TARGET_RMS_DBFS) / level) if level else samples.copy()


def shared_gain(clips: list[np.ndarray], gain_db: float) -> tuple[list[np.ndarray], float]:
    """Apply one gain to the entire group, with one shared peak limit."""
    highest_peak = max(peak(clip) for clip in clips)
    gain = _peak_limited_gain(highest_peak, amplitude(gain_db))
    return [clip * gain for clip in clips], dbfs(gain)


def concatenate(clips: list[np.ndarray], gap_sec: float) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Return a strip and half-open sample bounds for each of its constituent clips."""
    silence = np.zeros(round(gap_sec * SAMPLE_RATE), dtype=np.float64)
    parts = []
    bounds = []
    cursor = 0
    for clip in clips:
        if parts:
            parts.append(silence)
            cursor += silence.size
        parts.append(clip)
        bounds.append((cursor, cursor + clip.size))
        cursor += clip.size
    return np.concatenate(parts), bounds


def write_wav(path: Path, audio: np.ndarray) -> None:
    sf.write(path, audio, SAMPLE_RATE, format="WAV", subtype=SUBTYPE)


def check_task_audio(task_dir: Path | str) -> dict:
    """Verify every public WAV and return a report with per-file and aggregate measurements."""
    input_dir = Path(task_dir) / "input"
    paths = {path.name: path for path in input_dir.iterdir() if path.suffix.lower() == ".wav"}
    expected = set(WAV_NAMES)
    errors = [f"Missing WAV: {name}" for name in sorted(expected - paths.keys())]
    errors.extend(f"Unexpected WAV filename: {name}" for name in sorted(paths.keys() - expected))
    tracks = {}
    total = 0.0
    for name in WAV_NAMES:
        if name not in paths:
            continue
        try:
            info = sf.info(paths[name])
            samples, sample_rate = sf.read(paths[name], always_2d=True, dtype="float64")
        except (OSError, RuntimeError, ValueError) as exc:
            errors.append(f"{name}: {exc}")
            continue
        if info.format != "WAV" or info.subtype != SUBTYPE or info.channels != 1 or sample_rate != SAMPLE_RATE:
            errors.append(f"{name}: expected 48000 Hz PCM_24 mono WAV")
        if not len(samples) or len(samples) != info.frames:
            errors.append(f"{name}: empty or incomplete audio")
        duration = len(samples) / sample_rate
        total += duration
        measured_peak = None
        if not np.isfinite(samples).all():
            errors.append(f"{name}: contains NaN or infinity")
        else:
            maximum = peak(samples)
            if maximum >= amplitude(CHECK_PEAK_DBFS):
                errors.append(f"{name}: peak must be strictly below {CHECK_PEAK_DBFS} dBFS")
            if maximum:
                measured_peak = dbfs(maximum)
        tracks[name] = {
            "sample_rate": sample_rate,
            "channels": info.channels,
            "subtype": info.subtype,
            "frames": len(samples),
            "duration_sec": duration,
            "peak_dbfs": measured_peak,
        }
    if total > MAX_DURATION_SEC:
        errors.append(f"Total duration {total:.6f} s exceeds {MAX_DURATION_SEC} s")
    return {"passed": not errors, "tracks": tracks, "total_duration_sec": total, "errors": errors}
