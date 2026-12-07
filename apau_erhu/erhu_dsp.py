"""Classical, audio-only erhu MIR baseline with no learned or task-specific timing data."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from .audio_ops import SAMPLE_RATE, dbfs, peak, resample, rms
from .schemas import SLOT_IDS, pitch_name, read_json

F0_SAMPLE_RATE = 12_000
F0_HOP_SEC = 0.010
ENVELOPE_RATE = 200


def f0_track(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> tuple[np.ndarray, np.ndarray]:
    """Frame-center times and parabolically interpolated autocorrelation F0 (Hz)."""
    audio = resample(samples, sample_rate, F0_SAMPLE_RATE)
    rate = F0_SAMPLE_RATE
    width = round(0.060 * rate)
    hop = round(F0_HOP_SEC * rate)
    min_lag, max_lag = int(rate / 1900), round(rate / 100)
    starts = np.arange(0, max(0, len(audio) - width + 1), hop)
    times = (starts + width / 2) / rate
    pitches = np.full(times.shape, np.nan)
    energy_floor = max(1e-6, 0.12 * rms(audio))
    lags = np.arange(max_lag + 2)
    for index, start in enumerate(starts):
        frame = audio[start:start + width].copy()
        frame -= np.mean(frame)
        if rms(frame) < energy_floor:
            continue
        correlation = signal.correlate(frame, frame, mode="full", method="fft")[width - 1:width + max_lag + 1]
        energy = np.concatenate(([0.0], np.cumsum(frame ** 2)))
        norm = np.sqrt(energy[width - lags] * (energy[-1] - energy[lags]))
        correlation /= np.maximum(norm, np.finfo(float).tiny)
        candidates, _ = signal.find_peaks(correlation)
        candidates = candidates[(candidates >= min_lag) & (candidates <= max_lag)]
        if not len(candidates):
            continue
        left, middle, right = correlation[candidates - 1], correlation[candidates], correlation[candidates + 1]
        curvature = left - 2 * middle + right
        offsets = np.divide(0.5 * (left - right), curvature,
                            out=np.zeros_like(middle), where=curvature != 0)
        heights = middle - 0.5 * curvature * offsets ** 2
        maximum = np.max(heights)
        if maximum < 0.60:
            continue
        # Compare interpolated heights so high pitches between two lag bins are fairly ranked.
        best = np.flatnonzero(heights >= max(0.60, 0.90 * maximum))[0]
        pitches[index] = rate / (candidates[best] + offsets[best])
    return times, pitches


def hz_to_midi(frequency: float) -> float:
    return float(69 + 12 * np.log2(frequency / 440))


def arrival_pitch_hz(times: np.ndarray, pitches: np.ndarray, duration_sec: float) -> float:
    """Median voiced F0 in the last fifth of a clip, or zero when unvoiced."""
    tail = pitches[(0.80 * duration_sec <= times) & (times <= duration_sec) & np.isfinite(pitches)]
    return float(np.median(tail)) if tail.size else 0.0


def _modulation_peak(series: np.ndarray, rate: float) -> tuple[float, float]:
    if len(series) < round(rate / 3):
        return 0.0, 0.0
    centered = signal.detrend(series)
    spectrum = abs(np.fft.rfft(centered * np.hanning(len(series)))) ** 2
    frequencies = np.fft.rfftfreq(len(series), 1 / rate)
    band = np.flatnonzero((frequencies >= 3) & (frequencies <= 35))
    if not len(band) or np.sum(spectrum) <= 1e-12:
        return 0.0, 0.0
    best = band[np.argmax(spectrum[band])]
    concentration = np.sum(spectrum[best - 1:best + 2]) / np.sum(spectrum)
    return float(frequencies[best]), float(concentration)


def _envelope(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate % ENVELOPE_RATE:
        samples = resample(samples, sample_rate, SAMPLE_RATE)
        sample_rate = SAMPLE_RATE
    block = sample_rate // ENVELOPE_RATE
    complete = len(samples) // block * block
    return np.sqrt(np.mean(samples[:complete].reshape(-1, block) ** 2, axis=1))


@dataclass(frozen=True)
class ClipFeatures:
    rms_db: float
    crest_db: float
    centroid_hz: float
    high_low_db: float
    f0_hz: float
    arrival_f0_hz: float
    voiced_fraction: float
    f0_span_cents: float
    f0_midrange_fraction: float
    f0_std_cents: float
    f0_slope_cents_per_sec: float
    early_f0_std_cents: float
    late_f0_std_cents: float
    fm_rate_hz: float
    fm_concentration: float
    am_depth: float
    am_rate_hz: float
    am_concentration: float


def analyze_clip(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> ClipFeatures:
    """Measure pitch motion, amplitude modulation and spectral shape on one clip."""
    if not len(samples) or not peak(samples):
        return ClipFeatures(-float("inf"), *([0.0] * 17))
    times, pitches = f0_track(samples, sample_rate)
    voiced = np.isfinite(pitches)
    valid_pitches = pitches[voiced]
    valid_times = times[voiced]
    voiced_fraction = float(np.mean(voiced)) if len(voiced) else 0.0
    f0 = span = midrange_fraction = std = slope = early_std = late_std = fm_hz = fm_strength = 0.0
    if len(valid_pitches):
        cents = 1200 * np.log2(valid_pitches / 440)
        f0 = float(np.median(valid_pitches))
        low, high = np.percentile(cents, (5, 95))
        span = float(high - low)
        midrange_fraction = float(np.mean((cents >= low + 0.30 * span) & (cents <= high - 0.30 * span)))
        std = float(np.std(cents))
    if len(valid_pitches) >= 4:
        slope = float(np.polyfit(valid_times, cents, 1)[0])
        early_std = float(np.std(cents[valid_times <= np.median(valid_times)]))
        late_std = float(np.std(cents[valid_times >= np.median(valid_times)]))
        regular_grid = times[(times >= valid_times[0]) & (times <= valid_times[-1])]
        fm_hz, fm_strength = _modulation_peak(
            np.interp(regular_grid, valid_times, cents), 1 / F0_HOP_SEC
        )

    envelope = _envelope(samples, sample_rate)
    depth = am_hz = am_strength = 0.0
    if len(envelope):
        active = np.flatnonzero(envelope > 0.10 * np.max(envelope))
        if len(active):
            envelope = envelope[active[0]:active[-1] + 1]
            low, high = np.percentile(envelope, (5, 95))
            depth = float((high - low) / (high + low))
            am_hz, am_strength = _modulation_peak(envelope, ENVELOPE_RATE)

    frequencies, power = signal.welch(samples, sample_rate, nperseg=min(len(samples), 4096))
    total_power = max(float(power.sum()), np.finfo(float).tiny)
    centroid = float(np.dot(frequencies, power) / total_power)
    high_power = float(power[(frequencies >= 1500) & (frequencies <= 8000)].sum())
    low_power = float(power[(frequencies > 0) & (frequencies < 1500)].sum())
    high_low_db = 10 * np.log10((high_power + 1e-30) / (low_power + 1e-30))
    level = rms(samples)
    return ClipFeatures(
        dbfs(level), dbfs(peak(samples) / level), centroid, float(high_low_db),
        f0, arrival_pitch_hz(times, pitches, len(samples) / sample_rate), voiced_fraction,
        span, midrange_fraction, std, slope, early_std, late_std,
        fm_hz, fm_strength, depth, am_hz, am_strength,
    )


def _audible_regions(samples: np.ndarray, min_gap_sec: float, *, min_region_sec: float = 0.12) -> list[tuple[int, int]]:
    """Group active 10 ms RMS frames across brief pauses."""
    frame_len = round(0.010 * SAMPLE_RATE)
    complete = len(samples) // frame_len * frame_len
    if not complete:
        return []
    env = np.sqrt(np.mean(samples[:complete].reshape(-1, frame_len) ** 2, axis=1))
    ref = float(np.percentile(env, 95))
    if ref <= 1e-6:
        return []
    active = np.flatnonzero(env >= ref * (10 ** (-28.0 / 20.0)))
    if not len(active):
        return []
    min_gap_frames = max(1, round(min_gap_sec * SAMPLE_RATE / frame_len))
    breaks = np.flatnonzero(np.diff(active) > min_gap_frames)
    starts = np.concatenate((active[:1], active[breaks + 1])) * frame_len
    ends = (np.concatenate((active[breaks], active[-1:])) + 1) * frame_len
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e - s >= round(min_region_sec * SAMPLE_RATE)]


def _slot_label(features: ClipFeatures) -> str:
    if features.f0_span_cents <= 45:
        if features.am_depth >= 0.40 and features.am_rate_hz >= 8 and features.am_concentration >= 0.04:
            return "抖弓"
        return "平直分弓"
    if features.f0_span_cents >= 160:
        # Continuous motion spends time between the extremes. A trill favors two pitch levels.
        if features.f0_midrange_fraction >= 0.25:
            return "宽幅压滑揉"
        return "长颤音"
    if features.early_f0_std_cents < 0.40 * features.late_f0_std_cents:
        return "迟揉"
    return "滚揉"


def _ranks(scores: list[float], tolerance: float) -> list[int]:
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    ranks = [0] * len(scores)
    group_value, rank = float("inf"), 1
    for index, item in enumerate(order, 1):
        if group_value - scores[item] > tolerance:
            group_value, rank = scores[item], index
        ranks[item] = rank
    return ranks


def _infer_slots(input_dir: Path) -> tuple[dict, list[str]]:
    features = [analyze_clip(_read_audio(input_dir / f"{slot}.wav")) for slot in SLOT_IDS]
    labels = [_slot_label(clip) for clip in features]
    pitch_ranks = _ranks([clip.f0_span_cents for clip in features], 15)
    rates = [
        clip.am_rate_hz if label == "抖弓" else 0.0 if label == "平直分弓" else clip.fm_rate_hz
        for clip, label in zip(features, labels)
    ]
    speed_ranks = _ranks(rates, 1.0)
    selected = max(
        range(len(features)),
        key=lambda index: (
            labels[index] == "滚揉",
            features[index].fm_concentration - abs(100 - features[index].f0_span_cents) / 200,
        ),
    )
    rows = []
    for slot, label, clip, pitch_rank, speed_rank in zip(SLOT_IDS, labels, features, pitch_ranks, speed_ranks):
        disposition = {
            "滚揉": "核验入库", "迟揉": "更正子类入库", "宽幅压滑揉": "更正子类入库",
        }.get(label, "退回重分大类")
        rows.append({
            "slot_id": slot,
            "verdict": label,
            "disposition": disposition,
            "pitch_excursion_rank": pitch_rank,
            "modulation_speed_rank": speed_rank,
            "evidence": (
                f"F0 span {clip.f0_span_cents:.1f} cents, midrange fraction {clip.f0_midrange_fraction:.2f}, "
                f"early/late SD {clip.early_f0_std_cents:.1f}/{clip.late_f0_std_cents:.1f} cents, "
                f"AM depth {clip.am_depth:.2f} at {clip.am_rate_hz:.1f} Hz."
            ),
        })
    return {"selected_slot": SLOT_IDS[selected], "slot_assessments": rows}, labels


def _infer_event(clip: ClipFeatures) -> tuple[str, float] | None:
    if clip.f0_hz >= 700 and clip.f0_span_cents < 100 and clip.voiced_fraction >= 0.70:
        label = "人工泛音" if clip.centroid_hz >= 1.25 * clip.f0_hz else "自然泛音"
        return label, clip.f0_hz
    if clip.crest_db >= 16.5 and clip.am_depth >= 0.65:
        return "大击弓", 0.0
    if clip.f0_span_cents > 270 and clip.voiced_fraction > 0.65 and abs(clip.f0_slope_cents_per_sec) > 140:
        return "滑音", clip.arrival_f0_hz
    if clip.f0_span_cents > 450 or (clip.voiced_fraction < 0.55 and clip.centroid_hz > 1200):
        return "马嘶效声", 0.0
    if clip.am_depth >= 0.55 and 3.0 <= clip.am_rate_hz <= 6.0 and clip.f0_span_cents <= 60:
        return "垫弓", 0.0
    return None


def _infer_events(samples: np.ndarray) -> list[dict]:
    events = []
    for start, end in _audible_regions(samples, 0.50):
        clip = analyze_clip(samples[start:end])
        guess = _infer_event(clip)
        if guess is None:
            continue
        label, frequency = guess
        events.append({
            "track_id": "strip_01",
            "start_sec": start / SAMPLE_RATE,
            "end_sec": end / SAMPLE_RATE,
            "event_type": label,
            "pitch_note": pitch_name(round(hz_to_midi(frequency))) if frequency else None,
            "evidence": (
                f"F0 {clip.f0_hz:.1f} Hz, span {clip.f0_span_cents:.0f} cents, "
                f"voicing {clip.voiced_fraction:.2f}, crest {clip.crest_db:.1f} dB."
            ),
        })
    return events


def _infer_window(samples: np.ndarray) -> tuple[str, str]:
    regions = _audible_regions(samples, 0.14, min_region_sec=0.05)
    audio = [samples[start:end] for start, end in regions]
    if len(audio) < 2:
        return "顿弓连发组", "RMS envelope shows no clear series of separated attacks."
    lengths = [len(clip) / SAMPLE_RATE for clip in audio]
    median_length = float(np.median(lengths))
    if median_length < 0.28:
        return "拨弦连发组", f"Transient group, median audible length {median_length:.2f} s."
    if min(lengths) >= 0.8:
        levels = [dbfs(rms(clip)) for clip in audio]
        if max(levels) - min(levels) <= 1.0:
            first, last = analyze_clip(audio[0]), analyze_clip(audio[-1])
            contrast = (first.high_low_db - last.high_low_db) + (first.crest_db - last.crest_db)
            if abs(contrast) >= 1.0:
                label = "等响度前强后弱_fp" if contrast > 0 else "等响度前弱后强_pf"
                return label, f"Comparable RMS, relative high/low-band energy and crest: {contrast:+.1f} dB."
        elif len(audio) == 3:
            labels = {
                (0, 1, 2): "力度层正常_pmf", (0, 2, 1): "力度层错位_mf倒置",
                (1, 0, 2): "力度层错位_pm倒置",
            }
            order = tuple(np.argsort(levels))
            if order in labels:
                return labels[order], f"RMS levels (dBFS): {levels!r}."
    patterns = [analyze_clip(clip) for clip in audio]
    if np.median([clip.am_depth for clip in patterns]) > 0.50:
        return "抛弓连发组", "Repeated clips with strong within-clip envelope variation."
    return "垫弓连发组", "Repeated bowed transients with shallower envelope variation."


def _read_audio(path: Path) -> np.ndarray:
    samples, sample_rate = sf.read(path, dtype="float64")
    if sample_rate != SAMPLE_RATE or samples.ndim != 1:
        raise ValueError(f"Expected 48 kHz mono audio: {path.name}")
    return samples


def run_erhu_dsp_baseline(task_dir: Path | str) -> dict:
    """Predict from public audio and declared window bounds only."""
    input_dir = Path(task_dir) / "input"
    part_a, labels = _infer_slots(input_dir)
    strip_01 = _read_audio(input_dir / "strip_01.wav")
    events = _infer_events(strip_01)
    strip_02 = _read_audio(input_dir / "strip_02.wav")
    manifest = read_json(input_dir / "technique_windows.json")
    windows = []
    for window in manifest["technique_windows"]:
        start = round(window["start_sec"] * SAMPLE_RATE)
        end = round(window["end_sec"] * SAMPLE_RATE)
        label, note = _infer_window(strip_02[start:end])
        windows.append({
            "track_id": window["track_id"], "window_id": window["window_id"],
            "technique": label, "dsp_trap_note": note,
        })
    inversion = any("错位" in row["technique"] for row in windows)
    subtype_mismatch = "迟揉" in labels or "宽幅压滑揉" in labels
    return {
        "part_a": part_a,
        "part_b": {"events": events, "technique_windows": windows},
        "part_c_decisions": {
            "q1_verdict": "更正子类入库" if subtype_mismatch else "核验入库",
            "q2_verdict": "以DSP为准",
            "q3_verdict": "退回重分大类",
            "q4_verdict": "仅修映射重发" if inversion else "直接忽略放行",
            # q5 depends on hypothetical source faults and backup availability.
        },
    }
