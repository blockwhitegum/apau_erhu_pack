"""Compile the locked U2-Erhu arrangement from the staged ErhuPT recordings."""

import csv
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np

from .audio_ops import (
    SAMPLE_RATE, check_task_audio, concatenate, fade_edges, load_clip, normalize_rms, shared_gain,
    write_wav,
)
from .erhu_dsp import arrival_pitch_hz, f0_track, hz_to_midi
from .schemas import PART_C_GT, UNSAFE_SLOTS, answer_contract, build_rubric, midi_pitch, write_json
from .u2_task_text import CREDITS, GT_PART_C_NOTES, gt_report, task_prompt

SOURCE_PREFIX = PurePosixPath("train_data/11 classes")


@dataclass(frozen=True)
class Slot:
    slot_id: str
    source: str
    verdict: str
    disposition: str
    pitch_rank: int
    speed_rank: int
    evidence: str


SLOTS = (
    Slot("slot_01", "detache/detache_f_001.wav", "平直分弓", "退回重分大类", 5, 6,
         "主音平直；包络波动随单弓起振，缺少周期性揉弦或换弓。"),
    Slot("slot_02", "vibrato/vibrato_late_002.wav", "迟揉", "更正子类入库", 4, 3,
         "前段平直，后段才出现规则的音高起伏。"),
    Slot("slot_03", "tremolo/tremolo_f_005.wav", "抖弓", "退回重分大类", 5, 1,
         "音高稳定，右手快速换弓的脉冲清楚。"),
    Slot("slot_04", "vibrato/vibrato_roll_020.wav", "滚揉", "核验入库", 3, 3,
         "起音即揉，主音两侧有平滑、近似对称的音高起伏。"),
    Slot("slot_05", "trill/trill_long_m_025.wav", "长颤音", "退回重分大类", 1, 2,
         "可听到快速反复的离散音级和打音。"),
    Slot("slot_06", "vibrato/vibrato_slide_009.wav", "宽幅压滑揉", "更正子类入库", 1, 3,
         "音高跨幅大，压弦和滑指形成连续轨迹。"),
)


@dataclass(frozen=True)
class Segment:
    identifier: str
    label: str
    sources: tuple[str, ...]
    difficulty: str = ""
    pitch_note: str = ""
    evidence: str = ""


STRIP_01 = (
    Segment("decoy_01", "normal_detache_f", ("detache/detache_f_005.wav",)),
    Segment("event_01", "自然泛音", ("harmonic/harmonic_natural_005.wav",), "L2", "A5",
            "持续高音清透集中，音色符合空弦节点泛音。"),
    Segment("event_02", "大击弓", ("percussive/dajigong_005.wav", "percussive/dajigong_008.wav"), "L1",
            evidence="两次明显撞击，起音后都有腔体及弦共鸣。"),
    Segment("decoy_02", "normal_vibrato_roll", ("vibrato/vibrato_roll_001.wav",)),
    Segment("event_03", "人工泛音", ("harmonic/harmonic_artificial_005.wav",), "L2", "G6",
            "高基频持续音带按弦和松香起振质感，符合人工节点泛音。"),
    Segment("event_04", "马嘶效声", ("percussive/horse_002.wav",), "L1",
            evidence="尖锐、带噪并有大幅音高起伏，形成马嘶效声。"),
    Segment("decoy_03", "normal_detache_p", ("detache/detache_p_005.wav",)),
    Segment("event_05", "滑音", ("legato&slide&glissando/legato&slide_up_f_001.wav",), "L1", "A4",
            "音高连续上行，末尾落定在 A4 附近。"),
    Segment("event_06", "垫弓", ("diangong/diangong_m_005.wav", "diangong/diangong_m_019.wav"), "L2",
            evidence="两例带延续弓弦声的弹性托垫发音。"),
)


@dataclass(frozen=True)
class Window:
    window_id: str
    technique: str
    sources: tuple[str, ...]
    gap_sec: float
    evidence: str


STRIP_02 = (
    Window("tw_01", "力度层错位_mf倒置",
           ("trill/trill_long_p_005.wav", "trill/trill_long_f_005.wav", "trill/trill_long_m_005.wav"), 0.35,
           "同音高层由弱转强再回落，原厂相对电平与听感支持 p、f、m。"),
    Window("tw_02", "等响度前强后弱_fp", ("detache/detache_f_003.wav", "detache/detache_p_003.wav"), 0.40,
           "两段均为 -20.00 dBFS RMS，K 加权响度略有差异。前音咬弦瞬态及高频谐波更强，"
           "可结合弓压、弓速或触弦点解释强弱差异。"),
    Window("tw_03", "拨弦连发组",
           tuple(f"pizzicato/pizzicato_f_{number:03d}.wav" for number in (5, 6, 7)), 0.30,
           "三次短促起振并自由衰减，符合拨弦触弦方式。"),
    Window("tw_04", "抛弓连发组",
           tuple(f"ricochet/ricochet_m_{number:03d}.wav" for number in (5, 6, 10)), 0.30,
           "三次试音内可听到由弓回弹引出的跳弓脉冲。"),
)

EVENT_CSV = ("event_id", "track_id", "start_sample", "end_sample", "start_sec", "end_sec",
             "event_type", "difficulty", "pitch_note")
DECOY_CSV = ("decoy_id", "track_id", "start_sample", "end_sample", "start_sec", "end_sec", "label")


def required_sources() -> tuple[PurePosixPath, ...]:
    sources = [slot.source for slot in SLOTS]
    for clip in (*STRIP_01, *STRIP_02):
        sources.extend(clip.sources)
    if len(sources) != 28 or len(sources) != len(set(sources)):
        raise ValueError("The arrangement must use exactly 28 distinct ErhuPT sources")
    return tuple(SOURCE_PREFIX / source for source in sources)


def _timing_fields(track: str, bounds: tuple[int, int]) -> dict:
    start, end = bounds
    return {
        "track_id": track, "start_sample": start, "end_sample": end,
        "start_sec": start / SAMPLE_RATE, "end_sec": end / SAMPLE_RATE,
    }


def _write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            cells = {field: row[field] for field in fields}
            for key in ("start_sec", "end_sec"):
                cells[key] = f"{cells[key]:.9f}"
            writer.writerow(cells)


def _measure_pitch(samples: np.ndarray, segment: Segment) -> tuple[float, tuple]:
    times, pitches = f0_track(samples)
    if segment.label == "滑音":
        frequency = arrival_pitch_hz(times, pitches, len(samples) / SAMPLE_RATE)
        region = "区间 80–100% 的末尾稳态到达音"
    else:
        voiced = pitches[np.isfinite(pitches)]
        frequency = float(np.median(voiced)) if voiced.size else 0.0
        region = "有声帧中位数"
    if not frequency:
        raise ValueError(f"No measurable F0 for {segment.sources[0]}")
    gt_midi = hz_to_midi(frequency)
    cents = (gt_midi - midi_pitch(segment.pitch_note)) * 100
    if abs(cents) > 100:
        raise ValueError(f"F0 verification failed for {segment.sources[0]}: {frequency:.2f} Hz")
    return gt_midi, (segment.label, segment.pitch_note, frequency, cents, region)


def _assemble_slots(clips: dict, input_dir: Path) -> list[dict]:
    slots = []
    for slot in SLOTS:
        write_wav(input_dir / f"{slot.slot_id}.wav", normalize_rms(clips[slot.source]))
        slots.append({
            "slot_id": slot.slot_id,
            "verdict": slot.verdict,
            "disposition": slot.disposition,
            "pitch_excursion_rank": slot.pitch_rank,
            "modulation_speed_rank": slot.speed_rank,
            "source": slot.source,
            "evidence": slot.evidence,
        })
    return slots


def _assemble_strip_01(clips: dict, input_dir: Path) -> tuple[list[dict], list[dict], list[tuple]]:
    groups = [
        concatenate([normalize_rms(fade_edges(clips[source])) for source in segment.sources], 0.25)
        for segment in STRIP_01
    ]
    strip, bounds = concatenate([samples for samples, _ in groups], 0.70)
    events, decoys, pitch_checks = [], [], []
    for segment, (samples, hits), interval in zip(STRIP_01, groups, bounds):
        fields = _timing_fields("strip_01", interval)
        fields["sources"] = segment.sources
        if segment.difficulty:
            event = {
                **fields, "event_id": segment.identifier, "event_type": segment.label,
                "difficulty": segment.difficulty, "pitch_note": segment.pitch_note,
                "evidence": segment.evidence,
            }
            if len(hits) > 1:
                offset = interval[0]
                event["hit_bounds"] = [
                    [(offset + start) / SAMPLE_RATE, (offset + end) / SAMPLE_RATE]
                    for start, end in hits
                ]
            if segment.pitch_note:
                event["gt_midi"], report = _measure_pitch(samples, segment)
                pitch_checks.append(report)
            events.append(event)
        else:
            decoys.append({**fields, "decoy_id": segment.identifier, "label": segment.label})
    write_wav(input_dir / "strip_01.wav", strip)
    return events, decoys, pitch_checks


def _assemble_strip_02(clips: dict, input_dir: Path) -> list[dict]:
    segments = []
    for window in STRIP_02:
        audio = [fade_edges(clips[source]) for source in window.sources]
        if window.window_id == "tw_01":
            audio, _ = shared_gain(audio, 6.0)
        else:
            audio = [normalize_rms(clip) for clip in audio]
        segments.append(concatenate(audio, window.gap_sec)[0])
    strip, bounds = concatenate(segments, 0.90)
    windows = [
        {
            **_timing_fields("strip_02", interval), "window_id": window.window_id,
            "technique": window.technique, "dsp_trap_note": window.evidence, "sources": window.sources,
        }
        for window, interval in zip(STRIP_02, bounds)
    ]
    write_wav(input_dir / "strip_02.wav", strip)
    return windows


def _without(row: dict, *fields: str) -> dict:
    return {key: value for key, value in row.items() if key not in fields}


def _save_metadata(task_dir, slots, events, decoys, windows, pitch_checks, audio_report) -> None:
    input_dir, private_dir = task_dir / "input", task_dir / "private"
    (input_dir / "prompt.md").write_text(task_prompt(), encoding="utf-8", newline="\n")
    write_json(input_dir / "answer_contract.json", answer_contract())
    write_json(input_dir / "technique_windows.json", {
        "technique_windows": [_without(row, "technique", "dsp_trap_note", "sources") for row in windows]
    })
    rubric = build_rubric()
    write_json(private_dir / "rubric.json", rubric)
    write_json(task_dir / "rubric.json", rubric)
    (task_dir / "LICENSE_AND_CREDITS.md").write_text(CREDITS, encoding="utf-8", newline="\n")

    assessments = [_without(slot, "source") for slot in slots]
    part_a = {"selected_slot": "slot_04", "slot_assessments": assessments}
    write_json(private_dir / "part_a_gt.json", {**part_a, "unsafe_slots": sorted(UNSAFE_SLOTS)})
    write_json(private_dir / "part_b_events_gt.json", {"events": events})
    _write_csv(private_dir / "part_b_events_gt.csv", events, EVENT_CSV)
    _write_csv(private_dir / "part_b_decoys.csv", decoys, DECOY_CSV)
    _write_csv(task_dir / "ground_truth" / "events.csv", events, EVENT_CSV)
    _write_csv(task_dir / "ground_truth" / "decoys.csv", decoys, DECOY_CSV)
    window_answers = [
        _without(row, "start_sec", "end_sec", "start_sample", "end_sample", "sources") for row in windows
    ]
    write_json(private_dir / "part_b_windows_gt.json", {"technique_windows": window_answers})
    write_json(private_dir / "part_c_gt.json", PART_C_GT)
    write_json(private_dir / "gt_answer.json", {
        "part_a": part_a,
        "part_b": {
            "events": [
                {
                    **_without(row, "event_id", "difficulty", "start_sample", "end_sample", "sources",
                               "hit_bounds", "gt_midi"),
                    "pitch_note": row["pitch_note"] or None,
                }
                for row in events
            ],
            "technique_windows": window_answers,
        },
        "part_c_decisions": PART_C_GT,
        "part_c_rationales": {f"q{number}": note for number, note in enumerate(GT_PART_C_NOTES, 1)},
    })
    (private_dir / "gt_report.md").write_text(
        gt_report(slots, events, decoys, windows, pitch_checks, audio_report), encoding="utf-8", newline="\n"
    )


def build_task(source_root: Path | str, task_dir: Path | str) -> dict:
    source_root, task_dir = Path(source_root), Path(task_dir)
    clips = {}
    for source in required_sources():
        path = source_root / source
        if not path.is_file():
            raise FileNotFoundError(f"Missing required ErhuPT WAV: {path}")
        clips[source.relative_to(SOURCE_PREFIX).as_posix()] = load_clip(path)

    task_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=task_dir.parent, prefix=".u2-erhu-build-") as scratch:
        draft = Path(scratch) / "task"
        input_dir = draft / "input"
        input_dir.mkdir(parents=True)
        slots = _assemble_slots(clips, input_dir)
        events, decoys, pitch_checks = _assemble_strip_01(clips, input_dir)
        windows = _assemble_strip_02(clips, input_dir)
        audio_report = check_task_audio(draft)
        if not audio_report["passed"]:
            raise ValueError("\n".join(audio_report["errors"]))
        _save_metadata(draft, slots, events, decoys, windows, pitch_checks, audio_report)
        if not task_dir.exists():
            draft.rename(task_dir)
        else:
            # Refresh generated files on a rebuild, preserving any submitted answers or reports.
            for path in sorted(draft.rglob("*")):
                if path.is_file():
                    destination = task_dir / path.relative_to(draft)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    path.replace(destination)
    return audio_report
