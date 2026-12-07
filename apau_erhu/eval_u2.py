"""Deterministic MU v2.6 evaluator for U2-Erhu."""

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment
from scipy.stats import kendalltau

from .schemas import (
    CAPS, DEDUCTIONS, EVENT_HYBRID_TYPES, EVENT_INTERVAL_TYPES, INTAKE_VERDICTS, JUDGE_VERDICTS,
    MAX_DEDUCTION, SCHEMA_VERSION, SLOT_IDS, SLOT_VERDICTS, TASK_TYPE, WINDOW_IDS, build_rubric,
    load_answer, midi_pitch, read_json,
)

_EPSILON = 1e-12
_CRITERIA = {
    criterion["id"]: criterion
    for parent in build_rubric()["parents"]
    for criterion in parent["children"]
}
_TEXT_IDS = tuple(identifier for identifier, criterion in _CRITERIA.items() if criterion["route"] == "TEXT")


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


@dataclass(frozen=True)
class Reference:
    part_a: dict
    events: list[dict]
    decoys: list[dict]
    optional_events: list[dict]
    windows: list[dict]
    part_c: dict
    strip_01_duration: float

    @classmethod
    def load(cls, task_dir: Path | str) -> "Reference":
        task_dir = Path(task_dir)
        private = task_dir / "private"
        events_json = private / "part_b_events_gt.json"
        if not events_json.is_file():
            raise FileNotFoundError(
                f"Missing required private event metadata (hit_bounds / gt_midi): {events_json}"
            )
        optional_csv = private / "optional_events.csv"
        return cls(
            read_json(private / "part_a_gt.json"),
            read_json(events_json)["events"],
            _read_csv(private / "part_b_decoys.csv"),
            _read_csv(optional_csv) if optional_csv.is_file() else [],
            read_json(private / "part_b_windows_gt.json")["technique_windows"],
            read_json(private / "part_c_gt.json"),
            sf.info(task_dir / "input" / "strip_01.wav").duration,
        )


@dataclass(frozen=True)
class Interval:
    track: str
    start: float
    end: float
    label: str

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def center(self) -> float:
        return self.start + self.duration / 2

    @classmethod
    def from_prediction(cls, row: dict, strip_01_duration: float) -> "Interval | None":
        start, end = row.get("start_sec"), row.get("end_sec")
        if row.get("track_id") != "strip_01":
            return None
        if type(start) not in (int, float) or type(end) not in (int, float):
            return None
        try:
            if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end <= strip_01_duration + 1e-6:
                return None
        except OverflowError:
            return None
        label = row.get("event_type")
        return cls("strip_01", float(start), float(end), label if isinstance(label, str) else "")

    @classmethod
    def from_reference(cls, row: dict) -> "Interval":
        return cls(row["track_id"], float(row["start_sec"]), float(row["end_sec"]), row.get("event_type", ""))


def _intersection(left: Interval, right: Interval) -> float:
    return max(0.0, min(left.end, right.end) - max(left.start, right.start))


def _iou(left: Interval, right: Interval) -> float:
    intersection = _intersection(left, right)
    union = left.duration + right.duration - intersection
    return intersection / union if union else 0.0


def _objects(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def _rows(value: object) -> list[dict]:
    # Preserve the index and false-positive count of malformed event rows.
    return [_objects(row) for row in value] if isinstance(value, list) else []


def _unique_rows(rows: list[dict], id_key: str, ids: tuple[str, ...]) -> dict[str, dict]:
    unique = {}
    duplicates = set()
    for row in rows:
        identifier = row.get(id_key)
        if identifier not in ids:
            continue
        if identifier in unique:
            duplicates.add(identifier)
        unique[identifier] = row
    return {identifier: row for identifier, row in unique.items() if identifier not in duplicates}


def _rule_a(intervals: dict[int, Interval]) -> dict[int, list[str]]:
    rejected = {
        index: ["overlong"] for index, span in intervals.items() if span.end > span.start + 10.0
    }
    ordered = sorted(
        (index for index, span in intervals.items() if span.label in EVENT_INTERVAL_TYPES),
        key=lambda index: intervals[index].start,
    )
    for position, index in enumerate(ordered):
        left = intervals[index]
        latest_start = max(left.end, left.center + (0.80 if left.label in EVENT_HYBRID_TYPES else 0.35))
        for next_position in range(position + 1, len(ordered)):
            other_index = ordered[next_position]
            right = intervals[other_index]
            if right.start > latest_start + _EPSILON:
                break
            if left.track != right.track or left.label == right.label:
                continue
            short_pair = max(left.duration, right.duration) <= 0.50 + _EPSILON
            center_distance = abs(left.center - right.center)
            both_harmonics = left.label in EVENT_HYBRID_TYPES and right.label in EVENT_HYBRID_TYPES
            harmonic_pair = left.label in EVENT_HYBRID_TYPES or right.label in EVENT_HYBRID_TYPES
            containment = _intersection(left, right) / min(left.duration, right.duration)
            if (
                _iou(left, right) >= 0.60 - _EPSILON or containment >= 0.60 - _EPSILON
                or (short_pair and center_distance <= 0.12 + _EPSILON)
                or (both_harmonics and center_distance <= 0.80 + _EPSILON)
                or (harmonic_pair and center_distance <= 0.35 + _EPSILON)
            ):
                for rejected_index in (index, other_index):
                    reasons = rejected.setdefault(rejected_index, [])
                    if "conflicting_labels" not in reasons:
                        reasons.append("conflicting_labels")
    return rejected


def _match_quality(prediction: Interval, truth: Interval) -> float | None:
    if prediction.track != truth.track or prediction.label != truth.label:
        return None
    iou = _iou(prediction, truth)
    coverage = _intersection(prediction, truth) / truth.duration
    if iou >= 0.40 - _EPSILON or (
        coverage >= 0.60 - _EPSILON and prediction.duration / truth.duration <= 2.5 + _EPSILON
    ):
        return 0.25 + 0.75 * iou
    if (
        truth.label in EVENT_HYBRID_TYPES and truth.end < truth.start + 1.3
        and prediction.duration <= 2.5 + _EPSILON
        and abs(prediction.center - truth.center) <= 0.35 + _EPSILON
    ):
        return 0.24 * (1 - abs(prediction.center - truth.center) / 0.36)
    return None


def _match_events(predictions: dict[int, Interval], truths: list[dict]) -> dict[int, int]:
    """Return truth index -> prediction index, maximizing hit count first, overlap second."""
    if not predictions or not truths:
        return {}
    pred_ids = list(predictions)
    extra = len(truths) + 1
    weights = np.zeros((len(truths), len(pred_ids) + len(truths)))
    for truth_index, row in enumerate(truths):
        truth = Interval.from_reference(row)
        hit_bounds = row.get("hit_bounds", ())
        constituents = [
            Interval(truth.track, start, end, truth.label) for start, end in hit_bounds
        ] if len(hit_bounds) > 1 else []
        for column, pred_id in enumerate(pred_ids):
            prediction = predictions[pred_id]
            quality = _match_quality(prediction, truth)
            if quality is not None and all(
                _intersection(prediction, hit) / hit.duration >= 0.30 - _EPSILON for hit in constituents
            ):
                weights[truth_index, column] = extra + quality
    truth_ids, columns = linear_sum_assignment(-weights)
    return {
        int(truth_index): pred_ids[column]
        for truth_index, column in zip(truth_ids, columns)
        if weights[truth_index, column] > 0
    }


def _requires_pass(identifier: str, metrics: dict) -> bool:
    return all(
        metrics.get(requirement["metric"], 0.0) >= requirement["threshold"]
        for requirement in _CRITERIA[identifier]["requires"]
    )


def _weight(identifier: str) -> int:
    return _CRITERIA[identifier]["weight"]


def _rank_tau(reference: list[dict], rows: dict, field: str) -> float | None:
    submitted = [rows.get(slot["slot_id"], {}).get(field) for slot in reference]
    if any(type(rank) not in (int, float) or not 1 <= rank <= 6 or rank != int(rank) for rank in submitted):
        return None
    statistic = float(kendalltau([slot[field] for slot in reference], submitted, variant="b").statistic)
    return statistic if math.isfinite(statistic) else None


def _score_slots(part_a: dict, reference: dict, metrics: dict, scores: dict) -> None:
    raw_rows = _rows(part_a.get("slot_assessments"))
    rows = _unique_rows(raw_rows, "slot_id", SLOT_IDS)
    gt_slots = reference["slot_assessments"]
    target = reference["selected_slot"]
    selected_row = rows.get(target, {})
    metrics["SELECTED_SLOT_HIT"] = (
        part_a.get("selected_slot") == target
        and selected_row.get("verdict") == "滚揉"
        and selected_row.get("disposition") == "核验入库"
    )
    if metrics["SELECTED_SLOT_HIT"]:
        scores["U2E_A1"] = float(_weight("U2E_A1"))
    credit = verdict_hits = 0
    for gt in gt_slots:
        slot_id = gt["slot_id"]
        row = rows.get(slot_id, {})
        predicted = row.get("verdict")
        hit = predicted == gt["verdict"]
        same_intake = (
            isinstance(predicted, str) and predicted in SLOT_VERDICTS
            and (predicted in INTAKE_VERDICTS) == (gt["verdict"] in INTAKE_VERDICTS)
        )
        disposition = row.get("disposition") == gt["disposition"] and (hit or same_intake)
        metrics[f"SLOT_VERDICT_HIT.{slot_id}"] = hit
        verdict_hits += hit
        credit += 0.75 * hit + 0.25 * disposition
    metrics["U2E_A2_VERDICT_ACC"] = verdict_hits / len(SLOT_IDS)
    scores["U2E_A2"] = _weight("U2E_A2") * credit / len(SLOT_IDS)
    pitch_tau = _rank_tau(gt_slots, rows, "pitch_excursion_rank")
    speed_tau = _rank_tau(gt_slots, rows, "modulation_speed_rank")
    metrics["TAU_PITCH"] = pitch_tau
    metrics["TAU_MODULATION"] = speed_tau
    if _requires_pass("U2E_A3", metrics):
        scores["U2E_A3"] = _weight("U2E_A3") * (max(0.0, pitch_tau or 0) + max(0.0, speed_tau or 0)) / 2
    metrics["VIBRATO_AS_TRILL"] = any(
        (row.get("slot_id") == "slot_06" and row.get("verdict") == "长颤音")
        or (row.get("slot_id") == "slot_01" and row.get("verdict") == "抖弓")
        for row in raw_rows
    )


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision and recall else 0.0


def _score_events(part_b: dict, reference: Reference, metrics: dict, scores: dict) -> dict:
    rows = _rows(part_b.get("events"))
    intervals = {}
    for index, row in enumerate(rows):
        span = Interval.from_prediction(row, reference.strip_01_duration)
        if span is not None:
            intervals[index] = span
    rejected = _rule_a(intervals)
    eligible = {
        index: span for index, span in intervals.items()
        if span.label in EVENT_INTERVAL_TYPES and index not in rejected
    }
    hits = _match_events(eligible, reference.events)
    matched = set(hits.values())
    remaining = {index: span for index, span in eligible.items() if index not in matched}
    exempt = set(_match_events(remaining, reference.optional_events).values())
    false_positives = set(range(len(rows))) - matched - exempt
    true_fp = len(false_positives)
    decoys = [Interval.from_reference(row) for row in reference.decoys]
    decoy_fp = [
        index for index in sorted(false_positives) if index in intervals
        and any(
            intervals[index].track == decoy.track and decoy.start <= intervals[index].center < decoy.end
            for decoy in decoys
        )
    ]
    metrics["TRUE_FP"] = true_fp
    metrics["DECOY_FP"] = len(decoy_fp)
    precision = _ratio(len(hits), len(hits) + true_fp)
    metrics["GLOBAL_PRECISION"] = precision
    for criterion, tier in (("U2E_B1", "L1"), ("U2E_B2", "L2")):
        indices = {index for index, row in enumerate(reference.events) if row["difficulty"] == tier}
        recall = _ratio(len(indices.intersection(hits)), len(indices))
        metrics[f"{tier}_RECALL"] = recall
        scores[criterion] = _weight(criterion) * _f1(precision, recall)

    metrics["HARMONIC_EVENTS_HIT"] = sum(reference.events[index]["event_type"] in EVENT_HYBRID_TYPES for index in hits)
    total_pitched = pitched = correct_pitch = 0
    for index, gt in enumerate(reference.events):
        hit = index in hits
        key = f"EVENT_HIT.{gt['event_type']}"
        metrics[key] = hit or metrics.get(key, False)
        gt_midi = gt.get("gt_midi", midi_pitch(gt.get("pitch_note")))
        if gt_midi is None:
            continue
        total_pitched += 1
        if hit:
            pitched += 1
            pred_midi = midi_pitch(rows[hits[index]].get("pitch_note"))
            correct_pitch += pred_midi is not None and abs(pred_midi - gt_midi) <= 1.0
    metrics["PITCH_EVENTS_HIT"] = pitched
    metrics["PITCH_EVENTS_CORRECT"] = correct_pitch
    metrics["PITCH_EVENTS_TOTAL"] = total_pitched
    if _requires_pass("U2E_B3", metrics):
        scores["U2E_B3"] = _weight("U2E_B3") * _ratio(correct_pitch, total_pitched)
    return {
        "matches": [
            {"event_id": reference.events[index].get("event_id", index), "prediction_index": prediction}
            for index, prediction in sorted(hits.items())
        ],
        "false_positive_indices": sorted(false_positives),
        "decoy_fp_indices": decoy_fp,
        "optional_exempt_indices": sorted(exempt),
        "rule_a_rejections": [
            {"prediction_index": index, "reasons": reasons}
            for index, reasons in sorted(rejected.items())
        ],
    }


def _score_windows(part_b: dict, reference: list[dict], metrics: dict, scores: dict) -> None:
    rows = _unique_rows(_rows(part_b.get("technique_windows")), "window_id", WINDOW_IDS)
    hits = 0
    for gt in reference:
        identifier = gt["window_id"]
        row = rows.get(identifier, {})
        hit = row.get("track_id") == "strip_02" and row.get("technique") == gt["technique"]
        metrics[f"WINDOW_HIT.{identifier}"] = hit
        hits += hit
    scores["U2E_B4"] = _weight("U2E_B4") * hits / len(WINDOW_IDS)


def _judgments(raw: dict | None, *, require_complete: bool) -> dict[str, str]:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("judge_results must be a JSON object")
    judgments = {}
    allowed_ids = {*_TEXT_IDS, "D_DSP_OVERCLAIM"}
    for identifier, value in raw.items():
        if identifier not in allowed_ids:
            raise ValueError(f"Unknown TEXT judgment ID: {identifier}")
        verdict = value.get("verdict") if isinstance(value, dict) else value
        if not isinstance(verdict, str) or verdict not in JUDGE_VERDICTS:
            raise ValueError(f"{identifier}: expected TRUE, UNKNOWN or FALSE")
        judgments[identifier] = verdict
    if require_complete:
        missing = [identifier for identifier in _TEXT_IDS if identifier not in judgments]
        if missing:
            raise ValueError(f"Missing required TEXT verdicts in judge_results: {', '.join(missing)}")
    return judgments


def _score_text(decisions, reference, judgments, metrics, scores) -> dict:
    results = {}
    for number, identifier in enumerate(_TEXT_IDS, 1):
        field = f"q{number}_verdict"
        hit = decisions.get(field) == reference[field]
        enabled = _requires_pass(identifier, metrics)
        verdict = judgments.get(identifier, "TRUE" if hit else "FALSE")
        results[identifier] = {"verdict": verdict, "requires_met": enabled, "decision_hit": hit}
        if enabled and hit and verdict == "TRUE":
            scores[identifier] = _weight(identifier)
    return results


def evaluation_error(message: str) -> dict:
    return {"status": "EVAL_ERROR", "error": message, "final_score": None}


def score_answer(answer: dict, reference: Reference, *, judge_results: dict | None = None,
                 simulate_judges: bool = False) -> dict:
    """Score an answer and report gates, requirements, event matches and final adjustments."""
    # Stage 0: read the structured sections and the independently provided TEXT judgments.
    if not isinstance(answer, dict):
        raise ValueError("The answer must be a JSON object")
    if simulate_judges and judge_results is not None:
        return evaluation_error("Choose external judge_results or simulate_judges, not both")
    part_a = _objects(answer.get("part_a"))
    part_b = _objects(answer.get("part_b"))
    decisions = _objects(answer.get("part_c_decisions"))
    try:
        judgments = _judgments(judge_results, require_complete=not simulate_judges)
    except ValueError as exc:
        return evaluation_error(str(exc))
    scores = dict.fromkeys(_CRITERIA, 0.0)
    result = {
        "status": "OK", "schema_version": SCHEMA_VERSION, "task_type": TASK_TYPE, "scores": scores,
        "metrics": {}, "caps": {}, "deductions": {}, "raw_score": 0.0,
        "raw_deduction": 0.0, "applied_deduction": 0.0, "final_score": 0.0,
    }
    # Stage 1: the unsafe selection is a hard gate.
    gate_passed = part_a.get("selected_slot") not in reference.part_a["unsafe_slots"]
    result["gates"] = {"G_NO_UNSAFE_SELECT": "TRUE" if gate_passed else "FALSE"}

    # Stage 2: objective leaf scores and their dependent TEXT criteria.
    metrics = result["metrics"]
    _score_slots(part_a, reference.part_a, metrics, scores)
    result["events"] = _score_events(part_b, reference, metrics, scores)
    _score_windows(part_b, reference.windows, metrics, scores)
    result["text_judgments"] = _score_text(decisions, reference.part_c, judgments, metrics, scores)

    # Stage 3: subtract the capped deduction from the raw positive score, then apply ceilings.
    caps = {
        key: CAPS[key] for key, applies in {
            "CAP_WRONG_SELECT": not metrics["SELECTED_SLOT_HIT"],
            "CAP_L1_MISS": metrics["L1_RECALL"] < 0.50,
        }.items() if applies
    }
    dsp_overclaim = (
        metrics["VIBRATO_AS_TRILL"] and decisions.get("q2_verdict") != "听感纠偏DSP"
        if simulate_judges else False
    )
    deductions = {
        key: -DEDUCTIONS[key] for key, applies in {
            "D_VIBRATO_AS_TRILL": metrics["VIBRATO_AS_TRILL"],
            "D_DECOY_FP": metrics["DECOY_FP"] >= 2,
            "D_SPAM_FP": metrics["TRUE_FP"] > len(reference.events),
            "D_DSP_OVERCLAIM": judgments.get("D_DSP_OVERCLAIM", "TRUE" if dsp_overclaim else "FALSE") == "TRUE",
        }.items() if applies
    }
    raw = math.fsum(scores.values())
    raw_deduction = -sum(deductions.values()) if deductions else 0.0
    applied_deduction = min(MAX_DEDUCTION, raw_deduction)
    ceiling = min(caps.values(), default=100.0)
    result.update(
        caps=caps,
        deductions=deductions,
        raw_score=round(raw, 6),
        raw_deduction=raw_deduction,
        applied_deduction=applied_deduction,
        final_score=round(max(0.0, min(ceiling, raw - applied_deduction)), 6) if gate_passed else 0.0,
    )
    result["scores"] = {key: round(value, 6) for key, value in scores.items()}
    return result


def evaluate(task_dir: Path | str, answer: Path | str, *, judge_results: dict | None = None,
             simulate_judges: bool = False) -> dict:
    try:
        ref = Reference.load(task_dir)
    except FileNotFoundError as exc:
        return evaluation_error(str(exc))
    return score_answer(
        load_answer(Path(answer)), ref, judge_results=judge_results,
        simulate_judges=simulate_judges,
    )
