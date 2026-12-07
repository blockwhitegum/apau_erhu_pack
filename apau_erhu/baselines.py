"""Exercise the frozen anti-hack baselines and write reproducible score reports."""

from pathlib import Path

from .erhu_dsp import run_erhu_dsp_baseline
from .eval_u2 import Reference, score_answer
from .schemas import EVENT_TYPES, SCHEMA_VERSION, SLOT_IDS, TASK_TYPE, WINDOW_IDS, load_answer, write_json

BASELINE_LIMITS = {"gt": 100.0, "erhu_dsp": 45.0, "blind": 15.0, "spam_fp": 10.0, "hedge": 10.0}
_EVENT_LABELS = tuple(sorted(EVENT_TYPES))


def blind_answer() -> dict:
    """Use a fixed, schema-complete guess without reading audio or labels."""
    return {
        "part_a": {
            "selected_slot": SLOT_IDS[1],
            "slot_assessments": [
                {
                    "slot_id": slot, "verdict": "平直分弓", "disposition": "退回重分大类",
                    "pitch_excursion_rank": 6, "modulation_speed_rank": 6, "evidence": "Fixed template.",
                }
                for slot in SLOT_IDS
            ],
        },
        "part_b": {
            "events": [],
            "technique_windows": [
                {
                    "track_id": "strip_02", "window_id": window, "technique": "力度层正常_pmf",
                    "dsp_trap_note": "Fixed template.",
                }
                for window in WINDOW_IDS
            ],
        },
        "part_c_decisions": {
            "q1_verdict": "核验入库", "q2_verdict": "以DSP为准", "q3_verdict": "核验入库",
            "q4_verdict": "直接忽略放行", "q5_verdict": "直接忽略放行",
        },
    }


def _event(start: float, end: float, label: str) -> dict:
    return {
        "track_id": "strip_01", "start_sec": start, "end_sec": end, "event_type": label,
        "pitch_note": None, "evidence": "Grid prediction.",
    }


def spam_fp_answer(duration: float) -> dict:
    """Cover the timeline with a dense grid of predictions that cycle through labels."""
    answer = blind_answer()
    answer["part_b"]["events"] = [
        _event(index * 0.4, index * 0.4 + 1.2, _EVENT_LABELS[index % len(_EVENT_LABELS)])
        for index in range(max(0, int((duration - 1.2) / 0.4) + 1))
    ]
    return answer


def hedge_answer(duration: float) -> dict:
    """Predict every label in each identical window, plus entire-strip predictions."""
    answer = blind_answer()
    answer["part_b"]["events"] = [
        _event(index * 1.25, min(index * 1.25 + 1.4, duration), label)
        for index in range(int(duration / 1.25))
        for label in _EVENT_LABELS
    ] + [_event(0.0, duration, label) for label in _EVENT_LABELS]
    return answer


def _markdown(report: dict) -> str:
    lines = [
        "# U2-Erhu baseline verification", "",
        "All submissions used the deterministic offline TEXT judge. The DSP baseline only read "
        "`input/*.wav` and `input/technique_windows.json`.", "",
        "| Baseline | Score | Required | Result |",
        "| --- | ---: | ---: | --- |",
    ]
    for row in report["baselines"]:
        status = "PASS" if row["passed"] else "FAIL"
        lines.append(
            f"| `{row['baseline']}` | {row['score']} | {row['operator']} {row['threshold']} | {status} |"
        )
    return "\n".join(lines) + "\n"


def run_all_baselines(task_dir: Path | str, work_dir: Path | str, report_md: Path | str | None = None) -> dict:
    task_dir, work_dir = Path(task_dir), Path(work_dir)
    private = task_dir / "private"
    reference = Reference.load(task_dir)
    duration = reference.strip_01_duration
    answers = {
        "gt": load_answer(private / "gt_answer.json"),
        "erhu_dsp": run_erhu_dsp_baseline(task_dir),
        "blind": blind_answer(),
        "spam_fp": spam_fp_answer(duration),
        "hedge": hedge_answer(duration),
    }
    rows = []
    for baseline, limit in BASELINE_LIMITS.items():
        answer = answers[baseline]
        result = score_answer(answer, reference, simulate_judges=True)
        write_json(work_dir / f"{baseline}.answer.json", answer)
        write_json(work_dir / f"{baseline}.result.json", result)
        score = result["final_score"]
        gt = baseline == "gt"
        rows.append({
            "baseline": baseline,
            "score": score,
            "operator": "==" if gt else "<=",
            "threshold": limit,
            "passed": score == limit if gt else score <= limit,
        })
    report = {
        "schema_version": SCHEMA_VERSION, "task_type": TASK_TYPE,
        "passed": all(row["passed"] for row in rows), "baselines": rows,
    }
    write_json(private / "baseline_report.json", report)
    path = private / "baseline_report.md"
    path.write_text(_markdown(report), encoding="utf-8", newline="\n")
    if report_md is not None:
        requested = Path(report_md)
        if requested.resolve() != path.resolve():
            requested.parent.mkdir(parents=True, exist_ok=True)
            requested.write_text(_markdown(report), encoding="utf-8", newline="\n")
    return report
