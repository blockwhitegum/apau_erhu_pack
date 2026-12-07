import copy
import io
import json
import re
import shutil
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf

from apau_erhu.audio_ops import SAMPLE_RATE, WAV_NAMES, amplitude, check_task_audio, dbfs, fade_edges, load_clip, rms
from apau_erhu.baselines import BASELINE_LIMITS, run_all_baselines
from apau_erhu.build_u2_task import SOURCE_PREFIX, STRIP_01, STRIP_02, required_sources
from apau_erhu.cli import main
from apau_erhu.erhu_dsp import _audible_regions, _infer_window, _slot_label, analyze_clip, f0_track, run_erhu_dsp_baseline
from apau_erhu.eval_u2 import Interval, Reference, _match_quality, _rule_a, score_answer
from apau_erhu.fetch_erhupt import RangeZipReader, _read_exact, _verified_member, fetch_assets
from apau_erhu.schemas import (
    EVENT_HYBRID_TYPES, EVENT_INTERVAL_TYPES, EVENT_TYPES, SCHEMA_VERSION, SLOT_IDS, SLOT_VERDICTS, WINDOW_IDS,
    answer_contract, build_rubric, midi_pitch, parse_answer, read_json, write_json,
)

WORKSPACE = Path(__file__).resolve().parents[1]
SOURCE = WORKSPACE / "staging_erhupt"
TRUE_JUDGMENTS = {f"U2E_C{number}": "TRUE" for number in range(1, 6)}


def setUpModule():
    global _scratch, TEMP, TASK, REFERENCE, GOLD
    _scratch = tempfile.TemporaryDirectory(dir=WORKSPACE, prefix=".u2-erhu-test-")
    unittest.addModuleCleanup(_scratch.cleanup)
    TEMP = Path(_scratch.name)
    TASK = TEMP / "u2_erhu_qa"
    output = io.StringIO()
    with redirect_stdout(output), redirect_stderr(output):
        code = main(["build-task", "--source-root", str(SOURCE), "--task-dir", str(TASK)])
    if code:
        raise RuntimeError(output.getvalue())
    REFERENCE = Reference.load(TASK)
    GOLD = read_json(TASK / "private" / "gt_answer.json")


def event(start, end, label="自然泛音"):
    return {
        "track_id": "strip_01", "start_sec": start, "end_sec": end,
        "event_type": label, "pitch_note": None, "evidence": "",
    }


def astra_slot_label(features):
    """Replace the wide-motion branch with Astra's FM-rate rule."""
    if features.f0_span_cents >= 160:
        return "宽幅压滑揉" if features.fm_rate_hz < 6 else "长颤音"
    return _slot_label(features)


class SchemaTests(unittest.TestCase):
    def test_json_and_final_markdown_json_block(self):
        source = '{"part_a": {}, "part_b": {}, "part_c_decisions": {}}'
        parsed = parse_answer(source)
        markdown = f"说明\r\n```text\r\n定量结果\r\n```\r\n## 定量结果：\r\n\r\n```json\r\n{source}\r\n```\r\n"
        self.assertEqual(parsed, parse_answer("\ufeff" + markdown))
        with self.assertRaises(ValueError):
            parse_answer(markdown + "后记")
        with self.assertRaises(ValueError):
            parse_answer(f"```json\n{source}\n```")
        with self.assertRaises(ValueError):
            parse_answer("## 定量结果\n```json\n{}")

    def test_invalid_json_cannot_hedge_or_encode_non_finite_times(self):
        for text in ('{"x": 1, "x": 2}', '{"n": NaN}', '{"n": Infinity}', '{"n": 1e1000}', "[]"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_answer(text)

    def test_contract_and_rubric(self):
        contract = answer_contract()
        self.assertEqual(contract, read_json(TASK / "input" / "answer_contract.json"))
        self.assertEqual(contract["x-answer-filename"], "u2_erhu_diagnosis.json")
        self.assertEqual(set(contract["required"]), {"part_a", "part_b", "part_c_decisions"})
        rationales = contract["properties"]["part_c_rationales"]
        self.assertEqual(rationales["type"], "object")
        self.assertEqual(rationales["properties"], {f"q{i}": {"type": "string"} for i in range(1, 6)})
        self.assertEqual(set(GOLD["part_c_rationales"]), set(rationales["properties"]))
        contract_a = contract["properties"]["part_a"]["properties"]
        self.assertEqual(tuple(contract_a["selected_slot"]["enum"]), SLOT_IDS)
        self.assertEqual(contract_a["slot_assessments"]["minItems"], 6)
        contract_b = contract["properties"]["part_b"]["properties"]
        self.assertEqual(contract_b["technique_windows"]["maxItems"], 4)
        self.assertEqual(EVENT_INTERVAL_TYPES, EVENT_TYPES)
        self.assertEqual(EVENT_HYBRID_TYPES, {"自然泛音", "人工泛音"})
        rubric = build_rubric()
        self.assertEqual(rubric, read_json(TASK / "rubric.json"))
        self.assertEqual((TASK / "rubric.json").read_bytes(), (TASK / "private" / "rubric.json").read_bytes())
        self.assertEqual(rubric["schema_version"], SCHEMA_VERSION)
        self.assertEqual([parent["id"] for parent in rubric["parents"]], ["U2E_A", "U2E_B", "U2E_C"])
        self.assertEqual([child["weight"] for parent in rubric["parents"] for child in parent["children"]],
                         [15, 15, 10, 10, 10, 5, 5, 6, 6, 6, 6, 6])
        self.assertEqual(rubric["gates"][0]["gate_eval"], "verdict")
        self.assertEqual(rubric["deductions"]["max_deduction"], 20.0)
        for number, item in enumerate(rubric["parents"][2]["children"], 1):
            with self.subTest(item=item["id"]):
                self.assertEqual(item["route"], "TEXT")
                self.assertEqual(item["gt"], GOLD["part_c_decisions"][f"q{number}_verdict"])
                for key in ("pass", "fail", "evidence_anchor"):
                    self.assertIsInstance(item[key], str)
                    self.assertTrue(item[key].strip())
        q4_anchor = rubric["parents"][2]["children"][3]["evidence_anchor"]
        for cue in ("弓压", "弓速", "触弦点"):
            self.assertIn(cue, q4_anchor)

    def test_midi_notes_accidentals_and_range(self):
        for note, midi in (("A5", 81), ("F#6", 90), ("Gb6", 90), ("G♭6", 90), ("E4", 64),
                           ("C-1", 0), ("G9", 127)):
            self.assertEqual(midi_pitch(note), midi)
        for note in (None, "", "E4/E5", 64, "H5", "C#10", "G#9", "Cb-1"):
            self.assertIsNone(midi_pitch(note))


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.answer = copy.deepcopy(GOLD)

    def score(self, *, simulate=None, judge_results=None, reference=None):
        if simulate is None:
            simulate = judge_results is None
        return score_answer(self.answer, reference or REFERENCE,
                            simulate_judges=simulate, judge_results=judge_results)

    def test_gold_and_unsafe_gate(self):
        gold = self.score()
        self.assertEqual((gold["status"], gold["final_score"]), ("OK", 100.0))
        self.answer["part_a"]["slot_assessments"][5]["verdict"] = "长颤音"
        self.answer["part_a"]["selected_slot"] = "slot_02"
        pre_gate = self.score()
        self.assertGreater(pre_gate["raw_score"], 0)
        self.assertTrue(pre_gate["events"]["matches"])
        self.assertEqual(pre_gate["deductions"], {"D_VIBRATO_AS_TRILL": -10.0})
        for unsafe in ("slot_01", "slot_03", "slot_05"):
            with self.subTest(unsafe=unsafe):
                self.answer["part_a"]["selected_slot"] = unsafe
                result = self.score()
                self.assertEqual(result["gates"], {"G_NO_UNSAFE_SELECT": "FALSE"})
                self.assertEqual(result["status"], "OK")
                self.assertEqual(result["final_score"], 0.0)
                for key in ("scores", "raw_score", "metrics", "events", "deductions", "caps"):
                    self.assertEqual(result[key], pre_gate[key], key)

    def test_caps_apply_after_objective_scoring(self):
        self.answer["part_a"]["selected_slot"] = "slot_02"
        result = self.score()
        self.assertEqual(result["caps"], {"CAP_WRONG_SELECT": 55.0})
        self.assertEqual(result["final_score"], 55.0)
        self.answer["part_b"]["events"] = [
            row for row in self.answer["part_b"]["events"] if row["event_type"] not in ("滑音", "马嘶效声")
        ]
        result = self.score()
        self.assertEqual(result["caps"], {"CAP_WRONG_SELECT": 55.0, "CAP_L1_MISS": 45.0})
        self.assertEqual(result["final_score"], 45.0)

    def test_disposition_same_intake_direction_and_duplicate_slot(self):
        slots = self.answer["part_a"]["slot_assessments"]
        slots[0]["verdict"] = "长颤音"
        slots[1]["verdict"] = "平直分弓"
        result = self.score()
        self.assertEqual(result["scores"]["U2E_A2"], 4 * 2.5 + 0.25 * 2.5)
        slots.append(copy.deepcopy(slots[3]))
        result = self.score()
        self.assertFalse(result["metrics"]["SLOT_VERDICT_HIT.slot_04"])
        self.assertEqual(result["scores"]["U2E_A3"], 0.0)
        self.assertEqual(result["scores"]["U2E_A1"], 0.0)

    def test_selected_slot_must_have_consistent_verdict_and_disposition(self):
        for field, value in (("verdict", "迟揉"), ("disposition", "更正子类入库")):
            with self.subTest(field=field):
                self.answer = copy.deepcopy(GOLD)
                self.assertEqual(self.answer["part_a"]["selected_slot"], "slot_04")
                self.answer["part_a"]["slot_assessments"][3][field] = value
                result = self.score()
                self.assertEqual(result["scores"]["U2E_A1"], 0.0)
                self.assertFalse(result["metrics"]["SELECTED_SLOT_HIT"])
                self.assertEqual(result["caps"], {"CAP_WRONG_SELECT": 55.0})
                self.assertEqual(result["final_score"], 55.0)

    def test_duplicate_slots_do_not_hide_vibrato_deduction(self):
        for index, verdict in ((0, "抖弓"), (5, "长颤音")):
            for insertion_point in (0, 6):
                with self.subTest(slot=index, insertion_point=insertion_point):
                    self.answer = copy.deepcopy(GOLD)
                    slots = self.answer["part_a"]["slot_assessments"]
                    wrong = {**slots[index], "verdict": verdict}
                    slots.insert(insertion_point, wrong)
                    result = self.score()
                    self.assertTrue(result["metrics"]["VIBRATO_AS_TRILL"])
                    self.assertEqual(result["deductions"]["D_VIBRATO_AS_TRILL"], -10.0)

    def test_kendall_tau_b_ties_negative_floor_and_requires_boundary(self):
        rows = self.answer["part_a"]["slot_assessments"]
        result = self.score()
        self.assertAlmostEqual(result["metrics"]["TAU_PITCH"], 1.0)
        self.assertAlmostEqual(result["metrics"]["TAU_MODULATION"], 1.0)
        for row in rows:
            row["modulation_speed_rank"] = 7 - row["modulation_speed_rank"]
        self.assertEqual(self.score()["scores"]["U2E_A3"], 5.0)
        for row in rows[:3]:
            row["verdict"] = "非法词表"
        self.assertEqual(self.score()["scores"]["U2E_A3"], 5.0)
        rows[3]["verdict"] = "非法词表"
        result = self.score()
        self.assertAlmostEqual(result["metrics"]["U2E_A2_VERDICT_ACC"], 2 / 6)
        self.assertEqual(result["scores"]["U2E_A3"], 0.0)

    def test_ranks_accept_only_mathematical_integers_in_range(self):
        rows = self.answer["part_a"]["slot_assessments"]
        for row in rows:
            for field in ("pitch_excursion_rank", "modulation_speed_rank"):
                row[field] = float(row[field])
        self.assertEqual(self.score()["scores"]["U2E_A3"], 10.0)
        for field, metric in (("pitch_excursion_rank", "TAU_PITCH"), ("modulation_speed_rank", "TAU_MODULATION")):
            original = rows[4][field]
            for rank in (1.5, True, "1", 0, 7.0, float("nan"), float("inf")):
                with self.subTest(field=field, rank=rank):
                    rows[4][field] = rank
                    result = self.score()
                    self.assertIsNone(result["metrics"][metric])
                    self.assertEqual(result["scores"]["U2E_A3"], 5.0)
            rows[4][field] = original

    def test_interval_coverage_and_harmonic_hybrid_thresholds(self):
        gt = Interval("strip_01", 0, 2, "滑音")
        self.assertIsNotNone(_match_quality(Interval("strip_01", 0.8, 4, "滑音"), gt))
        self.assertIsNone(_match_quality(Interval("strip_01", 0.8, 6, "滑音"), gt))
        self.assertIsNotNone(_match_quality(Interval("strip_01", 0, 5, "滑音"), gt))
        short_gt = Interval("strip_01", 0, 1, "人工泛音")
        self.assertIsNotNone(_match_quality(Interval("strip_01", 0.80, 0.90, "人工泛音"), short_gt))
        self.assertIsNone(_match_quality(Interval("strip_01", 0.81, 0.91, "人工泛音"), short_gt))
        long_gt = Interval("strip_01", 0, 1.3, "人工泛音")
        self.assertIsNone(_match_quality(Interval("strip_01", 0.6, 0.7, "人工泛音"), long_gt))

    def test_groups_require_the_overall_match_and_each_constituent_hit(self):
        for label in ("大击弓", "垫弓"):
            gt = next(row for row in REFERENCE.events if row["event_type"] == label)
            (first_start, first_end), (last_start, last_end) = gt["hit_bounds"]
            truth = Interval.from_reference(gt)
            first_hit_only = Interval("strip_01", first_start, first_end, label)
            self.assertIsNotNone(_match_quality(first_hit_only, truth))
            boundary = last_start + 0.30 * (last_end - last_start)
            for start, end, matches in (
                (first_start, first_end, False),
                (first_start, boundary - 0.001, False),
                (first_start, boundary, True),
                (first_end - 0.30 * (first_end - first_start), boundary, False),
                (first_start, last_end, True),
            ):
                with self.subTest(label=label, start=start, end=end):
                    self.answer["part_b"]["events"] = [event(start, end, label)]
                    result = self.score()
                    self.assertEqual(result["metrics"][f"EVENT_HIT.{label}"], matches)
                    self.assertEqual(result["events"]["false_positive_indices"], [] if matches else [0])

    def test_rule_a_boundaries(self):
        spans = {
            0: Interval("strip_01", 0, 0.8, "自然泛音"),
            1: Interval("strip_01", 0.2, 1.0, "人工泛音"),
            2: Interval("strip_01", 2, 2.08, "大击弓"),
            3: Interval("strip_01", 2.10, 2.22, "垫弓"),
            4: Interval("strip_01", 5, 15, "滑音"),
            5: Interval("strip_01", 20, 30.0001, "滑音"),
            6: Interval("strip_01", 33, 33.51, "大击弓"),
            7: Interval("strip_01", 33.2, 33.3, "垫弓"),
            8: Interval("strip_01", 40, 40.06, "自然泛音"),
            9: Interval("strip_01", 40.35, 40.41, "滑音"),
            10: Interval("strip_01", 42, 42.06, "自然泛音"),
            11: Interval("strip_01", 42.350001, 42.410001, "滑音"),
            12: Interval("strip_01", 44, 45, "自然泛音"),
            13: Interval("strip_02", 44, 45, "人工泛音"),
        }
        result = _rule_a(spans)
        self.assertEqual(set(result), {0, 1, 2, 3, 5, 6, 7, 8, 9})
        self.assertEqual(result[5], ["overlong"])
        self.assertEqual(result[0], ["conflicting_labels"])
        self.assertEqual(result[2], ["conflicting_labels"])

    def test_nested_harmonics_at_same_center_are_both_false_positives(self):
        natural = self.answer["part_b"]["events"][0]
        middle = (natural["start_sec"] + natural["end_sec"]) / 2
        self.answer["part_b"]["events"] = [
            event(middle - 1, middle + 1, "自然泛音"),
            event(middle - 0.05, middle + 0.05, "人工泛音"),
        ]
        result = self.score()
        self.assertEqual(result["events"]["matches"], [])
        self.assertEqual(result["events"]["false_positive_indices"], [0, 1])
        self.assertEqual(result["events"]["rule_a_rejections"], [
            {"prediction_index": index, "reasons": ["conflicting_labels"]} for index in (0, 1)
        ])

    def test_offset_same_unit_harmonics_within_0_80s_are_both_rejected(self):
        natural = self.answer["part_b"]["events"][0]
        middle = (natural["start_sec"] + natural["end_sec"]) / 2
        self.answer["part_b"]["events"] = [
            event(middle - 0.30, middle - 0.20, "自然泛音"),
            event(middle + 0.20, middle + 0.30, "人工泛音"),
        ]
        result = self.score()
        self.assertEqual(result["events"]["matches"], [])
        self.assertEqual(result["events"]["false_positive_indices"], [0, 1])
        self.assertEqual(
            {row["prediction_index"] for row in result["events"]["rule_a_rejections"]},
            {0, 1},
        )

    def test_python_api_rejects_mixed_simulate_and_judge_results_and_missing_events_json(self):
        mixed = score_answer(self.answer, REFERENCE, simulate_judges=True,
                             judge_results={f"U2E_C{i}": "TRUE" for i in range(1, 6)})
        self.assertEqual((mixed["status"], mixed["final_score"]), ("EVAL_ERROR", None))
        with tempfile.TemporaryDirectory(dir=WORKSPACE) as tmp:
            broken = Path(tmp) / "broken_task"
            shutil.copytree(TASK, broken)
            (broken / "private" / "part_b_events_gt.json").unlink()
            with self.assertRaises(FileNotFoundError):
                Reference.load(broken)

    def test_hedged_predictions_both_count_as_fp(self):
        rows = self.answer["part_b"]["events"]
        original = copy.deepcopy(rows[1])
        original["event_type"] = "垫弓"
        rows.extend([original, event(0.0, 20.0)])
        result = self.score()
        self.assertEqual(result["events"]["false_positive_indices"], [1, 2, 3, 6, 7])
        self.assertEqual(result["metrics"]["L1_RECALL"], 1 / 3)
        self.assertEqual(
            {row["prediction_index"] for row in result["events"]["rule_a_rejections"]}, {1, 2, 3, 6, 7}
        )

    def test_global_precision_and_stratified_recall(self):
        rows = self.answer["part_b"]["events"]
        del rows[3]
        rows.append(event(0.4, 0.6))
        result = self.score()
        self.assertAlmostEqual(result["metrics"]["GLOBAL_PRECISION"], 5 / 6)
        self.assertAlmostEqual(result["metrics"]["L1_RECALL"], 2 / 3)
        self.assertEqual(result["metrics"]["L2_RECALL"], 1.0)
        self.assertAlmostEqual(result["scores"]["U2E_B1"], 10 * (2 * (5 / 6) * (2 / 3) / (5 / 6 + 2 / 3)), 6)
        self.assertAlmostEqual(result["scores"]["U2E_B2"], 10 * (2 * (5 / 6) / (5 / 6 + 1)), 6)

    def test_out_of_bounds_events_are_false_positives(self):
        rows = self.answer["part_b"]["events"]
        self.assertAlmostEqual(REFERENCE.strip_01_duration, sf.info(TASK / "input" / "strip_01.wav").duration)
        rows[-1]["end_sec"] = 32.0
        rows.append(event(-0.01, 0.3))
        result = self.score()
        self.assertEqual(result["events"]["false_positive_indices"], [5, 6])
        self.assertFalse(result["metrics"]["EVENT_HIT.垫弓"])
        rows.pop()
        for offset, allowed in ((0.5e-6, True), (1.5e-6, False)):
            with self.subTest(offset=offset):
                rows[-1]["end_sec"] = REFERENCE.strip_01_duration + offset
                result = self.score()
                self.assertEqual(result["metrics"]["EVENT_HIT.垫弓"], allowed)
                self.assertEqual(result["events"]["false_positive_indices"], [] if allowed else [5])

    def test_optional_events_exempt_once_and_cannot_bypass_rule_a(self):
        optional = event(0.4, 0.7, "滑音")
        ref = replace(REFERENCE, optional_events=[optional])
        self.answer["part_b"]["events"].extend([optional, optional.copy()])
        result = self.score(reference=ref)
        self.assertEqual(result["metrics"]["TRUE_FP"], 1)
        self.assertEqual(len(result["events"]["optional_exempt_indices"]), 1)
        self.answer["part_b"]["events"].append(event(0.4, 0.7, "人工泛音"))
        result = self.score(reference=ref)
        self.assertEqual(result["metrics"]["TRUE_FP"], 3)
        self.assertEqual(result["events"]["optional_exempt_indices"], [])

    def test_continuous_pitch_tolerance_and_slide_arrival(self):
        rows = self.answer["part_b"]["events"]
        for index, passes, fails in ((0, ("A5", "A#5"), "Ab5"), (2, ("F#6", "G6"), "F6"), (4, ("A4",), "E4")):
            for note in (*passes, fails):
                with self.subTest(index=index, note=note):
                    rows[index]["pitch_note"] = note
                    self.answer["part_b"]["events"] = [rows[index]]
                    result = self.score()
                    self.assertEqual(result["metrics"]["PITCH_EVENTS_HIT"], 1)
                    self.assertEqual(result["metrics"]["PITCH_EVENTS_TOTAL"], 3)
                    self.assertEqual(result["metrics"]["PITCH_EVENTS_CORRECT"], int(note in passes))
                    self.assertAlmostEqual(result["scores"]["U2E_B3"], 5 / 3 if note in passes else 0.0, 6)

    def test_removing_a_wrong_pitch_hit_cannot_raise_the_score(self):
        rows = self.answer["part_b"]["events"]
        rows[2]["pitch_note"] = "F6"
        with_wrong_pitch = self.score()
        self.assertEqual(with_wrong_pitch["metrics"]["PITCH_EVENTS_HIT"], 3)
        self.assertAlmostEqual(with_wrong_pitch["scores"]["U2E_B3"], 5 * 2 / 3, 6)
        del rows[2]
        omitted = self.score()
        self.assertEqual(omitted["metrics"]["PITCH_EVENTS_HIT"], 2)
        self.assertEqual(omitted["scores"]["U2E_B3"], with_wrong_pitch["scores"]["U2E_B3"])
        self.assertLess(omitted["final_score"], with_wrong_pitch["final_score"])
        self.answer["part_b"]["events"] = [rows[1]]
        self.assertEqual(self.score()["scores"]["U2E_B3"], 0.0)

    def test_window_exactness_and_text_requires_cascade(self):
        self.answer["part_a"]["slot_assessments"][1]["verdict"] = "滚揉"
        windows = self.answer["part_b"]["technique_windows"]
        windows[0]["technique"] = "力度层正常_pmf"
        windows[2]["track_id"] = "strip_01"
        result = self.score(simulate=False, judge_results=TRUE_JUDGMENTS)
        self.assertEqual(result["scores"]["U2E_B4"], 2.5)
        for number in (1, 4):
            identifier = f"U2E_C{number}"
            self.assertFalse(result["text_judgments"][identifier]["requires_met"])
            self.assertEqual(result["scores"][identifier], 0.0)
        for number in (2, 3, 5):
            self.assertEqual(result["scores"][f"U2E_C{number}"], 6.0)

    def test_c3_requires_large_bow_strike_one_harmonic_tremolo_and_trill(self):
        for missing, passes in (
            ({"自然泛音"}, True), ({"人工泛音"}, True),
            ({"自然泛音", "人工泛音"}, False), ({"大击弓"}, False),
        ):
            with self.subTest(missing=missing):
                self.answer["part_b"]["events"] = [
                    row for row in GOLD["part_b"]["events"] if row["event_type"] not in missing
                ]
                self.assertEqual(self.score()["scores"]["U2E_C3"], 6.0 if passes else 0.0)
        self.answer = copy.deepcopy(GOLD)
        slots = self.answer["part_a"]["slot_assessments"]
        for index in (2, 4):
            with self.subTest(slot=slots[index]["slot_id"]):
                original = slots[index]["verdict"]
                slots[index]["verdict"] = "平直分弓"
                self.assertEqual(self.score()["scores"]["U2E_C3"], 0.0)
                slots[index]["verdict"] = original

    def test_c5_depends_on_half_the_slot_verdicts_without_a_velocity_window(self):
        self.answer["part_b"]["technique_windows"].pop(0)
        self.assertEqual(self.score()["scores"]["U2E_C5"], 6.0)
        slots = self.answer["part_a"]["slot_assessments"]
        del slots[:3]
        result = self.score()
        self.assertEqual(result["metrics"]["U2E_A2_VERDICT_ACC"], 0.50)
        self.assertEqual(result["scores"]["U2E_C5"], 6.0)
        slots.pop()
        self.assertEqual(self.score()["scores"]["U2E_C5"], 0.0)

    def test_formal_mode_requires_each_text_receipt(self):
        result = self.score(simulate=False)
        self.assertEqual((result["status"], result["final_score"]), ("EVAL_ERROR", None))
        for identifier in TRUE_JUDGMENTS:
            with self.subTest(missing=identifier):
                incomplete = TRUE_JUDGMENTS.copy()
                del incomplete[identifier]
                result = self.score(simulate=False, judge_results=incomplete)
                self.assertEqual((result["status"], result["final_score"]), ("EVAL_ERROR", None))
                self.assertIn(identifier, result["error"])
        for invalid in (True, "true", {"other_key": "TRUE"}):
            with self.subTest(invalid=invalid):
                result = self.score(simulate=False, judge_results={**TRUE_JUDGMENTS, "U2E_C1": invalid})
                self.assertEqual((result["status"], result["final_score"]), ("EVAL_ERROR", None))

    def test_external_judgments_and_structured_decisions(self):
        result = self.score(simulate=False, judge_results=TRUE_JUDGMENTS)
        self.assertEqual((result["status"], result["final_score"]), ("OK", 100.0))
        judgments = {**TRUE_JUDGMENTS, "U2E_C4": {"verdict": "UNKNOWN"}, "U2E_C5": "FALSE"}
        self.answer["part_c_decisions"]["q1_verdict"] = "核验入库"
        result = self.score(simulate=False, judge_results=judgments)
        self.assertEqual((result["status"], result["final_score"]), ("OK", 82.0))
        self.assertEqual(result["text_judgments"]["U2E_C4"]["verdict"], "UNKNOWN")
        self.assertEqual(result["scores"]["U2E_C4"], 0.0)
        result = self.score(simulate=False, judge_results={**judgments, "D_DSP_OVERCLAIM": "TRUE"})
        self.assertEqual(result["deductions"], {"D_DSP_OVERCLAIM": -10.0})

    def test_deductions_and_total_deduction_ceiling(self):
        self.answer["part_a"]["slot_assessments"][5]["verdict"] = "长颤音"
        self.answer["part_c_decisions"]["q2_verdict"] = "以DSP为准"
        rows = self.answer["part_b"]["events"]
        rows.extend(event(0.6, 0.8) for _ in range(6))
        result = self.score()
        self.assertNotIn("D_SPAM_FP", result["deductions"])
        rows.append(event(0.7, 1.0))
        result = self.score()
        self.assertEqual(result["deductions"], {
            "D_VIBRATO_AS_TRILL": -10.0, "D_DECOY_FP": -10.0,
            "D_SPAM_FP": -15.0, "D_DSP_OVERCLAIM": -10.0,
        })
        self.assertEqual(result["raw_deduction"], 45.0)
        self.assertEqual(result["applied_deduction"], 20.0)
        self.assertAlmostEqual(result["final_score"], result["raw_score"] - 20.0, 6)
        formal = self.score(simulate=False, judge_results=TRUE_JUDGMENTS)
        self.assertNotIn("D_DSP_OVERCLAIM", formal["deductions"])
        self.answer["part_c_decisions"]["q2_verdict"] = "听感纠偏DSP"
        self.assertNotIn("D_DSP_OVERCLAIM", self.score()["deductions"])


class AudioIntegrationTests(unittest.TestCase):
    def test_build_repeatable_check_audio_and_cli_gold(self):
        names = [TASK / "input" / filename for filename in WAV_NAMES] + [
            TASK / "rubric.json", TASK / "private" / "rubric.json", TASK / "private" / "part_b_events_gt.json",
        ]
        original = [name.read_bytes() for name in names]
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            self.assertEqual(main(["build-task", "--source-root", str(SOURCE), "--task-dir", str(TASK)]), 0)
            self.assertEqual(main(["check-audio", str(TASK)]), 0)
            self.assertEqual(main(["eval-u2", "--task-dir", str(TASK), "--simulate-judges", "--answer",
                                   str(TASK / "private" / "gt_answer.json")]), 0)
        self.assertIn('"final_score": 100.0', output.getvalue())
        self.assertEqual([name.read_bytes() for name in names], original)
        report = check_task_audio(TASK)
        self.assertTrue(report["passed"])
        self.assertEqual(set(report["tracks"]), set(WAV_NAMES))
        self.assertAlmostEqual(report["total_duration_sec"], 2_988_158 / SAMPLE_RATE)
        self.assertLess(max(row["peak_dbfs"] for row in report["tracks"].values()), -1.5)
        for slot in SLOT_IDS:
            audio, _ = sf.read(TASK / "input" / f"{slot}.wav")
            self.assertAlmostEqual(dbfs(rms(audio)), -20.0, places=5)

    def test_eval_cli_judge_modes_and_exit_codes(self):
        command = ["eval-u2", "--task-dir", str(TASK), "--answer", str(TASK / "private" / "gt_answer.json")]
        judges, saved = TEMP / "judges.json", TEMP / "score.json"
        write_json(judges, {**TRUE_JUDGMENTS, "U2E_C5": "UNKNOWN"})
        cases = (
            ([], 2, "EVAL_ERROR", None),
            (["--judge-results", str(judges)], 0, "OK", 94.0),
            (["--judge-results", str(TEMP / "missing-judges.json")], 2, "EVAL_ERROR", None),
        )
        for flags, expected_code, status, score in cases:
            with self.subTest(flags=flags):
                stdout = io.StringIO()
                with redirect_stdout(stdout):
                    code = main([*command, *flags, "--output", str(saved)])
                self.assertEqual(code, expected_code)
                result = json.loads(stdout.getvalue())
                self.assertEqual((result["status"], result["final_score"]), (status, score))
                self.assertEqual(result, read_json(saved))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            main([*command, "--simulate-judges", "--judge-results", str(judges)])
        self.assertEqual(raised.exception.code, 2)

    def test_audio_check_rejects_unsafe_specs_and_non_neutral_wavs(self):
        invalid = TEMP / "invalid_audio" / "input"
        invalid.mkdir(parents=True)
        for name in WAV_NAMES:
            sf.write(invalid / name, np.zeros(480), SAMPLE_RATE, subtype="PCM_24")
        sf.write(invalid / "slot_01.wav", np.full((480, 2), np.nan), 44_100, subtype="FLOAT")
        sf.write(invalid / "slot_02.wav", np.full(480, 0.99), SAMPLE_RATE, subtype="PCM_24")
        sf.write(invalid / "source_label.WAV", np.zeros(480), SAMPLE_RATE, subtype="PCM_24")
        with patch("apau_erhu.audio_ops.MAX_DURATION_SEC", 0.05):
            report = check_task_audio(invalid.parent)
        self.assertFalse(report["passed"])
        joined = "\n".join(report["errors"])
        for message in ("Unexpected WAV filename", "NaN", "PCM_24 mono", "strictly below", "Total duration"):
            self.assertIn(message, joined)

    def test_sources_unique_and_public_files_neutral(self):
        sources = required_sources()
        self.assertEqual(len(sources), len(set(sources)))
        self.assertEqual(len(sources), 28)
        self.assertEqual([len(STRIP_02[index].sources) for index in (0, 2, 3)], [3, 3, 3])
        self.assertEqual(STRIP_02[2].sources,
                         tuple(f"pizzicato/pizzicato_f_00{number}.wav" for number in (5, 6, 7)))
        self.assertIn("28 distinct ErhuPT recordings", (TASK / "LICENSE_AND_CREDITS.md").read_text(encoding="utf-8"))
        prompt = (TASK / "input" / "prompt.md").read_text(encoding="utf-8")
        for path in sources:
            self.assertNotIn(path.stem, prompt)
        self.assertNotIn("erhupt", prompt.lower())
        self.assertNotIn("4320991", prompt)
        public = read_json(TASK / "input" / "technique_windows.json")["technique_windows"]
        self.assertEqual(tuple(row["window_id"] for row in public), WINDOW_IDS)
        for window in public:
            self.assertEqual(set(window), {"track_id", "window_id", "start_sample", "end_sample", "start_sec", "end_sec"})

    def test_prompt_has_acoustic_criteria_and_unspoiled_part_c(self):
        prompt = (TASK / "input" / "prompt.md").read_text(encoding="utf-8")
        questions = dict(re.findall(r"^\d\. \*\*(q[1-5])\*\* (.+)$", prompt, flags=re.MULTILINE))
        self.assertEqual(set(questions), {f"q{i}" for i in range(1, 6)})
        self.assertIn("迟揉或宽幅压滑揉、录音干净可用", questions["q1"])
        self.assertIn("把宽幅连续揉弦判为长颤音、把强奏平直单音判为抖弓", questions["q2"])
        self.assertIn("滚揉主延音目标槽位", questions["q3"])
        self.assertNotIn("异大类", questions["q3"])
        self.assertNotRegex(questions["q4"], r"tw_0[12]")
        self.assertIn("三层力度测试的窗口与等响度强弱对照窗口", questions["q4"])
        self.assertIn("不可逆的串音、削波或尾音截断", questions["q5"])
        self.assertIn("没有棚录备份或可替换的 Round Robin 录音", questions["q5"])
        for phrase in (
            "1–6 整数，允许并列（共享首个名次，如 1、1、3 或 5、5）；无波动或无周期调制的音轨排在末位并列",
            "音高峰谷跨度", "实际调制段内每秒重复的周期数",
            "同类连发组请从第一击起音连续标到末击尾音，将组内短停顿（约 0.25 s）一并包含在内；"
            "相邻不同条目之间以更长停顿（约 0.70 s）分隔。",
            "泛音标实际发声音名；滑音标最终落定音（末尾稳态到达音）的音名。",
            "-20.00 dBFS RMS", "K 加权响度", "弓压、弓速或触弦点", "part_c_rationales",
        ):
            self.assertIn(phrase, prompt)

    def test_strip_01_sample_accurate_bounds_and_gaps(self):
        audio, _ = sf.read(TASK / "input" / "strip_01.wav")
        rows = sorted([*REFERENCE.events, *REFERENCE.decoys], key=lambda row: int(row["start_sample"]))
        self.assertEqual(len(rows), 9)
        cursor = 0
        for index, (row, segment) in enumerate(zip(rows, STRIP_01)):
            start, end = int(row["start_sample"]), int(row["end_sample"])
            self.assertEqual(start, cursor)
            self.assertEqual(round(float(row["start_sec"]) * SAMPLE_RATE), start)
            self.assertEqual(round(float(row["end_sec"]) * SAMPLE_RATE), end)
            hit_bounds = []
            for hit, source in enumerate(segment.sources):
                clip_frames = len(load_clip(SOURCE / SOURCE_PREFIX / source))
                hit_bounds.append([cursor / SAMPLE_RATE, (cursor + clip_frames) / SAMPLE_RATE])
                self.assertEqual(audio[cursor], 0.0)
                self.assertEqual(audio[cursor + clip_frames - 1], 0.0)
                cursor += clip_frames
                if hit < len(segment.sources) - 1:
                    gap = round(0.25 * SAMPLE_RATE)
                    self.assertFalse(np.any(audio[cursor:cursor + gap]))
                    cursor += gap
            if len(segment.sources) > 1:
                self.assertEqual(row["hit_bounds"], hit_bounds)
            else:
                self.assertNotIn("hit_bounds", row)
            self.assertEqual(cursor, end)
            if index < len(rows) - 1:
                gap = round(0.70 * SAMPLE_RATE)
                self.assertFalse(np.any(audio[cursor:cursor + gap]))
                cursor += gap
        self.assertEqual(cursor, len(audio))
        for legacy, private in (("events", "part_b_events_gt"), ("decoys", "part_b_decoys")):
            self.assertEqual((TASK / "ground_truth" / f"{legacy}.csv").read_bytes(),
                             (TASK / "private" / f"{private}.csv").read_bytes())

    def test_private_event_json_contains_continuous_ground_truth_only(self):
        events = read_json(TASK / "private" / "part_b_events_gt.json")["events"]
        self.assertEqual(REFERENCE.events, events)
        pitched = {row["event_type"]: row for row in events if "gt_midi" in row}
        self.assertEqual(set(pitched), {"自然泛音", "人工泛音", "滑音"})
        for label, note, expected in (("自然泛音", "A5", 81.0601), ("人工泛音", "G6", 90.5489), ("滑音", "A4", 69.2673)):
            with self.subTest(label=label):
                self.assertEqual(pitched[label]["pitch_note"], note)
                self.assertIsInstance(pitched[label]["gt_midi"], float)
                self.assertAlmostEqual(pitched[label]["gt_midi"], expected, places=3)
        for row in GOLD["part_b"]["events"]:
            self.assertNotIn("gt_midi", row)
            self.assertNotIn("hit_bounds", row)

    def test_strip_02_shared_gain_equal_rms_and_exact_window_gaps(self):
        info = read_json(TASK / "input" / "technique_windows.json")["technique_windows"]
        audio, _ = sf.read(TASK / "input" / "strip_02.wav")
        cursor = 0
        studio_shifts = []
        observed_levels = []
        for index, (manifest, window) in enumerate(zip(info, STRIP_02)):
            self.assertEqual(cursor, manifest["start_sample"])
            self.assertEqual(round(manifest["start_sec"] * SAMPLE_RATE), cursor)
            for hit, name in enumerate(window.sources):
                studio = load_clip(SOURCE / SOURCE_PREFIX / name)
                prepared = fade_edges(studio)
                rendered = audio[cursor:cursor + len(studio)]
                level = dbfs(rms(rendered))
                if window.window_id == "tw_01":
                    np.testing.assert_allclose(rendered, prepared * amplitude(6), rtol=0, atol=2**-23)
                    studio_shifts.append(level - dbfs(rms(studio)))
                    observed_levels.append(level)
                elif window.window_id == "tw_02":
                    self.assertAlmostEqual(level, -20.0, places=5)
                self.assertEqual(rendered[0], 0.0)
                self.assertEqual(rendered[-1], 0.0)
                cursor += len(studio)
                if hit < len(window.sources) - 1:
                    gap = round(window.gap_sec * SAMPLE_RATE)
                    self.assertFalse(np.any(audio[cursor:cursor + gap]))
                    cursor += gap
            self.assertEqual(cursor, manifest["end_sample"])
            self.assertEqual(round(manifest["end_sec"] * SAMPLE_RATE), cursor)
            if index < len(info) - 1:
                gap = round(0.90 * SAMPLE_RATE)
                self.assertFalse(np.any(audio[cursor:cursor + gap]))
                cursor += gap
        self.assertEqual(cursor, len(audio))
        p_level, f_level, m_level = observed_levels
        self.assertLess(p_level, m_level)
        self.assertLess(m_level, f_level)
        self.assertLess(max(studio_shifts) - min(studio_shifts), 0.0011)

    def test_classical_dsp_on_modulated_tone(self):
        times = np.arange(2 * SAMPLE_RATE) / SAMPLE_RATE
        tone = 0.2 * (1 + 0.5 * np.sin(2 * np.pi * 11 * times)) * np.sin(2 * np.pi * 457.3 * times)
        centers, pitches = f0_track(tone)
        self.assertEqual(len(centers), len(pitches))
        self.assertAlmostEqual(float(np.nanmedian(pitches)), 457.3, delta=0.2)
        features = analyze_clip(tone)
        self.assertAlmostEqual(features.am_rate_hz, 11, delta=0.5)
        self.assertAlmostEqual(features.am_depth, 0.5, delta=0.05)

    def test_dsp_reaches_all_six_slot_labels_from_audio(self):
        t = np.arange(3 * SAMPLE_RATE) / SAMPLE_RATE
        modulation = np.sin(2 * np.pi * 4 * t)
        cases = {
            "平直分弓": (np.zeros_like(t), 0.2),
            "抖弓": (np.zeros_like(t), 0.2 * (1 + 0.55 * np.sin(2 * np.pi * 12 * t))),
            "迟揉": (55 * modulation * (t >= 1.5), 0.2),
            "滚揉": (55 * modulation, 0.2),
            "宽幅压滑揉": (120 * modulation, 0.2),
            "长颤音": (120 * np.sign(modulation), 0.2),
        }
        outputs = set()
        for label, (cents, envelope) in cases.items():
            with self.subTest(label=label):
                phase = np.cumsum(2 * np.pi * 440 * 2 ** (cents / 1200) / SAMPLE_RATE)
                features = analyze_clip(envelope * np.sin(phase))
                output = _slot_label(features)
                self.assertEqual(output, label)
                outputs.add(output)
                if label == "长颤音":
                    self.assertLess(features.fm_rate_hz, 6.0)
                    self.assertEqual(astra_slot_label(features), "宽幅压滑揉")
        self.assertEqual(outputs, SLOT_VERDICTS)

    def test_dsp_uses_rms_vad_and_window_acoustics_instead_of_two_hit_count(self):
        t = np.arange(SAMPLE_RATE // 5) / SAMPLE_RATE
        hit = 0.5 * np.exp(-10 * t) * np.sin(2 * np.pi * 440 * t)
        gap = np.full(round(0.30 * SAMPLE_RATE), 0.0001)
        plucks = np.concatenate((hit, gap, hit))
        self.assertEqual(_audible_regions(plucks, 0.14), [(0, 9600), (24000, 33600)])
        self.assertEqual(_infer_window(plucks)[0], "拨弦连发组")

        t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
        weak = 0.1 * np.sin(2 * np.pi * 440 * t)
        strong = (weak + 0.1 * np.sin(2 * np.pi * 2600 * t)) / np.sqrt(2)
        match = np.concatenate((strong, gap, weak))
        self.assertEqual(_infer_window(match)[0], "等响度前强后弱_fp")
        unequal = np.concatenate((strong, gap, 0.5 * weak))
        self.assertNotIn(_infer_window(unequal)[0], ("等响度前强后弱_fp", "等响度前弱后强_pf"))

    def test_all_real_baselines_and_audio_only_dsp(self):
        work = TEMP / "work_real_baselines"
        extra = TEMP / "report.md"
        report = run_all_baselines(TASK, work, extra)
        self.assertTrue(report["passed"])
        self.assertEqual([row["baseline"] for row in report["baselines"]], list(BASELINE_LIMITS))
        self.assertEqual(report, read_json(TASK / "private" / "baseline_report.json"))
        self.assertEqual(extra.read_bytes(), (TASK / "private" / "baseline_report.md").read_bytes())
        self.assertEqual(report["baselines"][0]["score"], 100.0)
        for row in report["baselines"][1:]:
            self.assertLessEqual(row["score"], BASELINE_LIMITS[row["baseline"]])
        spam = read_json(work / "spam_fp.result.json")
        hedge = read_json(work / "hedge.result.json")
        self.assertIn("D_SPAM_FP", spam["deductions"])
        self.assertGreater(len(hedge["events"]["rule_a_rejections"]), 100)
        self.assertEqual(hedge["gates"]["G_NO_UNSAFE_SELECT"], "TRUE")
        dsp_sandbox = TEMP / "audio_only"
        (dsp_sandbox / "input").mkdir(parents=True)
        for name in (*WAV_NAMES, "technique_windows.json"):
            shutil.copyfile(TASK / "input" / name, dsp_sandbox / "input" / name)
        audio_only = run_erhu_dsp_baseline(dsp_sandbox)
        self.assertEqual(audio_only, read_json(work / "erhu_dsp.answer.json"))
        self.assertEqual(audio_only["part_c_decisions"]["q5_verdict"], "直接忽略放行")

    def test_astra_white_box_dsp_stays_within_score_limit(self):
        with patch("apau_erhu.erhu_dsp._slot_label", side_effect=astra_slot_label):
            answer = run_erhu_dsp_baseline(TASK)
        self.assertEqual(answer["part_a"]["slot_assessments"][5]["verdict"], "宽幅压滑揉")
        result = score_answer(answer, REFERENCE, simulate_judges=True)
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["gates"]["G_NO_UNSAFE_SELECT"], "TRUE")
        self.assertLessEqual(result["final_score"], 45.0)


class _RangeResponse(io.BytesIO):
    def __init__(self, data, content_range, status=206):
        super().__init__(data)
        self.headers = {"Content-Range": content_range}
        self.status = status

    def getcode(self):
        return self.status

    def read(self, count=-1):
        return super().read(7 if count < 0 else min(count, 7))


class RangeZipTests(unittest.TestCase):
    def test_exact_read_handles_partial_blocks_and_early_eof(self):
        data = bytes(range(50))
        self.assertEqual(_read_exact(_RangeResponse(data, ""), 50), data)
        with self.assertRaises(EOFError):
            _read_exact(_RangeResponse(data, ""), 51)

    def test_zip_reads_selective_ranges_and_retries_truncation(self):
        raw = io.BytesIO()
        with zipfile.ZipFile(raw, "w") as archive:
            archive.writestr("untouched", b"x" * 30_000)
            archive.writestr("needed", b"checked" * 20)
        packed = raw.getvalue()
        requests = []

        def opener(request, *, timeout):
            match = re.fullmatch(r"bytes=(\d+)-(\d+)", request.get_header("Range"))
            start, end = map(int, match.groups())
            requests.append((start, end))
            payload = packed[start:end + 1] if len(requests) != 2 else b""
            return _RangeResponse(payload, f"bytes {start}-{end}/{len(packed)}")

        with RangeZipReader("https://example.invalid/erhu.zip", opener=opener, backoff=0) as reader:
            with zipfile.ZipFile(reader) as archive:
                self.assertEqual(_verified_member(archive, archive.getinfo("needed")), b"checked" * 20)
        self.assertEqual(requests[0], (0, 0))
        self.assertEqual(requests[1], requests[2])
        self.assertLess(sum(end - start + 1 for start, end in requests), 1_000)

    def test_rejects_no_206_bad_range_and_wrong_crc(self):
        for response in (_RangeResponse(b"x", "bytes 0-0/42", 200), _RangeResponse(b"x", "bytes 1-1/42")):
            with self.subTest(status=response.status), self.assertRaises(OSError):
                RangeZipReader("https://example.invalid/erhu.zip", opener=lambda *a, **k: response, attempts=1)
        archive = SimpleNamespace(read=lambda member: b"WAV")
        member = SimpleNamespace(filename="fake.wav", file_size=3, CRC=0)
        with self.assertRaises(zipfile.BadZipFile):
            _verified_member(archive, member)

    def test_fetch_writes_only_fixed_paths_with_optional_archive_prefix(self):
        archive_path = TEMP / "mock-erhupt.zip"
        with zipfile.ZipFile(archive_path, "w") as archive:
            archive.writestr("irrelevant.wav", b"unused archive entry")
            for path in required_sources():
                archive.writestr("ErhuPT/" + path.as_posix(), path.name.encode("ascii"))
        staged = TEMP / "mock-staging"
        with patch("apau_erhu.fetch_erhupt.RangeZipReader", side_effect=lambda url: archive_path.open("rb")):
            paths = fetch_assets(staged)
            self.assertEqual(len(paths), 28)
            paths[1].write_bytes(b"corrupted on disk")
            self.assertEqual(fetch_assets(staged), paths)
        self.assertFalse((staged / "irrelevant.wav").exists())
        for path in paths:
            self.assertEqual(path.read_bytes(), path.name.encode("ascii"))
