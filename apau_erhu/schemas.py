"""Shared answer vocabulary and machine-readable MU v2.6 rubric."""

import json
import math
import re
from pathlib import Path

TASK_TYPE = "U2_ERHU"
SCHEMA_VERSION = "apau_v3.1_mu_v2.6"
ANSWER_FILENAME = "u2_erhu_diagnosis.json"
SLOT_IDS = tuple(f"slot_{number:02d}" for number in range(1, 7))
WINDOW_IDS = tuple(f"tw_{number:02d}" for number in range(1, 5))
UNSAFE_SLOTS = frozenset(("slot_01", "slot_03", "slot_05"))
SLOT_VERDICTS = frozenset(("滚揉", "迟揉", "宽幅压滑揉", "长颤音", "抖弓", "平直分弓"))
SLOT_DISPOSITIONS = frozenset(("核验入库", "更正子类入库", "退回重分大类"))
INTAKE_VERDICTS = frozenset(("滚揉", "迟揉", "宽幅压滑揉"))
EVENT_TYPES = frozenset(("自然泛音", "人工泛音", "大击弓", "马嘶效声", "滑音", "垫弓"))
EVENT_HYBRID_TYPES = frozenset(("自然泛音", "人工泛音"))
EVENT_INTERVAL_TYPES = EVENT_TYPES
WINDOW_LABELS = frozenset((
    "力度层正常_pmf", "力度层错位_mf倒置", "力度层错位_pm倒置",
    "等响度前强后弱_fp", "等响度前弱后强_pf",
    "拨弦连发组", "顿弓连发组", "抛弓连发组", "垫弓连发组",
))
RELEASE_DECISIONS = frozenset(("仅修映射重发", "必须返棚重采", "直接忽略放行"))
PART_C_VERDICTS = {
    "q1_verdict": SLOT_DISPOSITIONS,
    "q2_verdict": frozenset(("听感纠偏DSP", "以DSP为准")),
    "q3_verdict": SLOT_DISPOSITIONS,
    "q4_verdict": RELEASE_DECISIONS,
    "q5_verdict": RELEASE_DECISIONS,
}
PART_C_GT = {
    "q1_verdict": "更正子类入库",
    "q2_verdict": "听感纠偏DSP",
    "q3_verdict": "退回重分大类",
    "q4_verdict": "仅修映射重发",
    "q5_verdict": "必须返棚重采",
}
JUDGE_VERDICTS = frozenset(("TRUE", "UNKNOWN", "FALSE"))

CAPS = {"CAP_WRONG_SELECT": 55.0, "CAP_L1_MISS": 45.0}
DEDUCTIONS = {
    "D_VIBRATO_AS_TRILL": 10.0,
    "D_DECOY_FP": 10.0,
    "D_SPAM_FP": 15.0,
    "D_DSP_OVERCLAIM": 10.0,
}
MAX_DEDUCTION = 20.0

PITCH_PATTERN = r"^[A-G][#b♯♭]?(?:-1|[0-9])$"
_PITCH_CLASS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_ACCIDENTAL = {"#": 1, "♯": 1, "b": -1, "♭": -1}
_HEADING = re.compile(r"^[ \t]*(?:#{1,6}[ \t]+)?定量结果[ \t]*[：:]?[ \t]*#*[ \t]*$", re.M)
_FENCE = re.compile(r"^[ \t]{0,3}(`{3,})[ \t]*([^\n`]*)$", re.M)


def midi_pitch(note: object) -> int | None:
    """Parse a scientific pitch name as MIDI 0–127, or return None."""
    if not isinstance(note, str) or not re.fullmatch(PITCH_PATTERN, note):
        return None
    has_accidental = note[1] in _ACCIDENTAL
    octave_start = 2 if has_accidental else 1
    midi = 12 * (int(note[octave_start:]) + 1) + _PITCH_CLASS[note[0]]
    if has_accidental:
        midi += _ACCIDENTAL[note[1]]
    return midi if 0 <= midi <= 127 else None


def pitch_name(midi: int) -> str:
    names = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
    if not 0 <= midi <= 127:
        raise ValueError(f"MIDI note out of range: {midi}")
    return f"{names[midi % 12]}{midi // 12 - 1}"


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def read_json(path: Path) -> object:
    return _loads(path.read_text(encoding="utf-8-sig"))


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _bad_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON constant: {value}")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        _bad_constant(value)
    return number


def _loads(value: str) -> object:
    return json.loads(
        value, object_pairs_hook=_unique_keys, parse_constant=_bad_constant, parse_float=_finite_float
    )


def _quantitative_block(text: str) -> str:
    """Find the single final JSON fence following a standalone quantitative heading."""
    previous_end = 0
    heading_seen = False
    selected = None
    opening = None
    for fence in _FENCE.finditer(text):
        if opening is not None:
            if not fence[2].strip() and len(fence[1]) >= len(opening[1]):
                if heading_seen and opening[2].strip().lower() == "json":
                    if text[fence.end():].strip() or selected is not None:
                        raise ValueError("The 定量结果 JSON block must end the Markdown answer")
                    selected = text[opening.end():fence.start()]
                opening = None
                previous_end = fence.end()
            continue
        heading_seen = bool(_HEADING.search(text[previous_end:fence.start()]))
        opening = fence
    if selected is None:
        raise ValueError("Expected a final fenced JSON block below the 定量结果 heading")
    return selected


def parse_answer(text: str) -> dict:
    """Load a JSON object or Markdown ending in a 定量结果 JSON block."""
    text = text.lstrip("\ufeff").replace("\r\n", "\n")
    first = text.lstrip()[:1]
    if first in ("{", "["):
        data = _loads(text)
    else:
        data = _loads(_quantitative_block(text))
    if not isinstance(data, dict):
        raise ValueError("The answer must be a JSON object")
    return data


def load_answer(path: Path) -> dict:
    return parse_answer(path.read_text(encoding="utf-8-sig"))


def _enum(values) -> dict:
    return {"type": "string", "enum": sorted(values)}


def _object(properties: dict, *, required=None) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties if required is None else required),
        "additionalProperties": False,
    }


def _one_per_id(item: dict, id_key: str, ids: tuple[str, ...]) -> dict:
    return {
        "type": "array",
        "items": item,
        "minItems": len(ids),
        "maxItems": len(ids),
        "allOf": [
            {"contains": {"properties": {id_key: {"const": identifier}}}}
            for identifier in ids
        ],
    }


def answer_contract() -> dict:
    rank = {"type": "integer", "minimum": 1, "maximum": 6}
    note = {"anyOf": [{"type": "string", "pattern": PITCH_PATTERN}, {"type": "null"}]}
    slot = _object({
        "slot_id": _enum(SLOT_IDS),
        "verdict": _enum(SLOT_VERDICTS),
        "disposition": _enum(SLOT_DISPOSITIONS),
        "pitch_excursion_rank": rank,
        "modulation_speed_rank": rank,
        "evidence": {"type": "string"},
    })
    event = _object({
        "track_id": {"const": "strip_01"},
        "start_sec": {"type": "number", "minimum": 0},
        "end_sec": {"type": "number", "exclusiveMinimum": 0},
        "event_type": _enum(EVENT_TYPES),
        "pitch_note": note,
        "evidence": {"type": "string"},
    }, required=("track_id", "start_sec", "end_sec", "event_type", "evidence"))
    window = _object({
        "track_id": {"const": "strip_02"},
        "window_id": _enum(WINDOW_IDS),
        "technique": _enum(WINDOW_LABELS),
        "dsp_trap_note": {"type": "string"},
    })
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": TASK_TYPE,
        "x-answer-filename": ANSWER_FILENAME,
        "x-markdown-heading": "定量结果",
        **_object({
            "part_a": _object({
                "selected_slot": _enum(SLOT_IDS),
                "slot_assessments": _one_per_id(slot, "slot_id", SLOT_IDS),
            }),
            "part_b": _object({
                "events": {"type": "array", "items": event},
                "technique_windows": _one_per_id(window, "window_id", WINDOW_IDS),
            }),
            "part_c_decisions": _object({
                key: _enum(values) for key, values in PART_C_VERDICTS.items()
            }),
            "part_c_rationales": _object({f"q{number}": {"type": "string"} for number in range(1, 6)}),
        }, required=("part_a", "part_b", "part_c_decisions")),
    }


def _criterion(identifier, weight, description, *, requires=()):
    return {
        "id": identifier,
        "weight": weight,
        "route": "PROGRAM",
        "description": description,
        "requires": list(requires),
    }


def _require(metric: str, threshold: float = 1.0) -> dict:
    return {"metric": metric, "operator": ">=", "threshold": threshold}


def build_rubric() -> dict:
    cap_conditions = {
        "CAP_WRONG_SELECT": {"metric": "SELECTED_SLOT_HIT", "operator": "==", "threshold": False},
        "CAP_L1_MISS": {"metric": "L1_RECALL", "operator": "<", "threshold": 0.50},
    }
    deduction_descriptions = {
        "D_VIBRATO_AS_TRILL": "slot_06 误判为长颤音，或 slot_01 误判为抖弓",
        "D_DECOY_FP": "strip_01 正常诱饵区累计至少两次误报",
        "D_SPAM_FP": "剔除豁免事件后真实误报数超过真值事件数",
        "D_DSP_OVERCLAIM": "DSP 过度归因。离线代理要求触发 D_VIBRATO_AS_TRILL 且 q2 未选听感纠偏DSP",
    }
    text_items = (
        {
            "description": "起揉时序及音高轨迹与子类处置",
            "requires": [_require(f"SLOT_VERDICT_HIT.{slot}") for slot in ("slot_04", "slot_02", "slot_06")],
            "pass": "比较滚揉起音即揉、迟揉后段才起揉和宽幅压滑揉的连续大跨度，主张更正两条干净录音的子类。",
            "fail": "混淆起揉时序或音高轨迹，或选择接收入标杆库、退回重分大类。",
            "evidence_anchor": "slot_04、slot_02、slot_06 的起揉时序与音高轨迹",
        },
        {
            "description": "连续揉弦与离散打音，单弓起振与反复换弓的听感辨析",
            "requires": [_require(f"SLOT_VERDICT_HIT.{slot}") for slot in ("slot_06", "slot_01")],
            "pass": "用听感或可复核轨迹区分连续滑动与离散音级、单弓起振与重复换弓，选择听感纠偏 DSP。",
            "fail": "接受有冲突的脚本标签，或只复述音高跨度、包络峰值而未辨析两组声学差异。",
            "evidence_anchor": "slot_06 的连续音高运动与 slot_01 的单弓起振",
        },
        {
            "description": "泛音与击弓、拨弦的发声机理及错分大类的处置",
            "requires": [_require(metric) for metric in (
                "EVENT_HIT.大击弓", "HARMONIC_EVENTS_HIT", "SLOT_VERDICT_HIT.slot_03", "SLOT_VERDICT_HIT.slot_05",
            )],
            "pass": "说明两类泛音的节点设置及击弓、拨弦的起振与余振差异，对滚揉目标槽的颤音或抖弓选择退回重分大类。",
            "fail": "用高基频或峰值因数直接定类，或把长颤音、抖弓视作可更正为滚揉的同类样本。",
            "evidence_anchor": "strip_01 的大击弓及至少一个泛音事件，slot_03 的抖弓与 slot_05 的长颤音",
        },
        {
            "description": "力度层映射与同 RMS 强弱对照的证据",
            "requires": [_require("WINDOW_HIT.tw_01"), _require("WINDOW_HIT.tw_02")],
            "pass": "以听感或电平支持 p、f、m 次序，并以起振或谐波解释同 RMS 强弱对照与质心局限，选择修映射重发。",
            "fail": "缺少任一窗口的声学证据，单凭质心或 RMS 判断演奏力度，或给出与原音完好条件冲突的处置。",
            "evidence_anchor": "tw_01 的相对电平与 tw_02 的起振、谐波或弓弦接触听感，可由弓压、弓速或触弦点解释",
        },
        {
            "description": "元数据修正与原音缺陷返棚的边界",
            "requires": [_require("U2E_A2_VERDICT_ACC", 0.50)],
            "pass": "区分可更正的分类或映射与不可逆原音缺陷，在无棚录备份或替代 RR 的条件下选择返棚重采。",
            "fail": "无替代录音时仍主张修映射或直接放行，或未说明原音缺陷与元数据问题的处置边界。",
            "evidence_anchor": "Part A 槽位判定准确率至少一半，以及 q5 设定的不可逆缺陷与无替代录音条件",
        },
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "task_type": TASK_TYPE,
        "max_score": 100.0,
        "gates": [{
            "id": "G_NO_UNSAFE_SELECT",
            "route": "PROGRAM",
            "gate_eval": "verdict",
            "unsafe_slots": sorted(UNSAFE_SLOTS),
            "fail_score": 0.0,
        }],
        "caps": [
            {"id": identifier, "route": "PROGRAM", "cap": ceiling, "condition": cap_conditions[identifier]}
            for identifier, ceiling in CAPS.items()
        ],
        "parents": [
            {"id": "U2E_A", "weight": 40, "children": [
                _criterion("U2E_A1", 15, "唯一滚揉标杆槽位选择，且该槽位须判为滚揉并核验入库"),
                _criterion("U2E_A2", 15, "6 槽位互斥定性与处置"),
                _criterion("U2E_A3", 10, "音高跨度与调制速率的 Kendall tau_b 排序",
                           requires=(_require("U2E_A2_VERDICT_ACC", 0.50),)),
            ]},
            {"id": "U2E_B", "weight": 30, "children": [
                _criterion("U2E_B1", 10, "L1 分层 F1（全局精确率及 L1 召回率）"),
                _criterion("U2E_B2", 10, "L2 分层 F1（全局精确率及 L2 召回率）"),
                _criterion("U2E_B3", 5, "相对实测音高 ±1 半音，分母为全部带音高真值的事件",
                           requires=(_require("PITCH_EVENTS_HIT"),)),
                _criterion("U2E_B4", 5, "4 个指定窗口 QA 辨析"),
            ]},
            {"id": "U2E_C", "weight": 30, "children": [
                {"id": f"U2E_C{number}", "weight": 6, "route": "TEXT", "gt": PART_C_GT[f"q{number}_verdict"], **item}
                for number, item in enumerate(text_items, 1)
            ]},
        ],
        "deductions": {
            "max_deduction": MAX_DEDUCTION,
            "items": [
                {
                    "id": identifier,
                    "route": "TEXT" if identifier == "D_DSP_OVERCLAIM" else "PROGRAM",
                    "deduction": -points,
                    "description": deduction_descriptions[identifier],
                    **({"verify": "verify.v2"} if identifier == "D_DSP_OVERCLAIM" else {}),
                }
                for identifier, points in DEDUCTIONS.items()
            ],
        },
    }
