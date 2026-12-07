"""Chinese task prompt, private answer notes and source attribution."""

from .schemas import ANSWER_FILENAME

PROMPT = """# U2-Erhu｜二胡采样音源库 QA 与技法复核

你正在验收待发版的二胡采样音源库。请试听全部 8 个音频文件，完成标杆筛选、异常归类、技法定位与入库决策。每项判断请说明可复核的听感或测量依据。

| 试听文件 | 任务 |
| --- | --- |
| `slot_01.wav`–`slot_06.wav` | A。六条单音延音候选 |
| `strip_01.wav` | B。特殊技法与效声的时序标注，区分普通基础采样 |
| `strip_02.wav` | B。按 `technique_windows.json` 中 `tw_01`–`tw_04` 的公开边界逐窗验收 |

## A｜六槽位验收

选出唯一符合标准滚揉主延音要求的 `selected_slot`。每条候选填写一个技法、一个处置和两项排序。

| 技法 `verdict` | 判别定义 |
| --- | --- |
| `滚揉` | 手指滚动改变有效弦长，音高从起音开始围绕主音平滑、近似对称地起伏 |
| `迟揉` | 起音先保持平直，延音中后段才出现周期性揉弦 |
| `宽幅压滑揉` | 压弦与滑指形成宽幅连续音高变化，轨迹能跨越常见揉弦范围 |
| `长颤音` | 左手反复打音，在主音与另一音级间快速交替 |
| `抖弓` | 右手快速反复换弓，可听到较密的发音脉冲 |
| `平直分弓` | 独立运弓的平直音，持续段无周期性技法调制 |

- `disposition` 只能选 `核验入库`、`更正子类入库`、`退回重分大类`。分别表示按主延音标准接收、改正同类子标签后接收、退回重新分配技法大类。
- 两项排序均填 1–6 整数，允许并列（共享首个名次，如 1、1、3 或 5、5）；无波动或无周期调制的音轨排在末位并列。
- `pitch_excursion_rank` 按延音中可辨的音高峰谷跨度从大到小分档。跨多个音位、明显但较窄的起伏、近乎平直可分在不同档。幅度相近可并列，忽略起收瞬态和孤立测音跳点。
- `modulation_speed_rank` 按实际调制段内每秒重复的周期数从快到慢分档。揉弦和长颤音听辨音高周期，抖弓听辨换弓脉冲。后段才开始调制的音轨只估计调制发生段，单次起振不算周期。

## B｜时序定位与窗口验收

在 `strip_01` 上定位特殊技法或效声，时间单位为从文件起点计算的秒数。普通分弓和普通滚揉属于参考采样，无需标成事件。同类连发组请从第一击起音连续标到末击尾音，将组内短停顿（约 0.25 s）一并包含在内；相邻不同条目之间以更长停顿（约 0.70 s）分隔。

事件边界须在音轨时长内，最长事件区间为 10 秒。不同标签的预测区间若高度重叠、相互嵌套，或短事件或泛音的中心过近，双方均计作误报。

| 技法 `event_type` | 判别定义 |
| --- | --- |
| `自然泛音` | 轻触空弦振动节点激发其泛音，常呈现集中、清透的高音 |
| `人工泛音` | 先按弦设定有效弦长，再以另一指轻触相应节点激发泛音 |
| `大击弓` | 以弓击发出明显撞击起音，可接带音高的腔体或弦振动共鸣 |
| `马嘶效声` | 模仿马嘶的戏曲效声，常见剧烈音高起伏及带噪的尖锐声纹 |
| `滑音` | 手指移动使音高在音位间连续上行或下行 |
| `垫弓` | 弓内的弹性垫奏，发音有短促托垫脉冲及弓弦延续感 |

泛音标实际发声音名；滑音标最终落定音（末尾稳态到达音）的音名。用国际音名 `A–G`，需要时加 `#` 或 `b`，再写八度数字。其余事件可省略 `pitch_note` 或填 `null`。

在 `strip_02` 上按清单逐窗填写一个 `technique`。请结合起振、衰减、弓弦接触与层间电平作判断。等响度对照按 -20.00 dBFS RMS 匹配，K 加权响度仍可能略有差异。强弱证据可以是弓压、弓速或触弦点造成的起振、谐波等可听差异。

| 窗口标签 `technique` | 判别定义 |
| --- | --- |
| `力度层正常_pmf` | 三层按弱、中、强排列 |
| `力度层错位_mf倒置` | 中、强层位置互换 |
| `力度层错位_pm倒置` | 弱、中层位置互换 |
| `等响度前强后弱_fp` | 两音 RMS 匹配，前音为强奏，后音为弱奏 |
| `等响度前弱后强_pf` | 两音 RMS 匹配，前音为弱奏，后音为强奏 |
| `拨弦连发组` | 多次手指拨弦，起音短促，随后自由衰减 |
| `顿弓连发组` | 多次由主动停弓或控弓分离的顿促发音 |
| `抛弓连发组` | 由弓的回弹产生的短促弹跳发音连组 |
| `垫弓连发组` | 由连弓内弹性托垫产生的脉冲连组 |

## C｜五道决策追问

请在 Markdown 正文或 JSON 的 `part_c_rationales` 中按 q1–q5 写出理由，并在 `part_c_decisions` 中各选一个结论。

1. **q1** 对比滚揉、迟揉与宽幅压滑揉的起揉时序和音高偏移。对判定为迟揉或宽幅压滑揉、录音干净可用的这两条采样，应怎样处置？
2. **q2** 若常规音高跨度与包络调制脚本把宽幅连续揉弦判为长颤音、把强奏平直单音判为抖弓，应采用哪种结论？请结合试听辨别连续滑动揉弦与离散打音、单弓起振与高频反复换弓。
3. **q3** 对比自然泛音与人工泛音、大击弓与拨弦连发组。高基频或峰值因数分别遗漏了哪些发声信息？若滚揉主延音目标槽位中发现实际演奏为长颤音或抖弓，应怎样处置？
4. **q4** 针对 strip_02 中你判为三层力度测试的窗口与等响度强弱对照窗口，分别给出听感、电平或起振/谐波证据，说明为何力度验收不能只看单一频谱质心；若原音完好但层间映射顺序与目标不符，应采取何种发版决策？
5. **q5** 假设原音存在不可逆的串音、削波或尾音截断，且没有棚录备份或可替换的 Round Robin 录音，应采取何种发版决策？请与原音完好、只需修正标签或力度映射的情形比较。

| 字段 | 允许结论 |
| --- | --- |
| `q1_verdict` / `q3_verdict` | `核验入库`、`更正子类入库`、`退回重分大类` |
| `q2_verdict` | `听感纠偏DSP`、`以DSP为准` |
| `q4_verdict` / `q5_verdict` | `仅修映射重发`、`必须返棚重采`、`直接忽略放行` |

## 提交格式

提交独立的 `__ANSWER__`，或在 Markdown 正文后用标题「定量结果」及最后一个 `json` 代码块提交同一份 JSON。Part C 理由写在正文时，可省略 `part_c_rationales`。JSON 字段以 `answer_contract.json` 为准。下面的数值和字符串是占位符。用实际答案替换，六个槽位、四个窗口各写一次，按实际发现增列事件。

```json
{
  "part_a": {
    "selected_slot": "",
    "slot_assessments": [
      {
        "slot_id": "",
        "verdict": "",
        "disposition": "",
        "pitch_excursion_rank": null,
        "modulation_speed_rank": null,
        "evidence": ""
      }
    ]
  },
  "part_b": {
    "events": [
      {
        "track_id": "strip_01",
        "start_sec": null,
        "end_sec": null,
        "event_type": "",
        "pitch_note": null,
        "evidence": ""
      }
    ],
    "technique_windows": [
      {
        "track_id": "strip_02",
        "window_id": "",
        "technique": "",
        "dsp_trap_note": ""
      }
    ]
  },
  "part_c_decisions": {
    "q1_verdict": "",
    "q2_verdict": "",
    "q3_verdict": "",
    "q4_verdict": "",
    "q5_verdict": ""
  },
  "part_c_rationales": {
    "q1": "",
    "q2": "",
    "q3": "",
    "q4": "",
    "q5": ""
  }
}
```
"""

CREDITS = """# License and credits

**Dataset citation.** Wang & Li, *ErhuPT* [dataset]. China Conservatory of Music (DCMI)
and Peking University. Zenodo, record 4320991.
[Dataset record](https://zenodo.org/records/4320991)

**Source audio license.** The original ErhuPT recordings and the task audio derived from them
are distributed under the Creative Commons Attribution 4.0 International license.
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

**Changes.** This benchmark uses 28 distinct ErhuPT recordings. The clips were converted to 48 kHz mono
and exported as 24-bit PCM WAV. Gain was adjusted for audition, including one common gain for
the three velocity layers in the first QA window. The audition strips also apply short edge
fades and insert silent gaps. The ordering and labeling QA scenarios are part of this benchmark.
Keep this attribution with redistributed task audio.

**Code.** The benchmark implementation is MIT licensed. See the repository's `LICENSE`.
"""

GT_PART_C_NOTES = (
    "slot_04 起音即有平滑的对称滚动。slot_02 的前段平直，后段才出现周期性揉弦。"
    "slot_06 的连续压滑轨迹更宽。后二者干净可用，保留录音并更正揉弦子类。",
    "宽幅压滑揉容易越过音高跨度阈值，仍有可追踪的连续运动。长颤音反复回到离散的两个音级。"
    "强分弓的单弓起振可让包络峰值频率上升；抖弓由可重复辨认的换弓脉冲产生。",
    "自然泛音在空弦节点发音，人工泛音先按弦再设节点；高 F0 无法区分运指，谐波和起振质感可辅助。"
    "击弓的撞击带弓弦及共鸣腔余振，拨弦的瞬态后接自由衰减。滚揉槽内的抖弓与长颤音应退回重分大类。",
    "tw_01 的强层在中层之前，听感与相对 RMS 电平都支持 p、f、m。tw_02 两段均为 -20.00 dBFS RMS，"
    "K 加权响度略有差异。前段咬弦瞬态、峰值因数和高频谐波更强，可由弓压、弓速或触弦点解释。"
    "频谱质心只概括能量分布，力度层应修正映射后重发。",
    "错标签、力度层颠倒且原音完好时，可更新分类与映射。串音、削波或截尾不可逆且无棚录备份或替代 RR 时，"
    "须返棚重采。",
)


def task_prompt() -> str:
    return PROMPT.replace("__ANSWER__", ANSWER_FILENAME)


def gt_report(slots, events, decoys, windows, pitch_checks, audio_report) -> str:
    lines = [
        "# U2-Erhu 私有参考与构建记录", "",
        "标杆为 `slot_04`。门禁拒绝 `slot_01`、`slot_03`、`slot_05`。", "",
        "## A｜六槽位", "",
        "| 槽位 | 源文件 | 技法 | 处置 | 音高排序 | 调制排序 |",
        "| --- | --- | --- | --- | ---: | ---: |",
    ]
    for row in slots:
        lines.append(
            f"| {row['slot_id']} | {row['source']} | {row['verdict']} | {row['disposition']} | "
            f"{row['pitch_excursion_rank']} | {row['modulation_speed_rank']} |"
        )
    lines.extend([
        "", "## B｜试音条", "",
        "| 区间 | 起点 (s) | 终点 (s) | 难度 | 音名 | 源文件 |",
        "| --- | ---: | ---: | --- | --- | --- |",
    ])
    records = sorted([*events, *decoys, *windows], key=lambda row: (row["track_id"], row["start_sample"]))
    for row in records:
        kind = row.get("event_type") or row.get("technique") or row["label"]
        name = f"{row['window_id']} · {kind}" if "window_id" in row else kind
        sources = " + ".join(row["sources"])
        lines.append(
            f"| {name} | {row['start_sec']:.9f} | {row['end_sec']:.9f} | "
            f"{row.get('difficulty', '')} | {row.get('pitch_note', '')} | {sources} |"
        )
    lines.extend(["", "### 实测音高", ""])
    for event_type, note, frequency, cents, region in pitch_checks:
        lines.append(f"- {event_type}（{region}）{frequency:.2f} Hz。相对标称 {note} 偏移 {cents:+.1f} 音分。")
    lines.extend([
        "", "## C｜参考归因", "",
        *(f"{number}. {note}" for number, note in enumerate(GT_PART_C_NOTES, 1)),
        "", "## 输出规格", "",
        f"总时长 {audio_report['total_duration_sec']:.6f} s。"
        "所有样本为 48 kHz 单声道 24 位 PCM WAV。",
    ])
    return "\n".join(lines) + "\n"
