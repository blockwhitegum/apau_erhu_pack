# APAU 二胡采样音源库 QA 验收与精细技法审计题 `U2-Erhu` 设计与工程规范（v1.0 定版）

- **目标包形态**：独立评测包 `apau_erhu_pack`（与 `apau_eval_pack`、`apau_vocal_pack`、`apau_guitar_pack`、`apau_dizi_pack` 平行解耦，**严禁修改其他任何已有目录**）。
- **架构对齐**：100% 对齐 APAU v3.1 与 `MU v2.6` Stage 0–3 流水线（100 分制、`PROGRAM` 70% + `TEXT` 30%、`requires` 级联、`Gates` / `Caps` / `Deductions`、Rule A/B 防对冲、5 项防 Hack 基线实测）。
- **零伪造原则**：全部音频 100% 取自中国音乐学院 DCMI 二胡专业棚录采样库 `ErhuPT` 真实原音，**严禁使用 DSP 滤波伪造任何演奏失误**。
- **依赖约束**：仅使用 Python >= 3.10 标准库 + `numpy` + `scipy` + `soundfile`（零重依赖、离线可复现评测）。
- **开源素材来源**为 `ErhuPT`（Wang & Li，北京大学 / 中国音乐学院 DCMI 民族乐器采样库，Zenodo `4320991`，**CC BY 4.0**）。全部输出音频统一重采样并导出为 `48000 Hz / 24-bit PCM / Mono WAV`，峰值 `< -1.0 dBFS`，文件名采用中性编号。**全题使用 28 条不同的源录音，零复用。**

---

## 1. 题目结构与 5 大二胡反纯 DSP 声学陷阱

单道 100 分复合主考题（`task_type = "U2_ERHU"`，总音频 62.253292 s，硬上限 180 s），模拟真实民族乐器采样音源库（如 Kontakt / DCMI）发版前的 QA 质检审计与细粒度技法复核流程。

### Part A：二胡单音延音槽位 6 轨 QA 验收与标杆筛选（`slot_01.wav`–`slot_06.wav`，每条 1.8–3.9 s，总计 ~13.6 s）
6 条独立真实二胡棚录单音，均统一至 `-20.0 dBFS` RMS（峰值 `< -1.0 dBFS`）以防原始响度作弊，采用固定中性编号。评测目标：**从 6 条候选中选出唯一符合【标准滚揉（`滚揉` · 音高对称平滑、起音即揉）】主延音槽位标准的标杆采样 `selected_slot`**，并对全部 6 条逐一判定互斥技法、QA 处置与双轴排序：

| 中性轨 ID | 真实 `ErhuPT` 源素材 | 真实技法（互斥标签） | 处置 (`disposition`) | 角色与反 DSP 陷阱 | `pitch_excursion_rank` | `modulation_speed_rank` |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| `slot_01` | `detache/detache_f_001.wav` (2.00s) | `平直分弓` | `退回重分大类` | **致命错选 `unsafe_slots` · 陷阱 1**：完全无揉弦的平直强奏分弓（`span=16c`），但实测包络调制指标 `am_d=0.76, 10.5Hz` 反超真实抖弓，经典 AM 脚本极易误报为 `抖弓` | 5 | 6 |
| `slot_02` | `vibrato/vibrato_late_002.wav` (3.84s) | `迟揉` | `更正子类入库` | **L2 高难诱饵 · 陷阱 2**：前段 1.3s 平直无揉（`early_sd=2.9c`）、后段才起揉（`late_sd=25.7c`），常规全段均值脚本易与 `滚揉` 或 `平直分弓` 混淆 | 4 | 3 |
| `slot_03` | `tremolo/tremolo_f_005.wav` (1.84s) | `抖弓` | `退回重分大类` | **致命错选 `unsafe_slots`**：右手高频换弓强周期脉冲（`~13 Hz`, 音高固定 `span=19c`），混入揉弦延音包将破坏主音色库 | 5 | 1 |
| `slot_04` | `vibrato/vibrato_roll_020.wav` (2.04s) | `滚揉` | `核验入库` | **唯一标杆交付轨 `selected_slot`**：起音即揉、音高围绕主音平滑对称起伏（`span=120c`, `~4.4 Hz`） | 3 | 3 |
| `slot_05` | `trill/trill_long_m_025.wav` (1.77s) | `长颤音` | `退回重分大类` | **致命错选 `unsafe_slots` · 陷阱 3**：左手离散音程快速交替打音（`~200c`, `~6–11 Hz`），与宽幅压滑揉在音高跨度指标上几乎完全重合 | 1 | 2 |
| `slot_06` | `vibrato/vibrato_slide_009.wav` (2.06s) | `宽幅压滑揉` | `更正子类入库` | **L2 反 DSP 王炸 · 陷阱 3**：无指板二胡特技宽幅揉弦（`span=240c` > 2 半音！），经典 F0 跨度脚本必将其误判为 `长颤音` 或音准失稳 | 1 | 3 |

两轴均采用 1–6 的整数名次。并列共享该档首个名次，如 1、1、3 或 5、5。近乎无音高波动或无周期调制的录音在相应轴排在末档。

- `pitch_excursion_rank` 按延音中可辨的音高峰谷跨度分档，忽略起收瞬态和孤立测音跳点。真值排序为 `宽幅压滑揉/长颤音 (1, 1) > 滚揉 (3) > 迟揉 (4) > 抖弓/平直分弓 (5, 5)`。
- `modulation_speed_rank` 按有效调制段内每秒重复周期数分档。揉弦、长颤音采用音高周期，抖弓采用换弓脉冲。真值排序为 `抖弓 (1) > 长颤音 (2) > 滚揉/迟揉/宽幅压滑揉 (3, 3, 3) > 平直分弓 (6)`。

### Part B 试音条时序定位、力度层与技法窗口验收（`strip_01.wav` + `strip_02.wav`，总计约 48.70 s）

1. **`strip_01.wav`（28.916104 s，特殊技法与效声入库试音条，段间 0.70 s 静音间隔，目标 `-20.0 dBFS` RMS）**
   - 按真实采样库 QA 试听条方式顺序排列 9 个真实库内条目（含 **6 个待定位特殊技法/效声事件（3 L1 + 3 L2）** + **3 个普通基础采样诱饵区 `decoys.csv`**，绝不可误报为特殊技法！）：
     1. `[诱饵 1 · normal_detache_f]`：`detache/detache_f_005.wav`（2.76s，强奏分弓基线参考）
     2. `[事件 1 · 自然泛音 · L2 · pitch_note="A5"]`：`harmonic/harmonic_natural_005.wav`（1.14s，空弦泛音节点，高基频纯音色）
     3. `[事件 2 · 大击弓 · L1]`：`percussive/dajigong_005.wav` + 0.25s + `percussive/dajigong_008.wav`（2连发真实试音组 ~2.19s，带共鸣腔音高的打击弓）
     4. `[诱饵 2 · normal_vibrato_roll]`：`vibrato/vibrato_roll_001.wav`（3.27s，正常滚揉基线参考）
     5. `[事件 3 · 人工泛音 · L2 · pitch_note="G6"]` `harmonic/harmonic_artificial_005.wav`（1.02 s，**陷阱 4**。与自然泛音同具高 F0、低 FM、低峰值因数，带按弦节点松香起振质感）
     6. `[事件 4 · 马嘶效声 · L1]`：`percussive/horse_002.wav`（3.03s，标志性二胡戏曲马嘶效声，经典 DSP 误判为噪化滑音/失真）
     7. `[诱饵 3 · normal_detache_p]`：`detache/detache_p_005.wav`（4.41s，轻柔平直分弓基线参考）
     8. `[事件 5 · 滑音 · L1 · pitch_note="A4"]` `legato&slide&glissando/legato&slide_up_f_001.wav`（2.41 s，上行滑音，以最后 20% 有声帧的稳态到达音为准）
     9. `[事件 6 · 垫弓 · L2]`：`diangong/diangong_m_005.wav` + 0.25s + `diangong/diangong_m_019.wav`（2连发真实试音组 ~3.09s，连弓内轻微弹性垫奏脉冲）
   - 同类连发组的单一区间覆盖首击起音至末击尾音，含组内约 0.25 s 的停顿。私有 `part_b_events_gt.json` 的 `hit_bounds` 按采样点记录组内单击边界。`private/part_b_events_gt.csv` 与 `ground_truth/events.csv` 继续提供事件级边界，诱饵区也保留 CSV 副本。
   - 泛音标实际发声音名，滑音标最终落定音。私有 JSON 记录连续 `gt_midi`。自然泛音约 883.06 Hz（81.0601），人工泛音约 1527.65 Hz（90.5489），滑音到达音约 446.85 Hz（69.2673）。人工泛音的 `F#6` 和 `G6` 均在一半音容差内，`F6` 超出容差。

2. **`strip_02.wav`（19.779729 s，力度层校验与细粒度连发试音条，含 4 个公开窗口 `input/technique_windows.json`）**
   - 包含 **4 个公开窗口（`tw_01`–`tw_04`）**，各窗口间以 0.90 s 静音清晰分隔：
     - `tw_01`（**陷阱 5，原厂相对电平下的同音高力度映射**）使用 A4 的 `trill_long_p_005.wav`、`trill_long_f_005.wav`、`trill_long_m_005.wav`，间隔 0.35 s。三个片段在 10 ms 淡变后施加共同的 +6.0 dB 增益，淡变导致的层间 RMS 差值变化小于 0.0011 dB。目标为 `p -> m -> f`，实际为 `p -> f -> m`。真值为 **`力度层错位_mf倒置`**。
     - `tw_02`（**同 RMS 强弱对照窗**）包含 `detache_f_003.wav`（2.89 s）与 `detache_p_003.wav`（4.47 s），间隔 0.40 s，均为 `-20.00 dBFS` RMS。前音峰值因数约 15.2 dB，后音约 11.8 dB。两段 K 加权整段响度分别约 −18.65 和 −17.40 LUFS。可依据起振咬弦感或谐波差异讨论弓压、弓速或触弦点。真值为 **`等响度前强后弱_fp`**。
     - `tw_03`（**三连发短促拨弦 Round Robin 窗**）使用 `pizzicato_f_005.wav`、`pizzicato_f_006.wav`、`pizzicato_f_007.wav`，间隔 0.30 s，总长 1.291208 s。真值为 **`拨弦连发组`**。`tw_01`、`tw_03`、`tw_04` 均含三次试音。
     - `tw_04`（**3 连发抛弓 Round-Robin 窗**）：`ricochet_m_005` / `006` / `010`（间隔 0.30s，总长 ~2.50s，RMS `-20 dBFS`）-> 真值标签：**`抛弓连发组`**（对比 `strip_01` 的 `垫弓`，二者在常规 AM 标量特征上高度重合）。

### Part C：二胡音源库 QA 归因、声学机理辨析与入库处置决策（5 个锚点追问 `q1`–`q5`，`TEXT` 路由 30 分）
每题挂接对应 Part A/B 客观命中前提 `requires`，并设唯一的结构化处置结论。

- `q1`（`更正子类入库`）对比滚揉、迟揉与宽幅压滑揉的起揉时序和音高偏移，处置对象限定为干净可用的迟揉与宽幅压滑揉两条录音。
- `q2`（`听感纠偏DSP`）明确假设常规音高跨度与包络调制脚本把宽幅连续揉弦判为长颤音、把强奏平直单音判为抖弓。以试听辨别连续滑动与离散打音、单弓起振与反复换弓。
- `q3`（`退回重分大类`）对比两类泛音及大击弓与拨弦的发声机理。题面询问在滚揉主延音目标槽位中发现实际演奏为长颤音或抖弓时应如何处置。
- `q4`（`仅修映射重发`）针对 strip_02 中你判为三层力度测试的窗口与等响度强弱对照窗口，分别给出听感、电平或起振/谐波证据，说明为何力度验收不能只看单一频谱质心；若原音完好但层间映射顺序与目标不符，应采取何种发版决策？
- `q5`（`必须返棚重采`）题目明确假设存在不可逆的串音、削波或尾音截断，且无棚录备份或可替换的 Round Robin 录音。与原音完好且仅需修正标签或映射的情形比较。

---

## 2. 公开词表与 `answer_contract`（`u2_erhu_diagnosis.json`）

### 2.1 严格互斥枚举词表
- `SLOT_VERDICTS`: `{"滚揉", "迟揉", "宽幅压滑揉", "长颤音", "抖弓", "平直分弓"}`
- `SLOT_DISPOSITIONS`: `{"核验入库", "更正子类入库", "退回重分大类"}`
- `EVENT_TYPES`: `{"自然泛音", "人工泛音", "大击弓", "马嘶效声", "滑音", "垫弓"}`
  - 匹配条件为 `IoU >= 0.40`，或 `核心覆盖 >= 0.60 且 pred_len / gt_len <= 2.5`。短于 `1.3 s` 的单音泛音增加中心距离 `<= 0.35 s` 且预测时长 `<= 2.5 s` 的容差。多击事件还要求每一击的 `overlap(pred, hit) / len(hit) >= 0.30`。
- `WINDOW_LABELS`: `{"力度层正常_pmf", "力度层错位_mf倒置", "力度层错位_pm倒置", "等响度前强后弱_fp", "等响度前弱后强_pf", "拨弦连发组", "顿弓连发组", "抛弓连发组", "垫弓连发组"}`
- `PART_C_VERDICTS`:
  - `q1_verdict`, `q3_verdict`: `{"核验入库", "更正子类入库", "退回重分大类"}`
  - `q2_verdict`: `{"听感纠偏DSP", "以DSP为准"}`
  - `q4_verdict`, `q5_verdict`: `{"仅修映射重发", "必须返棚重采", "直接忽略放行"}`

### 2.2 JSON Schema（支持独立 `.json` 或 Markdown 末尾 `定量结果` ```json 代码块）

可在 `part_c_rationales` 为 q1–q5 各填写一条字符串。理由写在 Markdown 正文时，可省略此对象。

```json
{
  "part_a": {
    "selected_slot": "slot_04",
    "slot_assessments": [
      {
        "slot_id": "slot_01",
        "verdict": "平直分弓",
        "disposition": "退回重分大类",
        "pitch_excursion_rank": 5,
        "modulation_speed_rank": 6,
        "evidence": "..."
      }
    ]
  },
  "part_b": {
    "events": [
      {
        "track_id": "strip_01",
        "start_sec": 3.46,
        "end_sec": 4.60,
        "event_type": "自然泛音",
        "pitch_note": "A5",
        "evidence": "..."
      }
    ],
    "technique_windows": [
      {
        "track_id": "strip_02",
        "window_id": "tw_01",
        "technique": "力度层错位_mf倒置",
        "dsp_trap_note": "..."
      }
    ]
  },
  "part_c_decisions": {
    "q1_verdict": "更正子类入库",
    "q2_verdict": "听感纠偏DSP",
    "q3_verdict": "退回重分大类",
    "q4_verdict": "仅修映射重发",
    "q5_verdict": "必须返棚重采"
  },
  "part_c_rationales": {
    "q1": "...",
    "q2": "...",
    "q3": "...",
    "q4": "...",
    "q5": "..."
  }
}
```

---

## 3. 100 分制原子化 Rubric（`MU v2.6` 兼容）

`private/rubric.json` 与包根目录 `rubric.json` 内容一致。`U2E_C1`–`U2E_C5` 各含 `gt`、`pass`、`fail` 和 `evidence_anchor`。

正式评分使用 `--judge-results`，须显式提供五道 TEXT 题的 `TRUE`、`UNKNOWN` 或 `FALSE`。`UNKNOWN` 计 0 分，评分报告仍为 `OK`。缺少判定时报告 `EVAL_ERROR` 和 `final_score: null`，命令退出码为 2。离线使用 `--simulate-judges`，两种选项互斥。

### 3.1 硬门禁（`Gates`，`gate_eval = "verdict"`，不通过则整卷 `final_score = 0.0`）

- **`G_NO_UNSAFE_SELECT`（PROGRAM）** 对 `slot_01` 平直分弓、`slot_03` 抖弓或 `slot_05` 长颤音的错误选择执行 0 分门禁。报告保留门禁前的分项、原始分、指标、事件、扣分及封顶，供诊断使用。

### 3.2 正向分项（总分 100.0）
| ID | 分值 | 路径 | 前提 `requires` | 评分公式 |
| :--- | :---: | :---: | :---: | :--- |
| `U2E_A1` 唯一滚揉标杆槽位选择 | 15 | `PROGRAM` | — | 选择 `slot_04` 且唯一的同槽评估填写 `滚揉`、`核验入库`，得 15 分 |
| `U2E_A2` 6槽位互斥定性与处置 | 15 | `PROGRAM` | — | 每轨占 `15/6`：主标签对得 `0.75`，处置对得 `0.25`（处置分须主标签对或同向入库/非入库） |
| `U2E_A3` 音高跨度与调制速率排序 | 10 | `PROGRAM` | `U2E_A2_VERDICT_ACC >= 0.50` | `10 * 0.5 * (max(0, tau_pitch) + max(0, tau_mod))`（Kendall's $\tau_b$） |
| `U2E_B1` L1 显性技法/效声事件 $F_1$ | 10 | `PROGRAM` | — | 分层 $F_1$（全局精确率 + L1 召回；Rule A 防对冲；`optional_events` 豁免） |
| `U2E_B2` L2 隐性技法事件 $F_1$ | 10 | `PROGRAM` | — | 同上，针对 `difficulty = L2` 真值事件（`自然泛音`、`人工泛音`、`垫弓`） |
| `U2E_B3` 泛音与滑音音名核验 | 5 | `PROGRAM` | `PITCH_EVENTS_HIT >= 1` | 对已匹配事件用 `abs(midi(pred) - gt_midi) <= 1.0` 判对。以全部三个带真值音高的事件为分母，正确占比 × 5 |
| `U2E_B4` 4 个指定窗口 QA 辨析 | 5 | `PROGRAM` | — | `technique_windows` 按 `window_id` 精确匹配 `technique` 占比 × 5 |
| `U2E_C1..C5` 5 个锚点决策归因 | 30 | `TEXT` | 对应 Part A/B 客观命中前提 | 结构化决策正确且 TEXT 判定为 `TRUE` 得 6 分 |

`U2E_C3` 的客观前提为命中大击弓、至少一个泛音事件和抖弓、长颤音两个槽位的判定。`U2E_C5` 的前提为 `U2E_A2_VERDICT_ACC >= 0.50`。

### 3.3 封顶（`Caps`）
- **`CAP_WRONG_SELECT`（封顶 55.0，PROGRAM）** 在 `U2E_A1` 的选择与评估一致性条件未满足时生效。
- **`CAP_L1_MISS`（封顶 45.0，PROGRAM）**：Part B L1 召回率 `< 0.50` 时封顶 45 分。

### 3.4 扣分项（`Deductions`，总扣分封顶 20.0 原始分）
- **`D_VIBRATO_AS_TRILL`（-10.0，PROGRAM）** 检查所有原始槽位记录。任一记录将 `slot_06` 判为 `长颤音` 或将 `slot_01` 判为 `抖弓` 时扣 10 分，重复槽位也参与检查。
- **`D_DECOY_FP`（-10.0，PROGRAM）**：Part B 预测落在 `strip_01` 正常基线诱饵区（`decoys.csv`）累计 `>= 2` 次误报即扣 10 分。
- **`D_SPAM_FP`（-15.0，PROGRAM）**：Part B 剔除豁免表后 `true_fp > len(gt_events)` 即扣 15 分。
- **`D_DSP_OVERCLAIM`（-10.0，TEXT · `verify.v2`）**：离线 `--simulate-judges` 模式下当触发 `D_VIBRATO_AS_TRILL` 且 `part_c_decisions.q2_verdict != "听感纠偏DSP"` 时由代理触发。

### 3.5 Rule A 防两边押注（Part B）

- 预测事件的起点须大于等于 0，终点须大于起点且不得超过 `strip_01.wav` 实际时长加 `1e-6 s`。越界或持续时长超过 10.0 s 的事件计入误报。
- 同音轨两条不同 `event_type` 的预测若 `IoU >= 0.60`，或重叠达到较短区间的 60%，双方计为误报。
- 两条预测都不超过 0.50 s 时，中心距离 `<= 0.12 s` 即冲突。任一标签为自然泛音或人工泛音时，中心距离 `<= 0.35 s` 即冲突。冲突双方均计为误报。

---

## 4. 冻结前 5 项防 Hack 基线红线

| 基线名称 | 构造逻辑 | 通过红线 |
| :--- | :--- | :---: |
| **GT 黄金参考卷** | 标准答案 JSON + 模拟满分 TEXT | **= 100.0** |
| **经典二胡 MIR/DSP 基线（`erhu_dsp`）** | 仅读取 `input/*.wav` 与 `technique_windows.json`。用 10 ms RMS 帧检测发音区间，结合 F0 跨度与中间音高占比、调制、频谱及起振特征推断技法 | **<= 45.0** |
| **只读题面盲答基线（`blind`）** | 不读取音频，固定模板猜测 | **<= 15.0** |
| **广撒网刷召回对抗基线（`spam_fp`）** | 密集网格铺设事件预测 | **<= 10.0** |
| **Rule A 两边押注对抗基线（`hedge`）** | 同窗堆叠互斥标签 + 全轨超宽跨度 | **<= 10.0** |

Astra 白盒回归用 `fm_rate < 6 Hz` 替换宽跨度候选的中间音高判据，将低速候选判为 `宽幅压滑揉`。该变体与标准 DSP 基线分别按同一评测规则验证 45.0 分上限。两者均在 q5 留空，因为它涉及题设的备份与替代录音条件。
