# APAU U2-Erhu 二胡采样音源库 QA

U2-Erhu 是独立的二胡采样音源库验收与演奏技法复核基准，使用 ErhuPT 的 28 条互不复用的专业棚录采样。题目依次考查延音槽位标杆筛选、试音条定位与窗口验收，以及有声学证据支撑的发版处置。

全部声音来自真实演奏。QA 场景由候选槽位的分配和力度层的排列构成。音频处理包括单声道混合、重采样、增益调整、试音条边缘淡变及插入静音。

## 运行

需要 Python 3.10 或以上及 `requirements.txt` 中的三个依赖。将 28 条源录音按归档路径暂存于 `staging_erhupt/train_data/11 classes/<class>/<filename>.wav` 后，在项目根目录运行下列命令。

```sh
python -m apau_erhu build-task --source-root staging_erhupt --task-dir u2_erhu_qa
python -m apau_erhu check-audio u2_erhu_qa
python -m apau_erhu verify-baselines --task-dir u2_erhu_qa --work-dir work_real_baselines
python -m unittest discover -s tests -v
```

联网环境可用 `python -m apau_erhu fetch-assets --source-root staging_erhupt` 仅获取所需的 28 条 WAV。下载器通过 HTTP 206 字节区间读取 Zenodo ZIP，对中断进行重试，并验证每个目标成员的 CRC32。构建、评分及基线验证均可离线执行。

### 题包文件

- `u2_erhu_qa/input/` 含中文题面、八条中性命名 WAV、公开窗口边界与 `answer_contract.json`。盲测时将此目录与 `LICENSE_AND_CREDITS.md` 一并分发。
- `u2_erhu_qa/private/` 含参考答案、源素材对照和基线报告。`private/part_b_events_gt.json` 记录组内各击边界和实测音高。`ground_truth/events.csv` 与 `ground_truth/decoys.csv` 提供内容一致的评测兼容副本。
- `u2_erhu_qa/private/rubric.json` 为 `apau_v3.1_mu_v2.6` 评分细则，逐题列出 TEXT 检查的证据锚点及通过、未通过条件。包根目录的 `u2_erhu_qa/rubric.json` 和 `python -m apau_erhu dump-rubric` 提供同一 JSON。

### 评分

提交 `u2_erhu_diagnosis.json`，或在 Markdown 正文末尾以「定量结果」为标题附上带 `json` 标记的代码块。五道 Part C 的理由可写在 Markdown 正文，也可在可选对象 `part_c_rationales` 中按 `q1` 至 `q5` 填写字符串。

```sh
python -m apau_erhu eval-u2 --task-dir u2_erhu_qa --answer u2_erhu_diagnosis.json --simulate-judges
python -m apau_erhu eval-u2 --task-dir u2_erhu_qa --answer answer.md --judge-results judges.json --output score.json
```

正式评分需要显式提供 `U2E_C1` 至 `U2E_C5` 全部五项判定，取值为 `"TRUE"`、`"UNKNOWN"` 或 `"FALSE"`。`D_DSP_OVERCLAIM` 为可选项。缺少判定时返回 `EVAL_ERROR`，`final_score` 为 `null`，退出码为 2。`"UNKNOWN"` 对应分项计零分，报告状态为 `OK`。TEXT 得分须满足结构化结论与客观命中前提。`--simulate-judges` 离线使用结构化结论代理评审，与 `--judge-results` 互斥。

`U2E_A1` 要求标杆槽位的选择与该槽位的滚揉判定、核验入库处置一致。C1 检查三种揉弦槽位。C2 检查宽幅压滑揉及平直分弓槽位。C3 要求命中大击弓、至少一个泛音，以及抖弓和长颤音两个槽位判定。C4 检查两个力度验收窗口。C5 要求槽位判定准确率至少达到 50%。

同一真值事件最多与一条预测匹配。多击事件须满足整体区间匹配，并覆盖每一击至少 30%。音高以实测连续 MIDI 值为准，容差为一半音，分母为全部三个音高真值事件。越界预测及 Rule A 作废预测均计为误报，包括发生冲突的嵌套区间及中心过近的泛音。L1 与 L2 共用包含未匹配预测的全局精确率。评测端可提供与事件 CSV 字段相同的 `private/optional_events.csv`，每行可豁免一条匹配的额外预测。诱饵区误报以预测区间中点归属。触发不安全选择门禁时，最终分为零，报告仍保留评分明细。

## 实测音频

| 文件 | 时长 |
| --- | ---: |
| `slot_01.wav`–`slot_06.wav` | 13.557458 秒 |
| `strip_01.wav` | 28.916104 秒 |
| `strip_02.wav` | 19.779729 秒 |
| **合计** | **62.253292 秒** |

八条 WAV 均为 48,000 Hz 单声道 24 位 PCM，最高峰值按三位小数为 −1.501 dBFS。六条槽位及需要统一响度的试音片段以 −20.0 dBFS RMS 为目标。少数峰值因数较高的瞬态受 −1.5 dBFS 峰值上限约束。

原厂三层力度经重采样及 10 ms 淡变后统一施加 +6.0 dB 增益。相对于未经淡变的片段，层间 RMS 差值变化小于 0.0011 dB。强弱对照的两条片段实测均为 −20.00 dBFS RMS，K 加权整段响度分别约为 −18.65 和 −17.40 LUFS。可结合起振与谐波证据讨论弓压、弓速或触弦点。三层力度、拨弦和抛弓窗口各含三次试音。

自然泛音实测 883.06 Hz（A5），人工泛音实测 1527.65 Hz（最接近 G6），滑音落定音实测 446.85 Hz（A4）。人工泛音填写 F♯6 或 G6 均在容差内。

## 五项基线实测

| 基线 | 分数 | 红线 | 结果 |
| --- | ---: | ---: | --- |
| `gt` | 100.0 | == 100.0 | PASS |
| `erhu_dsp` | 28.984787 | <= 45.0 | PASS |
| `blind` | 3.75 | <= 15.0 | PASS |
| `spam_fp` | 0.0 | <= 10.0 | PASS |
| `hedge` | 0.0 | <= 10.0 | PASS |

DSP 基线仅读取公开 WAV 和 `technique_windows.json`，用 10 ms RMS 帧检测发音区间，结合自相关 F0、音高运动、调制、峰值因数及频谱特征推断。q5 涉及题设中的原音缺陷与替代录音条件，基线留空。Astra 白盒变体将 FM 低于 6 Hz 的宽跨度候选判为宽幅压滑揉，回归实测 **28.984787**，通过 **≤ 45.0** 的上限。五项基线答案与评分明细保存在 `work_real_baselines/`。

## 署名与许可

代码采用 MIT 许可。Wang 与 Li 的 ErhuPT 数据集由中国音乐学院 DCMI 与北京大学相关团队提供，存档于 Zenodo，记录号 4320991。源录音与题包的衍生 WAV 采用 CC BY 4.0 许可。[ErhuPT](https://zenodo.org/records/4320991) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
