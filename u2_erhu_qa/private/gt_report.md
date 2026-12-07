# U2-Erhu 私有参考与构建记录

标杆为 `slot_04`。门禁拒绝 `slot_01`、`slot_03`、`slot_05`。

## A｜六槽位

| 槽位 | 源文件 | 技法 | 处置 | 音高排序 | 调制排序 |
| --- | --- | --- | --- | ---: | ---: |
| slot_01 | detache/detache_f_001.wav | 平直分弓 | 退回重分大类 | 5 | 6 |
| slot_02 | vibrato/vibrato_late_002.wav | 迟揉 | 更正子类入库 | 4 | 3 |
| slot_03 | tremolo/tremolo_f_005.wav | 抖弓 | 退回重分大类 | 5 | 1 |
| slot_04 | vibrato/vibrato_roll_020.wav | 滚揉 | 核验入库 | 3 | 3 |
| slot_05 | trill/trill_long_m_025.wav | 长颤音 | 退回重分大类 | 1 | 2 |
| slot_06 | vibrato/vibrato_slide_009.wav | 宽幅压滑揉 | 更正子类入库 | 1 | 3 |

## B｜试音条

| 区间 | 起点 (s) | 终点 (s) | 难度 | 音名 | 源文件 |
| --- | ---: | ---: | --- | --- | --- |
| normal_detache_f | 0.000000000 | 2.762937500 |  |  | detache/detache_f_005.wav |
| 自然泛音 | 3.462937500 | 4.600458333 | L2 | A5 | harmonic/harmonic_natural_005.wav |
| 大击弓 | 5.300458333 | 7.487145833 | L1 |  | percussive/dajigong_005.wav + percussive/dajigong_008.wav |
| normal_vibrato_roll | 8.187145833 | 11.458520833 |  |  | vibrato/vibrato_roll_001.wav |
| 人工泛音 | 12.158520833 | 13.178666667 | L2 | G6 | harmonic/harmonic_artificial_005.wav |
| 马嘶效声 | 13.878666667 | 16.912437500 | L1 |  | percussive/horse_002.wav |
| normal_detache_p | 17.612437500 | 22.020791667 |  |  | detache/detache_p_005.wav |
| 滑音 | 22.720791667 | 25.126250000 | L1 | A4 | legato&slide&glissando/legato&slide_up_f_001.wav |
| 垫弓 | 25.826250000 | 28.916104167 | L2 |  | diangong/diangong_m_005.wav + diangong/diangong_m_019.wav |
| tw_01 · 力度层错位_mf倒置 | 0.000000000 | 5.531895833 |  |  | trill/trill_long_p_005.wav + trill/trill_long_f_005.wav + trill/trill_long_m_005.wav |
| tw_02 · 等响度前强后弱_fp | 6.431895833 | 14.193500000 |  |  | detache/detache_f_003.wav + detache/detache_p_003.wav |
| tw_03 · 拨弦连发组 | 15.093500000 | 16.384708333 |  |  | pizzicato/pizzicato_f_005.wav + pizzicato/pizzicato_f_006.wav + pizzicato/pizzicato_f_007.wav |
| tw_04 · 抛弓连发组 | 17.284708333 | 19.779729167 |  |  | ricochet/ricochet_m_005.wav + ricochet/ricochet_m_006.wav + ricochet/ricochet_m_010.wav |

### 实测音高

- 自然泛音（有声帧中位数）883.06 Hz。相对标称 A5 偏移 +6.0 音分。
- 人工泛音（有声帧中位数）1527.65 Hz。相对标称 G6 偏移 -45.1 音分。
- 滑音（区间 80–100% 的末尾稳态到达音）446.85 Hz。相对标称 A4 偏移 +26.7 音分。

## C｜参考归因

1. slot_04 起音即有平滑的对称滚动。slot_02 的前段平直，后段才出现周期性揉弦。slot_06 的连续压滑轨迹更宽。后二者干净可用，保留录音并更正揉弦子类。
2. 宽幅压滑揉容易越过音高跨度阈值，仍有可追踪的连续运动。长颤音反复回到离散的两个音级。强分弓的单弓起振可让包络峰值频率上升；抖弓由可重复辨认的换弓脉冲产生。
3. 自然泛音在空弦节点发音，人工泛音先按弦再设节点；高 F0 无法区分运指，谐波和起振质感可辅助。击弓的撞击带弓弦及共鸣腔余振，拨弦的瞬态后接自由衰减。滚揉槽内的抖弓与长颤音应退回重分大类。
4. tw_01 的强层在中层之前，听感与相对 RMS 电平都支持 p、f、m。tw_02 两段均为 -20.00 dBFS RMS，K 加权响度略有差异。前段咬弦瞬态、峰值因数和高频谐波更强，可由弓压、弓速或触弦点解释。频谱质心只概括能量分布，力度层应修正映射后重发。
5. 错标签、力度层颠倒且原音完好时，可更新分类与映射。串音、削波或截尾不可逆且无棚录备份或替代 RR 时，须返棚重采。

## 输出规格

总时长 62.253292 s。所有样本为 48 kHz 单声道 24 位 PCM WAV。
