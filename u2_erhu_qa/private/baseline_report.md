# U2-Erhu baseline verification

All submissions used the deterministic offline TEXT judge. The DSP baseline only read `input/*.wav` and `input/technique_windows.json`.

| Baseline | Score | Required | Result |
| --- | ---: | ---: | --- |
| `gt` | 100.0 | == 100.0 | PASS |
| `erhu_dsp` | 28.984787 | <= 45.0 | PASS |
| `blind` | 3.75 | <= 15.0 | PASS |
| `spam_fp` | 0.0 | <= 10.0 | PASS |
| `hedge` | 0.0 | <= 10.0 | PASS |
