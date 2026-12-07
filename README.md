# APAU U2-Erhu

U2-Erhu is a standalone benchmark for erhu sample-library QA and playing-technique verification. It uses 28 distinct CC BY 4.0 studio recordings from ErhuPT. The three sections test sustain selection and intake, event localization and audition-window QA, and release decisions backed by acoustic evidence.

The benchmark uses real performances for every audible example. Its QA scenarios come from assigning clips to candidate slots and ordering velocity layers. Audio preparation consists of downmixing, resampling, gain adjustment, short strip-edge fades, and inserting silence.

## Run

The package requires Python 3.10 or newer and the three libraries in `requirements.txt`. Stage the 28 required recordings at `staging_erhupt/train_data/11 classes/<class>/<filename>.wav` and run these commands from the repository root.

```sh
python -m apau_erhu build-task --source-root staging_erhupt --task-dir u2_erhu_qa
python -m apau_erhu check-audio u2_erhu_qa
python -m apau_erhu verify-baselines --task-dir u2_erhu_qa --work-dir work_real_baselines
python -m unittest discover -s tests -v
```

With network access, `python -m apau_erhu fetch-assets --source-root staging_erhupt` stages just the 28 required WAVs. It seeks in the Zenodo ZIP using HTTP 206 byte ranges, retries interrupted requests, and checks the ZIP CRC32 of every selected file. The build, evaluator, and baseline verification run offline.

### Task files

- `u2_erhu_qa/input/` contains the Chinese prompt, eight neutral WAVs, the public window bounds, and `answer_contract.json`. Distribute this directory with `LICENSE_AND_CREDITS.md` for a blind evaluation.
- `u2_erhu_qa/private/` contains the answer key, source provenance, and baseline reports. `private/part_b_events_gt.json` carries constituent hit bounds and measured pitch references. `ground_truth/events.csv` and `ground_truth/decoys.csv` mirror the private CSVs for evaluator compatibility.
- `u2_erhu_qa/private/rubric.json` contains the `apau_v3.1_mu_v2.6` rubric with evidence anchors and pass and fail criteria for each TEXT item. The root `u2_erhu_qa/rubric.json` and `python -m apau_erhu dump-rubric` provide identical copies.

### Score an answer

Submit `u2_erhu_diagnosis.json` or a Markdown answer ending in a fenced `json` block under `定量结果`. Put the five Part C explanations in the Markdown body or provide strings `q1` through `q5` in the optional `part_c_rationales` object.

```sh
python -m apau_erhu eval-u2 --task-dir u2_erhu_qa --answer u2_erhu_diagnosis.json --simulate-judges
python -m apau_erhu eval-u2 --task-dir u2_erhu_qa --answer answer.md --judge-results judges.json --output score.json
```

Formal evaluation requires explicit `"TRUE"`, `"UNKNOWN"`, or `"FALSE"` verdicts for all five keys from `U2E_C1` through `U2E_C5`. `D_DSP_OVERCLAIM` is optional. A missing receipt returns `EVAL_ERROR`, a null `final_score`, and exit code 2. `"UNKNOWN"` earns zero for that item and the report has status `OK`. TEXT credit requires the correct structured decision and its objective anchors. `--simulate-judges` uses the structured decisions as an offline proxy and is mutually exclusive with `--judge-results`.

The `U2E_A1` selection credit requires the selected reference slot's assessment to agree with its roll vibrato verdict and intake disposition. C1 uses the three vibrato verdicts. C2 uses the wide slide vibrato and straight détaché verdicts. C3 requires a large bow strike, at least one harmonic, and the correct tremolo and trill slot verdicts. C4 requires both velocity QA windows. C5 requires at least 50% slot-verdict accuracy.

Event scoring matches one prediction per reference event. A multi-hit prediction must pass the overall interval match and cover at least 30% of each hit. Pitch credit uses a one-semitone tolerance against the continuous measured MIDI value and scores against all three pitch anchors. Predictions outside the WAV or rejected by Rule A, including conflicting nested spans and near-coincident harmonic centers, count as false positives. Unmatched predictions affect the precision shared by L1 and L2. An evaluator may supply `private/optional_events.csv` with the same fields as the event CSV to exempt extra matches once per row. Decoy errors use the prediction midpoint. An unsafe selection sets the final score to zero and preserves the diagnostic breakdown.

## Verified audio

| Files | Duration |
| --- | ---: |
| `slot_01.wav`–`slot_06.wav` | 13.557458 s |
| `strip_01.wav` | 28.916104 s |
| `strip_02.wav` | 19.779729 s |
| **Total** | **62.253292 s** |

All eight WAVs are 48,000 Hz mono 24-bit PCM. The highest peak is −1.501 dBFS to three decimal places. The builder targets −20.0 dBFS RMS for the six slots and the normalized strip clips. The −1.5 dBFS peak ceiling limits gain on a few high-crest transients.

The three velocity layers share +6.0 dB of gain after resampling and the 10 ms fades. Relative RMS differences from the unfaded clips are within 0.0011 dB. The two clips in the strong–soft comparison each measure −20.00 dBFS RMS. Their K-weighted integrated loudness is approximately −18.65 and −17.40 LUFS. Attack and harmonic evidence can support interpretations based on bow pressure, bow speed, or contact point. The three-layer, pluck, and ricochet windows each contain three hits.

The natural harmonic measures 883.06 Hz (A5), the artificial harmonic 1527.65 Hz (nearest G6), and the settled slide arrival 446.85 Hz (A4). F♯6 and G6 both satisfy the tolerance for the artificial harmonic.

## Five-baseline verification

| Baseline | Score | Required | Result |
| --- | ---: | ---: | --- |
| `gt` | 100.0 | == 100.0 | PASS |
| `erhu_dsp` | 28.984787 | <= 45.0 | PASS |
| `blind` | 3.75 | <= 15.0 | PASS |
| `spam_fp` | 0.0 | <= 10.0 | PASS |
| `hedge` | 0.0 | <= 10.0 | PASS |

The DSP baseline reads the public WAVs and `technique_windows.json`. It uses 10 ms RMS voice activity detection, autocorrelation F0, pitch motion, modulation, crest factor, and spectral shape. It abstains on q5, which depends on the hypothetical source defects and availability of replacements. The Astra white-box variant classifies wide-span candidates below 6 Hz FM as wide slide vibrato. It also scored **28.984787** in the regression check against **≤ 45.0**. The scorer saves answers and score breakdowns for the five baselines in `work_real_baselines/`.

## Credits

Code is MIT licensed. Wang & Li's *ErhuPT* dataset, credited to China Conservatory of Music (DCMI) and Peking University, is available from Zenodo, record 4320991. The source recordings and derived task WAVs are licensed under CC BY 4.0. [ErhuPT](https://zenodo.org/records/4320991) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
