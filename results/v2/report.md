# Independent evaluation

60 synthetic messages • 12 per label • 20 per language group

| Model | Correct | Accuracy | Macro F1 | Invalid | English | Hinglish | Hindi |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 29/60 | 48.3% | 0.472 | 0.0% | 65.0% | 25.0% | 55.0% |
| v1 | 42/60 | 70.0% | 0.696 | 0.0% | 80.0% | 50.0% | 80.0% |
| v2 | 46/60 | 76.7% | 0.763 | 0.0% | 75.0% | 65.0% | 90.0% |

## v1 compared with base

Accuracy change of +21.7 percentage points. IDs refer to holdout.csv.

| Group | Corrected errors | New errors |
|---|---|---|
| en | 14, 16, 27, 28 | 50 |
| mixed | 06, 17, 18, 20, 30, 42, 44 | 53, 54 |
| hi | 10, 22, 23, 33, 47 | — |

## v2 compared with base

Accuracy change of +28.3 percentage points. IDs refer to holdout.csv.

| Group | Corrected errors | New errors |
|---|---|---|
| en | 01, 27, 28 | 50 |
| mixed | 06, 17, 18, 20, 30, 41, 42, 44 | — |
| hi | 10, 22, 23, 33, 45, 47, 57, 59 | 09 |

## v2 compared with v1

Accuracy change of +6.7 percentage points. IDs refer to holdout.csv.

| Group | Corrected errors | New errors |
|---|---|---|
| en | 01 | 14, 16 |
| mixed | 41, 53, 54 | — |
| hi | 45, 57, 59 | 09 |

## base confusion counts

| Expected | billing | delivery | return | account | clarify | invalid |
|---|---:|---:|---:|---:|---:|---:|
| billing | 7 | 0 | 1 | 1 | 3 | 0 |
| delivery | 2 | 1 | 1 | 0 | 8 | 0 |
| return | 1 | 0 | 6 | 0 | 5 | 0 |
| account | 0 | 0 | 1 | 7 | 4 | 0 |
| clarify | 3 | 0 | 1 | 0 | 8 | 0 |

## v1 confusion counts

| Expected | billing | delivery | return | account | clarify | invalid |
|---|---:|---:|---:|---:|---:|---:|
| billing | 9 | 0 | 1 | 1 | 1 | 0 |
| delivery | 2 | 8 | 2 | 0 | 0 | 0 |
| return | 0 | 1 | 10 | 0 | 1 | 0 |
| account | 0 | 0 | 1 | 10 | 1 | 0 |
| clarify | 1 | 0 | 4 | 2 | 5 | 0 |

## v2 confusion counts

| Expected | billing | delivery | return | account | clarify | invalid |
|---|---:|---:|---:|---:|---:|---:|
| billing | 9 | 0 | 1 | 1 | 1 | 0 |
| delivery | 1 | 6 | 1 | 0 | 4 | 0 |
| return | 0 | 0 | 10 | 0 | 2 | 0 |
| account | 0 | 0 | 0 | 12 | 0 | 0 |
| clarify | 1 | 0 | 1 | 1 | 9 | 0 |

These are descriptive results on a small synthetic sample. The public Qwen checkpoint may differ from the training provider's copy.
