# BharatSupport AI

| Platform | Model | Dataset |
| --- | --- | --- |
| Hugging Face | [V2 adapter](https://huggingface.co/RamenDevourer/adaption_v2_model) | [1,000 examples](https://huggingface.co/datasets/RamenDevourer/adaption-bharat-support-v2-model) |
| Kaggle | [V2 adapter](https://www.kaggle.com/models/priyanshuburde/adaption_v2_m-ce0282a5-ccca-46fa-9700-7c951a6278d9) | [1,000 examples](https://www.kaggle.com/datasets/priyanshuburde/adaption-bharat-support-v2-model) |

See the [model card and inference example](MODEL_CARD.md) and [independent evaluation](results/v2/report.md).

BharatSupport routes e-commerce support messages in English, Hindi and Hinglish to one of 5 queues. The project compares a general purpose Qwen model with two Adaption LoRA adapters, focusing on how they handle messages containing multiple issues.

> “Login ho gaya thanks. Ab batao 799 ki jagah 899 kaise hua?” → `billing`
>
> The customer has already resolved the login issue. The remaining question concerns the charge.

## Routing rules

| Label | Primary request |
| --- | --- |
| `billing` | Payments, invoices, charges or money still due after refund approval |
| `delivery` | Tracking, delivery arrangements or missing parcels |
| `return` | Return pickup, exchange, wrong item or damaged product |
| `account` | Login, identity verification or profile access |
| `clarify` | Too little information or several equally urgent requests |

The expected response is one lowercase label. The classifier only routes tickets, it cannot verify payments, issue refunds nor change accounts.

## Experiments on Adaption

| Run | Training data selected | Adaption dataset score | Adaption head-to-head win rate |
| --- | --- | --- | --- |
| V1 | 100 reviewed rows plus 900 domain expansion rows | 8.0 → 8.8 before expansion | Adapter 62%, base 38% |
| V2 | 100 reviewed rows plus 900 local template variations, no platform expansion | 8.0 → 9.0 | 55% on the general evaluation |

The data scores describe the adaptation step. Both runs selected **original prompt and original completion**. In both public V2 datasets, use `prompt` and `completion` to reproduce the 1,000 submitted examples. Four enhanced labels differ. The [AutoScientist card](https://huggingface.co/RamenDevourer/adaption_v2_model) reports 809 training rows, a learning rate of 0.00003 and LoRA dropout of 0.05 for V2. The exact training subset is unspecified. Adaption's preference win rate and our exact-label accuracy measure different outcomes.

Both runs used supervised LoRA training with Qwen3.5-2B. AutoScientist proposed a learning rate of 0.00005 and cosine decay for both runs. The exported checkpoints differ from the proposed recipes. Epoch and step come from `trainer_state.json`, rank and alpha from `adapter_config.json`.

| Run | Proposed epochs / rank / alpha | Exported epoch / rank / alpha | Checkpoint step |
| --- | --- | --- | --- |
| V1 | 1 / 16 / 32 | 6 / 32 / 64 | 150 |
| V2 | 4 / 32 / 64 | 2 / 16 / 32 | 42 |

Since both the training data and configurations changed, we cannot attribute the improvement to data quality alone.

### How the data changed

1. Adaption Invent generated [100 initial rows](BharatSupport-v1.csv). Billing appeared 35 times and account only nine times.
2. [Review](prepare_pilot.py) retained 53 rows, corrected six labels and replaced 41 rows with synthetic examples. See the [row log](review-log.csv). [Prompt export](export_prompts.py) adds the same instructions used at evaluation.
3. To reach 1,000 rows for V1, we used the platform's data expansion. However, none of the 900 added completions matched a single allowed label. The raw third party expansion and model archives are excluded from Git.
4. [V2 generation](build_v2.py) combines the 100 examples with 180 hand-written patterns and five slot values per pattern. The resulting [training CSV](BharatSupport-v2-train.csv) has 200 rows per label. Wording repeats across slot variants. Several examples mix scripts and should receive native-speaker review before deployment.

Regenerate the training CSVs from the project root in order with `python prepare_pilot.py`, `python export_prompts.py`, then `python build_v2.py`. These commands overwrite generated files.

## Independent evaluation

**V2 is the recommended release candidate.** It classified 46 of 60 messages correctly, compared with 42 for V1 and 29 for the public base model. That is a gain of 28.3 percentage points over the base and 6.7 points over V1, calculated from unrounded scores.

| Model | Accuracy | Macro F1 | English | Hinglish | Hindi |
| --- | ---: | ---: | ---: | ---: | ---: |
| Public Qwen3.5-2B | 48.3% | 0.472 | 65% | 25% | 55% |
| BharatSupport V1 | 70.0% | 0.696 | 80% | 50% | 80% |
| BharatSupport V2 | 76.7% | 0.763 | 75% | 65% | 90% |

All three models produced valid labels for every case. V2 corrected seven V1 errors and introduced three. Clarification recall rose from 5/12 to 9/12 and account recall reached 12/12. Delivery recall fell from 8/12 to 6/12. English accuracy also fell by one case. See the [paired comparison and confusion matrices](results/v2/report.md), [metrics](results/v2/metrics.json) and [run settings](results/v2/run.json). Rebuild the report with `python report.py results/v2`.

[holdout.csv](holdout.csv) contains 60 new, assistant-authored synthetic cases created after the V2 training launch. Each label has four English, four mixed-language and four Hindi examples. These cases were written with knowledge of the training task. They have no independent human adjudication. Keep this file out of training and augmentation.

The check rejects duplicate test messages and searches for each normalized message in local training prompts and the separate 15-row pilot. It cannot rule out semantic similarity or pretraining exposure. The legacy pilot scorer lowercases answers and should not be used for final reporting.

### Run locally

From the repository root, use 64-bit Python 3.12. Checks and scoring need only the standard library. The reported run used batch size 12. The V2 run reused the saved base and V1 predictions after verifying their settings, test hash and scores.

```powershell
python evaluate.py --check
python -m unittest test_evaluate
```

For inference, use a GPU with sufficient memory if available. The first run downloads roughly 4.6 GB of public weights. CPU inference uses bfloat16 and can be slow. On Windows with a 64-bit Python 3.12 installation:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe evaluate.py --run --v1 models/v1.tgz --v2 models/v2.tgz --batch 12 --out runs/comparison
python report.py runs/comparison
```

Supply the actual Adaption archive paths or local PEFT adapter folders. Omit either adapter to evaluate a subset. A base run is always included. Each run requires a fresh output directory. For an existing local copy of the same public model, add `--local-base models/base`. Lower `--batch` if memory is limited.

- [Public Qwen3.5-2B revision](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) supplies the shared weights, tokenizer and chat template. V1 names `togethercomputer/Qwen3.5-2B` in its adapter configuration. Access to that repository was unavailable. Adapter compatibility does not establish identical base weights.
- [Evaluation code](evaluate.py) generates once per example with greedy decoding, thinking disabled and a 12-token output limit. It verifies loaded adapter tensors against the exported weights. Predictions retain the decoded answer. Leading and trailing whitespace are ignored. Capitalization, punctuation, extra words and empty answers count as invalid and incorrect.
- Each run writes raw predictions by ID, `run.json` with settings, and `metrics.json` with accuracy, unweighted mean F1 across five classes, invalid rate, class precision/recall/F1, language accuracy and confusion counts. Rows are expected labels and columns are predicted labels including invalid. One error changes total accuracy by 1.67 percentage points.
- To score externally generated responses, create a UTF-8 CSV with `id,prediction` using the exact IDs including leading zeros. Run `python evaluate.py --score answers.csv`. Duplicate, missing and unknown IDs are rejected.
- [Report generation](report.py) writes `report.md` inside the run folder. It lists corrected and newly missed IDs by language, plus a confusion table for each model. Review it and copy the completed report to a tracked results directory for publication. The local `runs/` folder also contains weights and is intentionally ignored.

This is a small balanced diagnostic benchmark. It does not estimate real world ticket frequencies or establish state-of-the-art performance. For future work, freeze a new human-reviewed set before tuning further.

## Release status

Both public releases match the evaluated V2 adapter SHA-256 in [run.json](results/v2/run.json). Use the public Qwen checkpoint plus the adapter. Both model listings currently specify “Other” for the license. Public access alone does not specify redistribution terms.
