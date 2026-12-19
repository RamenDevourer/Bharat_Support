---
library_name: peft
base_model: Qwen/Qwen3.5-2B
language:
- en
- hi
tags:
- lora
- hinglish
- intent-classification
- adaption
pipeline_tag: text-generation
---

# BharatSupport AI V2

A LoRA adapter for routing Indian e-commerce support tickets in English, Hindi and Hinglish. It predicts one lowercase label per message. Load it on top of the public Qwen3.5-2B checkpoint. This download contains only the adapter.

| Label | Customer needs help with |
| --- | --- |
| billing | A charge, payment, invoice or pending approved refund |
| delivery | A shipment, courier, tracking update or missing package |
| return | An exchange, return, damaged item or wrong product |
| account | Login, identity verification or profile access |
| clarify | Too little detail to route the message, or two equally urgent requests |

## Independent evaluation

All three models received the same 60 synthetic messages, with 12 per label and 20 per language group. Scoring trims surrounding whitespace and requires an exact lowercase match.

| Model | Correct | Accuracy | Macro F1 | English | Hinglish | Hindi |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-2B | 29/60 | 48.3% | 0.472 | 65% | 25% | 55% |
| BharatSupport V1 | 42/60 | 70.0% | 0.696 | 80% | 50% | 80% |
| **BharatSupport V2** | **46/60** | **76.7%** | **0.763** | 75% | **65%** | **90%** |

V2 correctly routed 17 more messages than the base model, a gain of 28.3 percentage points. All outputs were valid labels. Delivery was the weakest category at 6/12. Four delivery requests were marked as needing clarification. See report.md for confusion counts and paired errors.

## Run locally

Download this repository and run the following Python from the downloaded folder after installing the dependencies with pip install -r requirements.txt.

```python
import torch
from peft import PeftModel
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

base = "Qwen/Qwen3.5-2B"
revision = "15852e8c16360a2fea060d615a32b45270f8a8fc"
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" and not torch.cuda.is_bf16_supported() else torch.bfloat16
tokenizer = AutoTokenizer.from_pretrained(base, revision=revision)
model = Qwen3_5ForConditionalGeneration.from_pretrained(
    base, revision=revision, dtype=dtype, device_map={"": device})
model = PeftModel.from_pretrained(model, ".").eval()

def classify(message):
    instruction = (
        "Classify the main request. Reply with exactly one lowercase label: "
        "billing (payments, invoices or pending refunds), delivery (shipping or missing parcels), "
        "return (returns, exchanges, wrong or damaged items), account (profile or login), "
        "or clarify (insufficient detail or no single primary request). Customer message: "
    )
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction + message}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(device)
    with torch.inference_mode():
        tokens = model.generate(**inputs, do_sample=False, max_new_tokens=12,
                                pad_token_id=tokenizer.pad_token_id)
    return tokenizer.decode(tokens[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

print(classify("Password bhul gya aur recovery email bhi yaad nhi"))
```

## Training and provenance

I submitted 1,000 balanced examples to Adaption AutoScientist. The [public training record](https://huggingface.co/RamenDevourer/adaption_v2_model) reports 809 training rows. The original columns in the [dataset](https://huggingface.co/datasets/RamenDevourer/adaption-bharat-support-v2-model) contain 100 reviewed examples and 900 locally generated variations across 180 patterns. No domain expansion was enabled for V2. The exported checkpoint records epoch 2, step 42, rank 16 and alpha 32.

The original export identifies togethercomputer/Qwen3.5-2B. This release points the adapter configuration to the [public checkpoint used for evaluation](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc). The two base checkpoints have not been verified as identical. The adapter tensors are unchanged.

## Limitations

The test set is small, synthetic and balanced. It was written after training started and has no independent human adjudication. Template repetition may limit generalization. Training recipes also differed across versions. Test on representative, consented data before deployment. Use human review for ambiguous cases. Never use the output alone to authorize refunds, payments or account changes.
