"""Offline scoring and paired Qwen/LoRA evaluation for BharatSupport."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from audit import LABELS, normalize, read_rows
from export_prompts import ROOT, INSTRUCTION

BASE = "Qwen/Qwen3.5-2B"
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
TEST = ROOT / "holdout.csv"


def check():
    rows = read_rows(TEST)
    messages = {normalize(row["message"]) for row in rows}
    if len(messages) != 60 or "" in messages or len({r["id"] for r in rows}) != 60:
        raise ValueError("Expected 60 unique held-out messages and IDs")
    if Counter((r["language"], r["expected"]) for r in rows) != Counter(
            {(lang, label): 4 for lang in ("en", "mixed", "hi") for label in LABELS}):
        raise ValueError("Unexpected test distribution")
    csv.field_size_limit(10000000)
    for filename in ("pilot-test.csv", "BharatSupport-train.csv", "BharatSupport-v2-train.csv",
                     "hindi_eng_support_intent (augmented).csv"):
        source = ROOT / filename
        if not source.exists() and filename.endswith("(augmented).csv"):
            print("V1 augmentation export unavailable. Skipping that overlap check.")
            continue
        texts = read_rows(source)
        for r in texts:
            prompt = normalize(r.get("original_prompt") or r.get("prompt") or r.get("message"))
            if any(m in prompt for m in messages):
                raise ValueError(f"Test overlap in {filename}")
        print(f"Checked {len(texts)} rows in {filename}")
    return rows


def metrics(rows, predictions):
    if set(predictions) != {r["id"] for r in rows}:
        raise ValueError("Missing or unexpected prediction IDs")
    matrix = {a: dict.fromkeys((*LABELS, "invalid"), 0) for a in LABELS}
    by_language = {}
    for row in rows:
        answer = predictions[row["id"]].strip()
        gold = row["expected"]
        matrix[gold][answer if answer in LABELS else "invalid"] += 1
        group = by_language.setdefault(row["language"], {"correct": 0, "total": 0})
        group["correct"] += int(answer == gold)
        group["total"] += 1
    for group in by_language.values():
        group["accuracy"] = group["correct"] / group["total"]
    classes = {}
    for label in LABELS:
        tp = matrix[label][label]
        support = sum(matrix[label].values())
        called = sum(m[label] for m in matrix.values())
        classes[label] = dict(precision=tp / called if called else 0,
                              recall=tp / support if support else 0,
                              f1=2 * tp / (support + called) if support + called else 0,
                              support=support)
    return dict(n=len(rows), accuracy=sum(matrix[k][k] for k in LABELS) / len(rows),
                macro_f1=sum(c["f1"] for c in classes.values()) / len(LABELS),
                invalid_rate=sum(m["invalid"] for m in matrix.values()) / len(rows),
                per_label=classes, by_language=by_language, confusion=matrix)


def score_file(rows, path):
    records = read_rows(path)
    predictions = {r["id"]: r["prediction"] for r in records}
    if len(records) != len(predictions):
        raise ValueError("Duplicate prediction IDs")
    return metrics(rows, predictions)


def unpack(source, dest):
    """Copy only the adapter files, including from zstd archives named .tgz."""
    import tarfile
    from contextlib import ExitStack
    wanted = {"adapter_model.safetensors", "adapter_config.json"}
    dest.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        f = stack.enter_context(source.open("rb"))
        if f.peek(4)[:4] == bytes.fromhex("28b52ffd"):
            import zstandard
            f = stack.enter_context(zstandard.ZstdDecompressor().stream_reader(f))
        archive = stack.enter_context(tarfile.open(fileobj=f, mode="r|*"))
        for item in archive:
            name = item.name.removeprefix("./")
            if name in wanted and item.isfile():
                if item.size > 1024**3:
                    raise ValueError("Unexpected adapter size")
                (dest / name).write_bytes(archive.extractfile(item).read())
                wanted.remove(name)
    if wanted:
        raise ValueError(f"Missing adapter files: {wanted}")
    return dest


def run(args, rows):
    import torch
    import transformers
    import peft
    from safetensors import safe_open
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cpu" else (
        torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    source = str(args.local_base) if args.local_base else BASE
    kwargs = {} if args.local_base else {"revision": REVISION}
    tokenizer = AutoTokenizer.from_pretrained(source, **kwargs)
    tokenizer.padding_side = "left"
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        source, dtype=dtype, device_map={"": device}, **kwargs).eval()
    metadata = dict(base=source, revision=None if args.local_base else REVISION,
                    test_sha256=hashlib.sha256(TEST.read_bytes()).hexdigest(),
                    instruction=INSTRUCTION, torch=torch.__version__, transformers=transformers.__version__,
                    peft=peft.__version__, device=device, dtype=str(dtype), batch=args.batch,
                    max_new_tokens=12, do_sample=False, enable_thinking=False, adapters={})
    prompts = [tokenizer.apply_chat_template(
        [{"role":"user","content":INSTRUCTION + r["message"]}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
    summary = {}
    if args.reuse_v1:
        import shutil
        previous = json.loads((args.reuse_v1 / "run.json").read_text())
        if args.local_base:
            info = json.loads((args.local_base.parent / "base-info.json").read_text())
            if info["sha"] != REVISION or info["id"] != BASE:
                raise ValueError("Local base revision mismatch")
            metadata.update(base=BASE, revision=REVISION)
        for key, value in metadata.items():
            if key != "adapters" and previous[key] != value:
                raise ValueError(f"Evaluation settings differ: {key}")
        metadata["adapters"]["v1"] = previous["adapters"]["v1"]
        old_scores = json.loads((args.reuse_v1 / "metrics.json").read_text())
        for key in ("base", "v1"):
            file = args.reuse_v1 / (key + ".csv")
            summary[key] = score_file(rows, file)
            if summary[key] != old_scores[key]:
                raise ValueError(f"Saved scores differ: {key}")
            shutil.copyfile(file, out / file.name)
        metadata["reused_predictions"] = ["base", "v1"]
    attached = False
    for name, path in [("base", None), ("v1", args.v1), ("v2", args.v2)]:
        if name in summary:
            continue
        if name != "base" and not path:
            continue
        if path:
            folder = path if path.is_dir() else unpack(path, out / (name + "_adapter"))
            weights = folder / "adapter_model.safetensors"
            config = json.loads((folder / "adapter_config.json").read_text())
            if config["base_model_name_or_path"] not in (BASE, "togethercomputer/Qwen3.5-2B"):
                raise ValueError("Unexpected adapter base. Check the training recipe.")
            if not attached:
                model = peft.PeftModel.from_pretrained(model, str(folder), adapter_name=name)
                attached = True
            else:
                model.load_adapter(str(folder), adapter_name=name)
            model.set_adapter(name)
            model.eval()
            state = peft.get_peft_model_state_dict(model, adapter_name=name, save_embedding_layers=False)
            with safe_open(weights, framework="pt", device="cpu") as original:
                if set(original.keys()) != set(state) or any(
                        not torch.equal(state[k].cpu(), original.get_tensor(k).to(state[k].dtype))
                        for k in original.keys()):
                    raise ValueError("Adapter did not load exactly")
            metadata["adapters"][name] = dict(base=config["base_model_name_or_path"],
                rank=config["r"], alpha=config["lora_alpha"], sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
        (out / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
        path = out / (name + ".csv")
        with torch.inference_mode(), path.open("w", newline="", encoding="utf8") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "prediction"])
            for start in range(0, len(rows), args.batch):
                inputs = tokenizer(prompts[start:start+args.batch], padding=True,
                                   add_special_tokens=False, return_tensors="pt").to(device)
                tokens = model.generate(**inputs, do_sample=False, max_new_tokens=12,
                                        pad_token_id=tokenizer.pad_token_id)
                answers = tokenizer.batch_decode(tokens[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
                for row, answer in zip(rows[start:], answers):
                    writer.writerow([row["id"], answer])
                f.flush()
                print(name, start + len(answers), "/", len(rows), flush=True)
        result = summary[name] = score_file(rows, path)
        print(name, result["accuracy"], result["macro_f1"], flush=True)
        (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--score", type=Path)
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--v1", type=Path)
    parser.add_argument("--v2", type=Path)
    parser.add_argument("--reuse-v1", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "comparison")
    parser.add_argument("--local-base", type=Path)
    parser.add_argument("--batch", type=int, default=6)
    args = parser.parse_args()
    dataset = check()
    if args.score:
        print(json.dumps(score_file(dataset, args.score), indent=2))
    elif args.run:
        if args.reuse_v1 and (args.v1 or not args.v2):
            parser.error("--reuse-v1 requires --v2 and replaces --v1")
        if args.batch < 1:
            parser.error("Batch must be positive")
        run(args, dataset)
