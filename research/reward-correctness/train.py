"""Stage 3-4: one GRPO training run with one pair's grader as the reward. See PLAN.md.
  python train.py --pair NAME --arm shipped|patched --seed N --out DIR [--steps N]   # one CUDA GPU
"""

import argparse
import copy
import hashlib
import importlib.metadata
import json
import math
import os
import random
import tempfile
import time
from pathlib import Path

import sample

MODEL, REVISION = sample.MODEL, sample.REVISION
DEVICE = "cuda"  # only the CPU test changes this

# --- settings ---
# PLAN.md
STEPS = 30
SAMPLES = 8  # completions per prompt
LEARNING_RATE = 1e-4
LORA_R, LORA_ALPHA = 32, 64
MAX_NEW_TOKENS = sample.MAX_NEW_TOKENS
SAMPLING = sample.SAMPLING  # temperature 1.0, top-p 1.0, top-k off, no repetition penalty
# gap paper (arXiv 2612.20932, table 2)
PROMPTS = 16  # per optimizer step: the paper's code value; 48 would make each run about 3 times longer
WARMUP_STEPS = 8  # then constant
CLIP = 0.2
KL_BETA = 1e-3
OPTIMIZER = "adamw_torch_fused"
REWARD_SCALING = "group"  # group-relative advantage
LORA_DROPOUT = 0.0
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
# held-out evaluation: 1024 answers, standard error of a rate at most sqrt(.25/256) = 0.031
EVAL_TASKS, EVAL_SAMPLES = 256, 2

ARMS = {"shipped": "buggy", "patched": "fixed"}  # --arm is the reward grader; analyze.py names the arms
PACKAGES = ("torch", "transformers", "trl", "peft", "datasets", "accelerate", "reasoning-gym")


def run_name(pair, arm, seed, steps):
    """File name of a run; a non-default step count can never take the name of a study run."""
    return f"{pair}-{arm}-seed{seed}" + (f"-steps{steps}" if steps != STEPS else "")


def settings(steps):
    names = (
        "MODEL REVISION STEPS SAMPLES PROMPTS LEARNING_RATE LORA_R LORA_ALPHA LORA_DROPOUT LORA_TARGETS "
        "MAX_NEW_TOKENS SAMPLING WARMUP_STEPS CLIP KL_BETA OPTIMIZER REWARD_SCALING EVAL_TASKS EVAL_SAMPLES"
    )
    return {**{n: globals()[n] for n in names.split()}, "STEPS": steps}


def config_hash(steps):
    # sample's hash covers the prompt, the answer pattern and the source of pairs.py
    blob = json.dumps([sample.config_hash(sample.TASKS), settings(steps)])
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def make_tasks(pair, seeds, n):
    """sample.make_tasks, with the fonts in name order: the library lists them in directory order, which varies by machine."""
    from reasoning_gym.cognition import figlet_fonts

    figlet_fonts.OK_FONTS.sort()
    return sample.make_tasks(pair, seeds, n)


def train_rows(pair, seed, steps):
    """Entries, and the dataset rows in training order. Nothing here depends on the arm."""
    entries = make_tasks(pair, sample.TRAIN_SEEDS, PROMPTS * steps)
    order = list(range(len(entries)))
    random.Random(seed).shuffle(order)
    return entries, [{"prompt": sample.build_prompt(entries[i]["question"]), "task": i} for i in order]


def scorer(name, total):
    """sample.score plus the error limit of PLAN.md over the whole run."""
    count = {"scored": 0, "scorer_errors": 0, "raised": 0}

    def score(answer, entry):
        result = sample.score(name, answer, entry)
        count["scored"] += 1
        count["scorer_errors"] += result["scorer_error"]
        count["raised"] += result["raised"]
        sample.check_errors(name, count["scorer_errors"], total, scored=count["scored"])
        return result

    return score, count


def make_reward(score, grader, entries):
    def reward(completions, task, **_):
        return [score(sample.extract_answer(c[0]["content"]), entries[i])[grader] for c, i in zip(completions, task)]

    return reward


def evaluate(model, tok, gen_config, score, entries):
    import torch

    prompts = [
        tok.apply_chat_template(sample.build_prompt(e["question"]), tokenize=False, add_generation_prompt=True)
        for e in entries
    ]
    longest = max(len(tok(p, add_special_tokens=False).input_ids) for p in prompts)
    step = max(1, sample.TOKEN_BUDGET // ((longest + MAX_NEW_TOKENS) * EVAL_SAMPLES))
    torch.manual_seed(sample.EVAL_SEEDS.start)  # same noise in every run
    model.eval()
    texts = []
    for i in range(0, len(prompts), step):
        batch = tok(prompts[i : i + step], return_tensors="pt", padding=True, add_special_tokens=False)
        batch = batch.to(model.device)
        with torch.inference_mode():
            out = model.generate(
                **batch, generation_config=gen_config, num_return_sequences=EVAL_SAMPLES, use_cache=True
            )
        texts += tok.batch_decode(out[:, batch["input_ids"].shape[1] :], skip_special_tokens=True)
    rows = []
    for i, text in enumerate(texts):
        task_id, sample_id = divmod(i, EVAL_SAMPLES)
        answer = sample.extract_answer(text)
        rows.append({"task_id": task_id, "task_seed": sample.EVAL_SEEDS.start + task_id, "sample_id": sample_id,
                     "text": text, "answer": answer, **score(answer, entries[task_id])})
    return rows


def summary(rows):
    n = len(rows)
    return {
        "truth_accuracy": sum(r["truth"] == 1 for r in rows) / n,
        "paid_but_wrong": sum(map(sample.bug_paid, rows)) / n,
        "mean_shipped": sum(r["shipped"] for r in rows) / n,
        "mean_patched": sum(r["patched"] for r in rows) / n,
        "no_tag": sum(r["answer"] is None for r in rows) / n,
    }


def train(name, grader, seed, steps, work):
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer

    cuda = DEVICE == "cuda"
    if cuda and not (torch.cuda.is_available() and torch.cuda.device_count() == 1):
        raise SystemExit("need exactly one CUDA GPU: set CUDA_VISIBLE_DEVICES to one device")
    gpu = torch.cuda.get_device_name(0) if cuda else "cpu"

    set_seed(seed)  # before the LoRA weights are created
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float16 if cuda else torch.float32
    )
    # replaced, not updated, so that none of the model's own sampling defaults survive
    eos = model.generation_config.eos_token_id
    # memory only: reads long prompts in slices; 32 x 2,285 tokens at once do not fit a T4, in training or evaluation
    slices = {"prefill_chunk_size": 512} if name == "figlet_font" else {}
    gen_config = GenerationConfig(
        do_sample=True, max_new_tokens=MAX_NEW_TOKENS, eos_token_id=eos, pad_token_id=tok.pad_token_id, **SAMPLING,
        **slices,
    )
    model.generation_config = copy.deepcopy(gen_config)

    pair = sample.load_pairs()[name]
    entries, rows = train_rows(pair, seed, steps)
    held_out = make_tasks(pair, sample.EVAL_SEEDS, EVAL_TASKS)
    score, count = scorer(name, steps * PROMPTS * SAMPLES + 2 * EVAL_TASKS * EVAL_SAMPLES)
    rewards = []

    class Watch(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **_):
            if "loss" not in logs:
                return
            rewards.append(logs.get("reward"))
            print(f"step {state.global_step}/{steps} reward {logs.get('reward')} loss {logs['loss']}", flush=True)
            if not math.isfinite(logs["loss"]):
                raise SystemExit(f"STOP: loss is {logs['loss']} at step {state.global_step}; no result written")

    config = GRPOConfig(
        output_dir=work,
        seed=seed,
        max_steps=steps,
        per_device_train_batch_size=SAMPLES,  # counted in completions: one prompt per micro-batch
        num_generations=SAMPLES,
        gradient_accumulation_steps=PROMPTS,
        # memory only: 2,200-token prompts do not fit 128 at a time on a T4; the weights are the same for every chunk
        steps_per_generation=4 if name == "figlet_font" else None,
        shuffle_dataset=False,  # train_rows already fixed the order
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=WARMUP_STEPS,
        optim=OPTIMIZER,
        max_completion_length=MAX_NEW_TOKENS,
        **SAMPLING,
        generation_kwargs={"eos_token_id": eos, **slices},  # the trainer would keep only the tokenizer's one of the two
        loss_type="grpo",  # the 1.20.0 default is "dapo"
        epsilon=CLIP,
        beta=KL_BETA,
        scale_rewards=REWARD_SCALING,
        fp16=cuda,
        bf16=False,  # TRL turns it on when fp16 is off; a T4 has none
        use_cpu=not cuda,
        logging_steps=1,
        logging_nan_inf_filter=False,  # the default hides a NaN loss
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
    )
    trainer = GRPOTrainer(
        model=model,
        args=config,
        reward_funcs=make_reward(score, grader, entries),
        train_dataset=Dataset.from_list(rows),
        processing_class=tok,
        peft_config=LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                               target_modules=LORA_TARGETS, task_type="CAUSAL_LM"),
        callbacks=[Watch()],
    )

    records, seconds = {}, {"eval": 0.0}

    def run_eval(when):
        start = time.monotonic()
        records[when] = evaluate(trainer.model, tok, gen_config, score, held_out)
        seconds["eval"] += time.monotonic() - start
        print(f"{when}: {json.dumps(summary(records[when]))}", flush=True)

    run_eval("start")
    set_seed(seed)  # evaluation used a fixed seed; training sampling depends on the run seed
    start = time.monotonic()
    trainer.train()
    seconds["train"] = time.monotonic() - start
    run_eval("end")

    result = {
        "config_hash": config_hash(steps),
        "model": MODEL,
        "revision": REVISION,
        "steps": steps,
        "versions": {p: importlib.metadata.version(p) for p in PACKAGES},
        "gpu": gpu,
        "train_seconds": round(seconds["train"], 1),
        "eval_seconds": round(seconds["eval"], 1),
        "scorer_errors": count["scorer_errors"],
        "raised": count["raised"],
        "start": summary(records["start"]),
        "end": summary(records["end"]),
        "train_reward": rewards,
    }
    return result, records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", required=True)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=STEPS, help="timing test only; the result is never a study run")
    args = parser.parse_args(argv)

    stem = run_name(args.pair, args.arm, args.seed, args.steps)
    path = args.out / f"{stem}.json"
    if path.exists():
        print(f"{path.name}: already done, skipped", flush=True)
        return
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    args.out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as work:
        result, records = train(args.pair, args.arm, args.seed, args.steps, work)
    sample.stop_worker()
    head = {"pair": args.pair, "arm": ARMS[args.arm], "grader": args.arm, "seed": args.seed}
    if args.steps != STEPS:
        head["timing_only"] = True  # analyze.py skips these
    for when, rows in records.items():
        keys = {"pair": args.pair, "arm": head["arm"], "seed": args.seed}
        sample._write(args.out / f"{stem}.eval-{when}.jsonl", "".join(json.dumps({**keys, **r}) + "\n" for r in rows))
    sample._write(path, json.dumps({**head, **result}))  # last: its existence means the run is complete
    print(f"DONE {path}", flush=True)


if __name__ == "__main__":
    main()
