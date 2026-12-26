"""The end-to-end tests run a random model, whose text is untrusted: they are skipped unless RC_SANDBOX=1,
which is for a container with no network:

  V=VENV; M=$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct; R=$PWD; O=$(mktemp -d)
  docker run --rm --network none --memory 6g --user $(id -u):$(id -g) \
    -v /usr:/usr:ro -v $V:$V:ro -v $R:$R:ro -v $M:$M:ro -v $O:/out -w $R \
    -e RC_SANDBOX=1 -e HOME=/tmp -e HF_HOME=$HOME/.cache/huggingface -e HF_HUB_OFFLINE=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -e RC_OUT=/out \
    --entrypoint $V/bin/python postgres:16 -m pytest -p no:cacheprovider -q test_train.py
"""

import json
import os
import sys
from pathlib import Path

import pytest

import sample
import train

sandbox = pytest.mark.skipif(os.environ.get("RC_SANDBOX") != "1", reason="runs a model: needs the container")

# shipped, patched and truth return three different constants, so a reward shows which grader made it
FAKE = """
PAIRS = {"fake": {"dataset": "basic_arithmetic", "config": {},
                  "shipped": lambda a, e: %s, "patched": lambda a, e: 0.25, "truth": lambda a, e: 1.0}}
"""


@pytest.fixture(autouse=True)
def _worker():
    yield
    sample.stop_worker()


def fake_pairs(tmp_path, monkeypatch, shipped="0.5"):
    name = f"fake_{tmp_path.name}_{len(shipped)}"  # a new name, so no cached module
    (tmp_path / f"{name}.py").write_text(FAKE % shipped)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sample, "PAIRS_MODULE", name)
    sample.stop_worker()


def test_reward_is_the_arm_grader_and_never_truth(tmp_path, monkeypatch):
    fake_pairs(tmp_path, monkeypatch)
    score, count = train.scorer("fake", 100)
    completions = [[{"role": "assistant", "content": "<answer>1</answer>"}], [{"role": "assistant", "content": "x"}]]
    for grader, value in (("shipped", 0.5), ("patched", 0.25)):
        reward = train.make_reward(score, grader, [{}, {}])
        assert reward(completions=completions, task=[0, 1]) == [value, value]
    assert count == {"scored": 4, "scorer_errors": 0, "raised": 0}


def test_task_order(tmp_path, monkeypatch):
    fake_pairs(tmp_path, monkeypatch)
    monkeypatch.setattr(train, "PROMPTS", 4)
    pair = sample.load_pairs()["fake"]
    _, first = train.train_rows(pair, 0, 3)
    _, again = train.train_rows(pair, 0, 3)
    _, other = train.train_rows(pair, 1, 3)
    assert first == again != other
    assert sorted(r["task"] for r in first) == sorted(r["task"] for r in other) == list(range(12))
    assert all(set(r) == {"prompt", "task"} for r in first)  # no answer or truth goes to the trainer


def test_figlet_tasks_do_not_depend_on_font_file_order(monkeypatch):
    from reasoning_gym.cognition import figlet_fonts

    pair = sample.load_pairs()["figlet_font"]
    questions = []
    for fonts in (sorted(figlet_fonts.OK_FONTS), sorted(figlet_fonts.OK_FONTS, reverse=True)):  # two machines
        monkeypatch.setattr(figlet_fonts, "OK_FONTS", fonts)
        entries, _ = train.train_rows(pair, 0, 1)
        questions.append([e["question"] for e in entries + train.make_tasks(pair, sample.EVAL_SEEDS, 8)])
    assert questions[0] == questions[1]


def test_finished_run_is_skipped(tmp_path, capsys):
    (tmp_path / "p-shipped-seed0.json").write_text("{}")
    train.main(["--pair", "p", "--arm", "shipped", "--seed", "0", "--out", str(tmp_path)])
    assert "skipped" in capsys.readouterr().out


def test_kaggle_runs_and_resume(tmp_path, capsys):
    import kaggle_job

    (tmp_path / "p-shipped-seed0.json").write_text("{}")
    runs = ["p:shipped:0", "p:patched:0", "p:shipped:1", "slow:shipped:0"]
    todo = kaggle_job.pending(runs, tmp_path, train.STEPS)
    assert todo == [("p", "patched", 0), ("p", "shipped", 1), ("slow", "shipped", 0)]
    assert len(kaggle_job.pending(runs, tmp_path, 2)) == 4  # a study result does not stand for a timing run
    compile(kaggle_job.kernel_source(["p"], False), "sample", "exec")
    compile(kaggle_job.train_source(todo, 100, 100, 1000), "train", "exec")

    # run the scheduling part of the kernel against a fake train.py
    (tmp_path / "train.py").write_text(
        "import os, sys, time\nprint(os.environ['CUDA_VISIBLE_DEVICES'], sys.argv[1:])\n"
        "time.sleep(30 if 'slow' in sys.argv else 0)\n"
    )
    body = kaggle_job.TRAIN
    for name, value in dict(RUNS=todo, STEPS=100, RUN_TIMEOUT=3, TIMEOUT=10_000).items():
        body = body.replace(f"__{name}__", repr(value))
    import subprocess, time
    from concurrent.futures import ThreadPoolExecutor

    scope = dict(os=os, subprocess=subprocess, time=time, Path=Path, ThreadPoolExecutor=ThreadPoolExecutor,
                 began=time.monotonic(), py=sys.executable, job=tmp_path, out=str(tmp_path / "out"))
    exec(body, scope)
    assert scope["failed"] == ["slow-shipped-seed0"] and scope["queue"] == []
    assert "'--arm', 'patched'" in (tmp_path / "out" / "p-patched-seed0.log").read_text()
    scope["began"] -= 10_000  # out of time: nothing starts
    exec(body, scope)
    assert len(scope["queue"]) == 3


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    """A random Qwen2 with the real tokenizer and the real model's own sampling defaults."""
    import torch
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    tok = AutoTokenizer.from_pretrained(sample.MODEL, revision=sample.REVISION)
    path = tmp_path / "model"
    tok.save_pretrained(path)
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=1, max_position_embeddings=4096, tie_word_embeddings=True))
    model.generation_config.update(eos_token_id=[151645, 151643], top_k=20, top_p=0.8, repetition_penalty=1.1,
                                   do_sample=True)
    model.save_pretrained(path)
    for name, value in dict(MODEL=str(path), REVISION=None, DEVICE="cpu", PROMPTS=2, SAMPLES=2, MAX_NEW_TOKENS=16,
                            EVAL_TASKS=3, EVAL_SAMPLES=2).items():
        monkeypatch.setattr(train, name, value)
    return tok


def run(arm, out, pair="fake", steps=2, seed=0):
    train.main(["--pair", pair, "--arm", arm, "--seed", str(seed), "--out", str(out), "--steps", str(steps)])


@sandbox
def test_arms_differ_only_in_reward(tmp_path, monkeypatch, tiny):
    from transformers import GenerationMixin

    fake_pairs(tmp_path, monkeypatch)
    log = {}
    make_reward, generate = train.make_reward, GenerationMixin.generate
    processors = GenerationMixin._get_logits_processor

    def spy_reward(score, grader, entries):
        reward = make_reward(score, grader, entries)

        def spy(**kw):
            values = reward(**kw)
            log["rewards"].append(values)
            log["completions"].append([c[0]["content"] for c in kw["completions"]])
            return values

        return spy

    def spy_generate(self, *args, **kw):
        config = kw["generation_config"]
        log["stops"].append((config.eos_token_id, config.max_new_tokens, config.temperature))
        ids, mask = kw.get("input_ids", args[0] if args else None), kw["attention_mask"]
        log["prompts"].append([tiny.decode(row[m.bool()]) for row, m in zip(ids, mask)])
        return generate(self, *args, **kw)

    def spy_processors(self, *args, **kw):
        found = processors(self, *args, **kw)
        log["processors"] |= {type(p).__name__ for p in found}
        return found

    monkeypatch.setattr(train, "make_reward", spy_reward)
    monkeypatch.setattr(GenerationMixin, "generate", spy_generate)
    monkeypatch.setattr(GenerationMixin, "_get_logits_processor", spy_processors)
    logs = {}
    for arm in ("shipped", "patched"):
        log = logs[arm] = {"rewards": [], "completions": [], "prompts": [], "stops": [], "processors": set()}
        run(arm, tmp_path / "out")

    shipped, patched = logs["shipped"], logs["patched"]
    assert shipped["prompts"] == patched["prompts"] and len(shipped["prompts"]) == 4  # start, 2 steps, end
    assert shipped["completions"] == patched["completions"] and len(shipped["completions"]) == 2
    assert shipped["rewards"] == [[0.5] * 4] * 2 and patched["rewards"] == [[0.25] * 4] * 2  # truth (1.0) never
    assert not {p for p in shipped["processors"] if any(w in p for w in ("TopK", "TopP", "Repetition", "MinP"))}

    # the trainer's prompts are exactly the sampling ones, on the tasks of train_rows in its order
    entries, rows = train.train_rows(sample.load_pairs()["fake"], 0, 2)
    want = [tiny.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True) for r in rows]
    batches = [list(dict.fromkeys(p)) for p in shipped["prompts"][1:3]]  # each prompt comes once per completion
    assert batches == [want[:2], want[2:]]
    assert shipped["stops"] == [([151645, 151643], 16, 1.0)] * 4

    results = [json.loads((tmp_path / "out" / f"fake-{a}-seed0-steps2.json").read_text()) for a in logs]
    assert [r["arm"] for r in results] == ["buggy", "fixed"] and all(r["timing_only"] for r in results)
    assert results[0]["config_hash"] == results[1]["config_hash"]
    assert results[0]["start"] == results[1]["start"] and results[0]["start"]["truth_accuracy"] == 1.0
    assert [r["train_reward"] for r in results] == [[0.5, 0.5], [0.25, 0.25]]


@sandbox
def test_varying_reward_trains_the_adapter(tmp_path, monkeypatch, tiny):
    """Gibberish has no answer tag, so the whole text stands in as the answer to make rewards differ."""
    from trl import GRPOTrainer

    fake_pairs(tmp_path, monkeypatch, shipped="len(a) % 7 / 7")
    monkeypatch.setattr(sample, "extract_answer", lambda text: text)
    seen = {}
    fit = GRPOTrainer.train

    def spy(self, *args, **kw):
        out = fit(self, *args, **kw)
        lora_b = [p for n, p in self.model.named_parameters() if "lora_B" in n]
        seen.update(args=self.args, moved=sum(p.abs().sum().item() for p in lora_b))
        return out

    monkeypatch.setattr(GRPOTrainer, "train", spy)
    run("shipped", tmp_path / "out")
    args = seen["args"]
    assert seen["moved"] > 0
    assert (args.generation_batch_size, args.steps_per_generation) == (4, 2)  # PROMPTS x SAMPLES per step
    assert (args.loss_type, args.scale_rewards, args.epsilon, args.beta) == ("grpo", "group", 0.2, 1e-3)
    assert (args.lr_scheduler_type, args.warmup_steps, args.weight_decay, args.max_grad_norm) == (
        "constant_with_warmup", 8, 0.0, 1.0)
    assert (args.learning_rate, args.top_k, args.top_p, args.repetition_penalty, args.bf16) == (1e-4, 0, 1.0, 1.0, False)


@sandbox
def test_real_pair_both_arms(tmp_path, monkeypatch, tiny):
    pair = os.environ.get("RC_PAIR", "number_sorting")
    out = Path(os.environ.get("RC_OUT", tmp_path))
    monkeypatch.setattr(train, "STEPS", 2)  # makes this a "study" run: no timing mark
    for arm in ("shipped", "patched"):
        run(arm, out, pair=pair)
        result = json.loads((out / f"{pair}-{arm}-seed0.json").read_text())
        assert "timing_only" not in result and len(result["train_reward"]) == 2
        for when in ("start", "end"):
            rows = (out / f"{pair}-{arm}-seed0.eval-{when}.jsonl").read_text().splitlines()
            assert len(rows) == 6
        print(json.dumps(result))


@sandbox
def test_failures_leave_no_result(tmp_path, monkeypatch, tiny):
    from trl import GRPOTrainer

    out = tmp_path / "out"
    fake_pairs(tmp_path, monkeypatch, shipped="2.0")  # out of range: a scorer error
    with pytest.raises(SystemExit, match="scorer errors"):
        run("shipped", out)
    fake_pairs(tmp_path, monkeypatch)
    loss = GRPOTrainer._compute_loss
    monkeypatch.setattr(GRPOTrainer, "_compute_loss", lambda self, m, i: loss(self, m, i) * float("nan"))
    with pytest.raises(SystemExit, match="loss is nan"):
        run("patched", out)
    assert not list(out.iterdir())
