"""Run sample.py or train.py as a private Kaggle script kernel on two T4s.
  export KAGGLE_TOKEN_FILE=/path/to/token      # KAGGLE_CLI if `kaggle` is not on PATH
  python kaggle_job.py push [--smoke] [--pairs a b] --timeout SECONDS
  python kaggle_job.py status [--smoke]
  python kaggle_job.py output DIR [--smoke]    # then: python sample.py predict --data DIR/out
  python kaggle_job.py train --runs PAIR:shipped:0 PAIR:patched:0 ... --timeout S --run-timeout S [--results DIR] [--steps N]
  python kaggle_job.py status --train
  python kaggle_job.py output DIR --train      # download before the next push; then --results DIR/out skips these
"""

import argparse
import base64
import json
import os
import subprocess
import tempfile
from pathlib import Path

import train

USER = "sahilahmed21"
HERE = Path(__file__).parent
FILES = ("sample.py", "pairs.py", "requirements.txt")
PACKAGES = ("reasoning-gym", "numpy", "torch", "transformers")
TRAIN_PACKAGES = (*PACKAGES, "trl", "datasets", "accelerate")
TRAIN_PINS = {"peft": "0.22.0"}  # not in requirements.txt yet

SETUP = '''\
import base64, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

began = time.monotonic()
FILES = __FILES__
job, py, out = Path("/tmp/job"), "/tmp/venv/bin/python", "/kaggle/working/out"
job.mkdir(exist_ok=True)
for name, data in FILES.items():
    (job / name).write_bytes(base64.b64decode(data))


def run(*cmd, **kw):
    subprocess.run(cmd, check=True, cwd=job, **kw)


# a clean venv, so that nothing preinstalled on the Kaggle image can shadow a pin
pins = dict(line.split("==") for line in (job / "requirements.txt").read_text().splitlines() if "==" in line)
needed = {**{n: pins[n] for n in __PACKAGES__}, **__EXTRA_PINS__}
run("nvidia-smi")
run(sys.executable, "-m", "pip", "install", "-q", "uv")
run(sys.executable, "-m", "uv", "venv", "-q", "--python", "3.12", "/tmp/venv")
run(sys.executable, "-m", "uv", "pip", "install", "-q", "--python", py, *[f"{n}=={v}" for n, v in needed.items()])
run(sys.executable, "-m", "uv", "pip", "freeze", "--python", py)
CHECK = """
import importlib.metadata as m, json, sys, torch, transformers, reasoning_gym
for name, want in json.loads(sys.argv[1]).items():
    assert m.version(name).split("+")[0] == want, f"{name} is {m.version(name)}, pinned {want}"
print(sys.version, "torch", torch.__version__, "cuda", torch.version.cuda, flush=True)
assert torch.cuda.device_count() == 2, f"need 2 GPUs, found {torch.cuda.device_count()}"
for i in range(2):
    gpu = torch.cuda.get_device_name(i)
    print(gpu, flush=True)
    assert "T4" in gpu, gpu
    x = torch.ones(8, 8, device=f"cuda:{i}", dtype=torch.float16)
    assert float((x @ x).sum()) == 512
"""
run(py, "-c", CHECK, json.dumps(needed))
run(py, "-c", "import sample; from huggingface_hub import snapshot_download as d; d(sample.MODEL, revision=sample.REVISION)")
'''

SAMPLE = '''\
PAIRS, SMOKE = __PAIRS__, __SMOKE__
names = PAIRS or json.loads(
    subprocess.check_output([py, "-c", "import json, pairs; print(json.dumps(list(pairs.PAIRS)))"], cwd=job)
)


def on_gpu(i):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}
    mine, failed = names[i::2], []
    # a smoke test runs pair by pair, so that one stopped pair does not hide the others
    for group in [[n] for n in mine] if SMOKE else [mine] if mine else []:
        cmd = [py, "sample.py", "sample", "--out", out, "--pairs", *group]
        if subprocess.run(cmd + (["--tasks", "16"] if SMOKE else []), cwd=job, env=env).returncode:
            failed.append(group)
    return failed


with ThreadPoolExecutor(2) as pool:
    failed = sum(pool.map(on_gpu, range(2)), [])
if failed:
    raise SystemExit(f"FAILED pairs (see the log above): {failed}")
print("DONE", flush=True)
'''

# A run starts only if it can use its whole time limit, so the kernel ends by itself and keeps its output.
# Failures are reported but do not fail the kernel, for the same reason.
TRAIN = '''\
RUNS, STEPS, RUN_TIMEOUT, TIMEOUT = __RUNS__, __STEPS__, __RUN_TIMEOUT__, __TIMEOUT__
queue, failed = list(RUNS), []
Path(out).mkdir(parents=True, exist_ok=True)


def on_gpu(i):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}
    while queue and time.monotonic() - began + RUN_TIMEOUT < TIMEOUT - 600:
        try:
            pair, arm, seed = queue.pop(0)
        except IndexError:
            return
        name = f"{pair}-{arm}-seed{seed}"
        cmd = [py, "-u", "train.py", "--pair", pair, "--arm", arm, "--seed", str(seed), "--out", out]
        print(f"gpu {i}: {name} started", flush=True)
        start = time.monotonic()
        with open(f"{out}/{name}.log", "w") as log:
            try:
                code = subprocess.run(cmd + ["--steps", str(STEPS)], cwd=job, env=env, stdout=log,
                                      stderr=subprocess.STDOUT, timeout=RUN_TIMEOUT).returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
        print(f"gpu {i}: {name} ended with {code} after {time.monotonic() - start:.0f} s", flush=True)
        if code:
            failed.append(name)
            print(Path(f"{out}/{name}.log").read_text()[-3000:], flush=True)


with ThreadPoolExecutor(2) as pool:
    list(pool.map(on_gpu, range(2)))
print(f"FAILED: {failed}", f"NOT STARTED (no time left): {queue}", "DONE", sep="\\n", flush=True)
'''


def _source(body, files, packages, extra_pins, **values):
    values |= {"files": {n: base64.b64encode((HERE / n).read_bytes()).decode() for n in files},
               "packages": packages, "extra_pins": extra_pins}
    source = SETUP + body
    for name, value in values.items():
        source = source.replace(f"__{name.upper()}__", repr(value))
    return source


def kernel_source(pairs, smoke):
    return _source(SAMPLE, FILES, PACKAGES, {}, pairs=pairs, smoke=smoke)


def train_source(runs, steps, run_timeout, timeout):
    return _source(TRAIN, (*FILES, "train.py"), TRAIN_PACKAGES, TRAIN_PINS,
                   runs=runs, steps=steps, run_timeout=run_timeout, timeout=timeout)


def pending(runs, results, steps):
    """(pair, arm, seed) of every run of `PAIR:ARM:SEED` that has no result file in `results`."""
    todo = []
    for spec in runs:
        pair, arm, seed = spec.split(":")
        if arm not in train.ARMS:
            raise SystemExit(f"{spec}: the arm is one of {list(train.ARMS)}")
        if results and Path(results, train.run_name(pair, arm, int(seed), steps) + ".json").exists():
            print(f"{spec}: already done, skipped")
        else:
            todo.append((pair, arm, int(seed)))
    return todo


def kaggle(*args):
    env = {**os.environ, "KAGGLE_API_TOKEN": Path(os.environ["KAGGLE_TOKEN_FILE"]).read_text().strip()}
    subprocess.run([os.environ.get("KAGGLE_CLI", "kaggle"), *args], env=env, check=True)


def push(slug, source, timeout):
    meta = {
        "id": f"{USER}/{slug}",
        "title": slug,
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, "kernel.py").write_text(source)
        Path(folder, "kernel-metadata.json").write_text(json.dumps(meta))
        # NvidiaTeslaT4 is Kaggle's name for the T4 x2 machine
        kaggle("kernels", "push", "-p", folder, "-t", str(timeout), "--accelerator", "NvidiaTeslaT4")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("push", "train", "status", "output"))
    parser.add_argument("dest", nargs="?", help="download folder for `output`")
    parser.add_argument("--smoke", action="store_true", help="16 tasks per pair, in a separate kernel")
    parser.add_argument("--pairs", nargs="+", help="only these pairs, e.g. to redo failed ones")
    parser.add_argument("--timeout", type=int, help="kernel limit in seconds, required for push and train")
    parser.add_argument("--train", action="store_true", help="status or output of the training kernel")
    parser.add_argument("--runs", nargs="+", help="training runs as PAIR:ARM:SEED, two at a time, in this order")
    parser.add_argument("--run-timeout", type=int, help="limit in seconds of one training run")
    parser.add_argument("--results", help="folder of downloaded result files; those runs are skipped")
    parser.add_argument("--steps", type=int, default=train.STEPS, help="timing test only")
    args = parser.parse_args()
    slug = "rc-sample-smoke" if args.smoke else "rc-sample"
    if args.train or args.command == "train":
        slug = "rc-train"
    if args.command == "push":
        if not args.timeout:
            parser.error("push needs --timeout")
        push(slug, kernel_source(args.pairs, args.smoke), args.timeout)
    elif args.command == "train":
        if not (args.runs and args.timeout and args.run_timeout):
            parser.error("train needs --runs, --timeout and --run-timeout")
        if args.run_timeout + 600 >= args.timeout:
            parser.error("--timeout must exceed --run-timeout by more than 600 s")
        todo = pending(args.runs, args.results, args.steps)
        if todo:
            push(slug, train_source(todo, args.steps, args.run_timeout, args.timeout), args.timeout)
    elif args.command == "status":
        kaggle("kernels", "status", f"{USER}/{slug}")
    else:
        if not args.dest:
            parser.error("output needs a download folder")
        kaggle("kernels", "output", f"{USER}/{slug}", "-p", args.dest)


if __name__ == "__main__":
    main()
