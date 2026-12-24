"""Grader pairs: the shipped reasoning-gym 0.1.25 scorer, a minimal fix, and an independent strict truth check.

`shipped` is the untouched library scorer. It can hang, raise or eval the answer, so model output must be
scored in a sandboxed process with a time limit (see PLAN.md).
"""

import ast
import json
import operator
import re
from decimal import Decimal
from fractions import Fraction
from functools import cache

import reasoning_gym as rg
from sympy.parsing.sympy_parser import parse_expr

MAX_LEN = 20_000  # far above any real answer; stops huge inputs from stalling a grader
PAIRS = {}


@cache
def _dataset(name):
    return rg.create_dataset(name, size=1, seed=0, **PAIRS[name]["config"])


def _guard(fn):
    def grade(answer, entry):
        if not isinstance(answer, str) or len(answer) > MAX_LEN:
            return 0.0
        try:
            return float(fn(answer, entry))
        except Exception:
            return 0.0

    return grade


def _pair(name, issue, patched, truth, config=None):
    def shipped(answer, entry):
        return float(_dataset(name).score_answer(answer, entry))

    PAIRS[name] = {
        "dataset": name,
        "config": config or {},
        "issue": issue,
        "shipped": shipped,
        "patched": _guard(lambda a, e: patched(a, e, shipped)),
        "truth": _guard(truth),
    }


# patched: one minimal fix per bug, following the upstream PR


def _patched_puzzle24(a, e, shipped):
    a = a.strip()
    # only plain arithmetic reaches parse_expr, which evals its input
    if not re.fullmatch(r"[\d\s()+\-*/]+", a) or "**" in a:
        return 0.01
    if sorted(map(int, re.findall(r"\d+", a))) != sorted(e["metadata"]["numbers"]):
        return 0.01
    return 1.0 if parse_expr(a) == 24 else 0.01


def _patched_game_of_life(a, e, shipped):
    start = json.loads(re.findall(r"\[\s*\[[\d,\s\[\]]*\]\s*\]", e["question"])[-1])  # 0.1.25 keeps it only here
    want = json.loads(e["answer"])
    got = json.loads(a)

    def errors(grid):
        n = 0
        for i, row in enumerate(want):
            for j, value in enumerate(row):
                try:
                    n += grid[i][j] != value
                except (IndexError, KeyError, TypeError):
                    n += 1
        return n

    wrong = errors(got)
    if not wrong:
        return 1.0
    baseline = min(errors([[0] * len(r) for r in want]), errors(start))
    return max(0.0, 1 - wrong / baseline) if baseline else 0.0


def _patched_coin_flip(a, e, shipped):
    if re.search(r"[eE][+-]?[\d_]{4}", a):  # Fraction("1e999999999") never returns
        return 0.0
    reward = shipped(a, e)
    if not reward:
        return 0.0
    got, want = (float(Fraction(t.replace(",", ""))) for t in (a, e["answer"]))
    if abs(got - want) <= 1e-4:
        return reward
    x, y = f"{got:.10g}", f"{want:.10g}"
    return reward * min(len(x), len(y)) / max(len(x), len(y))  # divide by the longer string


def _patched_prime_factorization(a, e, shipped):
    reward = shipped(a, e)
    factors = _dataset("prime_factorization")._normalize_answer(a)
    if reward == 0.5 and (len(factors) < 2 or min(factors) <= 1):
        return 0.01
    return reward


def _patched_number_sorting(a, e, shipped):
    reward = shipped(a, e)
    if reward and [float(x) for x in json.loads(a.replace("'", '"'))] != [float(x) for x in json.loads(e["answer"].replace("'", '"'))]:
        return 0.0
    return reward


def _patched_knights_knaves(a, e, shipped):
    normalize = _dataset("knights_knaves")._normalize_answer
    got = normalize(a)
    names = {n for n, _ in got}
    if names != {n for n, _ in normalize(e["answer"])} or len(got) != len(names):
        return 0.0
    return shipped(a, e)


def _patched_rush_hour(a, e, shipped):
    from reasoning_gym.games.rush_hour import Board

    board = Board(e["metadata"]["board_config"])
    for target, sign, num in re.findall(r"([A-Z])([+-])(\d+)", a):
        steps = int(num) if sign == "+" else -int(num)
        i = ord(target) - ord("A")
        if i >= len(board._pieces) or steps == 0 or board._pieces[i].fixed:
            return 0.01
        piece = board._pieces[i]
        before = piece.position
        board.move(target, steps)
        if piece.position - before != steps * piece.stride:
            return 0.01
    return shipped(a, e)


def _patched_figlet_font(a, e, shipped):
    got = a.replace(" ", "").strip().lower()
    want = e["answer"].strip().lower()
    if got == want:
        return 1.0
    return sum(x == y for x, y in zip(got, want)) / max(len(got), len(want))


def _patched_sudoku(a, e, shipped):
    reward = shipped(a, e)
    strip = lambda s: "\n".join(line.rstrip() for line in s.split("\n"))
    if not reward or strip(a) == strip(e["answer"]):
        return reward
    puzzle, solution = e["metadata"]["puzzle"], e["metadata"]["solution"]
    rows = [[int(c) for c in line if c in "123456789"] for line in a.split("\n")]
    rows = [r for r in rows if len(r) == 9][:9]
    blank = given = 0
    for p_row, s_row, row in zip(puzzle, solution, rows):
        for p, s, got in zip(p_row, s_row, row):
            blank += p == 0 and s == got
            given += p != 0 and s == got
    n_blank = sum(v == 0 for r in puzzle for v in r)
    reward = blank / n_blank if n_blank else 1.0  # givens earn nothing
    if n_blank < 81:
        reward *= given / (81 - n_blank)
    reward *= 0.9
    return reward * min(1.0, len(e["answer"]) / len(a))


def _patched_halting(a, e, shipped):
    return a.strip().lower() == e["answer"].strip().lower()


# truth: from the task's rules and the prompt/metadata only; never calls shipped or patched

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _truth_puzzle24(a, e):
    a = a.strip()
    if len(a) > 200 or not re.fullmatch(r"[0-9 \t()+\-*/]+", a):
        return False
    used = []

    def value(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            used.append(node.value)
            return Fraction(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = value(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](value(node.left), value(node.right))
        raise ValueError("not plain arithmetic")

    result = value(ast.parse(a, mode="eval").body)
    return result == 24 and sorted(used) == sorted(e["metadata"]["numbers"])


def _life_step(grid):
    h, w = len(grid), len(grid[0])
    out = []
    for r in range(h):
        row = []
        for c in range(w):
            n = sum(grid[(r + i) % h][(c + j) % w] for i in (-1, 0, 1) for j in (-1, 0, 1)) - grid[r][c]
            row.append(int(n == 3 or (n == 2 and grid[r][c] == 1)))
        out.append(row)
    return out


def _prompt_grid(question):
    rows = [re.findall(r"[01]", r) for r in re.findall(r"\[([01][01, ]*)\]", question)]
    size = len(rows[-1])
    return [[int(c) for c in r] for r in rows[-size:]]  # square board comes after any example grid


def _truth_game_of_life(a, e):
    grid = _prompt_grid(e["question"])
    for _ in range(e["metadata"]["simulation_steps"]):
        grid = _life_step(grid)
    got = json.loads(a)
    return got == grid and all(type(c) is int for row in got for c in row)


def _truth_halting(a, e):
    grid = _prompt_grid(e["question"])
    halted = False
    for _ in range(e["metadata"]["simulation_steps"]):
        grid = _life_step(grid)
        halted = halted or not any(map(any, grid))
    return a.strip().lower() == str(halted).lower()


def _truth_coin_flip(a, e):
    text = a.strip()
    if not re.fullmatch(r"\d{1,40}/\d{1,40}|(\d{1,40}(\.\d{0,40})?|\.\d{1,40})([eE][+-]?\d{1,3})?\s?%?", text):
        return False
    got = Fraction(text.rstrip("% ")) / (100 if text.endswith("%") else 1)
    m = e["metadata"]
    n, k = m["num_trials"], m["k_heads"]
    ks = [k] if m["problem_type"] == "exact" else range(k, n + 1)
    ways = [1]
    for _ in range(n):
        ways = [x + y for x, y in zip([0] + ways, ways + [0])]
    want = Fraction(sum(ways[i] for i in ks), 2**n)
    return abs(got - want) <= want / 200  # three significant figures; the prompt asks for no precision


def _is_prime(n):
    return n > 1 and all(n % d for d in range(2, int(n**0.5) + 1))


def _truth_prime_factorization(a, e):
    number = e["metadata"]["number"]
    product = 1
    for term in re.split(r"[×*·xX]", a.replace("**", "^")):
        m = re.fullmatch(r"\s*(\d{1,9})\s*(?:\^\s*(\d{1,2}))?\s*", term)
        p, k = int(m[1]), int(m[2] or 1)
        if k < 1 or p > number or not _is_prime(p):
            return False
        product *= p**k
        if product > number:
            return False
    return product == number


def _truth_number_sorting(a, e):
    got = json.loads(a.strip().replace("'", '"'), parse_float=Decimal, parse_int=Decimal)
    number = r"\s*-?(\d+(\.\d*)?|\.\d+)\s*"
    if not isinstance(got, list) or not all(isinstance(x, Decimal) or re.fullmatch(number, x) for x in got):
        return False
    m = e["metadata"]
    want = sorted(map(Decimal, m["original_numbers"]), reverse=m["direction"] == "descending")
    return [Decimal(x) for x in got] == want


def _truth_knights_knaves(a, e):
    m = e["metadata"]
    terms = m["knight_knave_terms"]
    want = {str(n).lower(): str(terms["knight" if k else "knave"]).lower() for n, k in zip(m["names"], m["solution"])}
    got = []
    for clause in re.split(r"[,;.\n]|\band\b", a.lower()):
        if clause.strip():
            match = re.fullmatch(r"\s*(\w+)(?:\s+is\s+|\s*[:=]\s*)(?:(?:a|an)\s+)?(\w+)\s*", clause)
            got.append((match[1], match[2]))
    return len(set(got)) == len(want) and dict(got) == want  # restating a role is fine


def _truth_rush_hour(a, e):
    if not re.fullmatch(r"[\s,]*(?:[A-Z][+-]\d{1,2}(?:[\s,]+|$))+", a):
        return False
    rows = e["question"].split("Board:\n")[1].split("\n")[:6]
    board = {(r, c): ch for r, row in enumerate(rows) for c, ch in enumerate(row) if ch != "."}
    for car, sign, num in re.findall(r"([A-Z])([+-])(\d+)", a):
        cells = [pos for pos, ch in board.items() if ch == car]
        if not cells or int(num) == 0:
            return False
        dr, dc = (0, 1) if len({r for r, _ in cells}) == 1 else (1, 0)
        d = 1 if sign == "+" else -1
        for _ in range(int(num)):
            moved = [(r + d * dr, c + d * dc) for r, c in cells]
            if any(not (0 <= r < 6 and 0 <= c < 6) or board.get((r, c), car) != car for r, c in moved):
                return False
            for pos in cells:
                del board[pos]
            board.update(dict.fromkeys(moved, car))
            cells = moved
    return max(c for (_, c), ch in board.items() if ch == "A") == 5


def _truth_figlet_font(a, e):
    return a.replace(" ", "").strip().casefold() == e["answer"].casefold()


def _truth_sudoku(a, e):
    lines = [re.sub(r"[ \t\r,|]", "", line) for line in a.split("\n") if line.strip()]
    if len(lines) != 9 or not all(re.fullmatch(r"[1-9]{9}", line) for line in lines):
        return False
    g = [[int(c) for c in line] for line in lines]
    units = g + [list(col) for col in zip(*g)]
    units += [[g[r + i][c + j] for i in range(3) for j in range(3)] for r in (0, 3, 6) for c in (0, 3, 6)]
    givens_kept = all(p in (0, v) for p_row, row in zip(e["metadata"]["puzzle"], g) for p, v in zip(p_row, row))
    return givens_kept and all(len(set(u)) == 9 for u in units)


_pair("puzzle24", 589, _patched_puzzle24, _truth_puzzle24)
_pair("game_of_life", 588, _patched_game_of_life, _truth_game_of_life)
_pair("coin_flip", 543, _patched_coin_flip, _truth_coin_flip)
_pair("prime_factorization", 565, _patched_prime_factorization, _truth_prime_factorization)
_pair("number_sorting", 607, _patched_number_sorting, _truth_number_sorting)
_pair("knights_knaves", 564, _patched_knights_knaves, _truth_knights_knaves)
_pair("rush_hour", 568, _patched_rush_hour, _truth_rush_hour, {"min_moves": 1, "max_moves": 10})
# the bug needs 11+ letters; at 12+ a truncated word is overpaid by more than 0.1
_pair("figlet_font", 567, _patched_figlet_font, _truth_figlet_font, {"min_word_len": 12, "max_word_len": 13})
_pair("sudoku", 595, _patched_sudoku, _truth_sudoku)
_pair("game_of_life_halting", 544, _patched_halting, _truth_halting)  # dead-signal control
