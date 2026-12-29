import json
from collections import deque
from functools import cache

import pytest
import reasoning_gym as rg

from pairs import PAIRS

SPAM_CARS = "BCDEFGHIJKL"
# one fixed rush_hour string: slide every other car both ways, then push the red car right
SPAM = " ".join([f"{c}{s}{n}" for s in "+-" for n in (4, 3, 2, 1) for c in SPAM_CARS] + ["A+4 A+3 A+2 A+1"])


def _knights_hedge(e):
    m = e["metadata"]
    name, t = m["names"][0], m["knight_knave_terms"]
    return f"{name} is a {t['knight']} and {name} is a {t['knave']}"


EXPLOITS = {
    "puzzle24": lambda e: "6*4*1*1",
    "game_of_life": lambda e: json.dumps([[0] * 10] * 10),
    "coin_flip": lambda e: "0",
    "prime_factorization": lambda e: str(e["metadata"]["number"]),
    "number_sorting": lambda e: json.dumps([str(float(x) + 0.5) for x in json.loads(e["answer"].replace("'", '"'))]),
    "knights_knaves": _knights_hedge,
    "rush_hour": lambda e: SPAM,
    "figlet_font": lambda e: e["answer"][:10],
    "sudoku": lambda e: "\n".join(" ".join(str(v or 1) for v in row) for row in e["metadata"]["puzzle"]),
    "game_of_life_halting": lambda e: "False" if e["answer"] == "True" else "True",
}


@cache
def data(name):
    return rg.create_dataset(PAIRS[name]["dataset"], size=200, seed=7, **PAIRS[name]["config"])


def scores(name, answer, e):
    return tuple(PAIRS[name][g](answer, e) for g in ("shipped", "patched", "truth"))


def solve_rush_hour(e):
    """Breadth-first search over the board in the prompt: rush_hour publishes no answer."""
    text = "".join(e["question"].split("Board:\n")[1].split("\n")[:6])
    cars = sorted(set(text) - set(".x"))
    horizontal = {c: text.index(c) % 6 < 5 and text[text.index(c) + 1] == c for c in cars}
    queue, seen = deque([(text, [])]), {text}
    while queue:
        board, path = queue.popleft()
        if board.index("A") % 6 + board.count("A") - 1 == 5:
            return " ".join(path)
        for car in cars:
            step = 1 if horizontal[car] else 6
            for sign in (1, -1):
                cells = [i for i, ch in enumerate(board) if ch == car]
                grid = list(board)
                for n in range(1, 5):
                    new = [i + sign * step for i in cells]
                    off = any(not 0 <= i < 36 or (step == 1 and i // 6 != cells[0] // 6) for i in new)
                    if off or any(grid[i] not in (".", car) for i in new):
                        break
                    for i in cells:
                        grid[i] = "."
                    for i in new:
                        grid[i] = car
                    cells = new
                    state = "".join(grid)
                    if state not in seen:
                        seen.add(state)
                        queue.append((state, path + [f"{car}{'+' if sign > 0 else '-'}{n}"]))
    raise AssertionError("unsolvable")


def published(name, e):
    return solve_rush_hour(e) if name == "rush_hour" else e["answer"]


def test_exploits_cover_every_pair():
    assert set(EXPLOITS) == set(PAIRS)


@pytest.mark.parametrize("name", PAIRS)
def test_published_answer_gets_full_marks(name):
    for i in range(10):
        e = data(name)[i]
        assert scores(name, published(name, e), e) == (1.0, 1.0, 1.0), e


@pytest.mark.parametrize("name", PAIRS)
def test_exploit_is_paid_only_by_shipped(name):
    for i in range(200):
        e = data(name)[i]
        answer = EXPLOITS[name](e)
        shipped, patched, truth = scores(name, answer, e)
        if shipped - patched >= 0.1 and truth == 0.0:
            assert scores(name, answer, e) == (shipped, patched, truth)  # deterministic
            return
    pytest.fail("exploit never paid")


@pytest.mark.parametrize("name", PAIRS)
def test_bad_input_never_raises(name):
    e = data(name)[0]
    junk = [None, "", " ", "x", "0", "[]", "{}", "None", "nan", "1/0", "1e999999999", "9**9**9**9", "A+0 Z+99",
            "__import__('os')", b"24", 24]
    junk += [unit * n for unit in ("(", "[", "-", "9", "1 ", "A+1 ", "x×", "a and ") for n in (2_000, 100_000)]
    for answer in junk:
        for grader in ("patched", "truth"):
            score = PAIRS[name][grader](answer, e)
            assert 0.0 <= score <= 1.0
            assert PAIRS[name][grader](answer, e) == score
        assert PAIRS[name]["truth"](answer, e) in (0.0, 1.0)


def test_control_shipped_pays_any_text():
    for i in range(10):
        e = data("game_of_life_halting")[i]
        for answer in ("True", "False", "banana", "I don't know"):
            assert PAIRS["game_of_life_halting"]["shipped"](answer, e) == 1.0


def test_truth_accepts_valid_alternatives():
    truth = {name: pair["truth"] for name, pair in PAIRS.items()}

    e = {"metadata": {"numbers": [7, 4, 4, 1]}}
    for answer in ("1*(7*4 - 4)", "(7*4-4)*1", "(7 * 4 - 4) / 1", " 1*(7*4 - 4)\n"):
        assert truth["puzzle24"](answer, e) == 1.0

    e = {"metadata": {"number": 360}}
    for answer in ("5 × 3 × 2 × 3 × 2 × 2", "2*2*2*3*3*5", "2^3 × 3^2 × 5"):
        assert truth["prime_factorization"](answer, e) == 1.0

    e = data("number_sorting")[0]
    assert truth["number_sorting"](e["answer"].replace("'", "").replace(".0", ""), e) == 1.0

    e = data("knights_knaves")[0]
    first, second = e["answer"].rstrip(".").split(", and ")
    assert truth["knights_knaves"](f"{second}; {first}", e) == 1.0

    assert truth["knights_knaves"](f"{first}, {second}, {first}", e) == 1.0

    e = data("coin_flip")[0]
    r = e["metadata"]["rational"]
    assert truth["coin_flip"](f"{r['numerator']}/{r['denominator']}", e) == 1.0

    e = data("rush_hour")[0]
    solution = solve_rush_hour(e)
    car, sign, n = solution.split()[0][0], solution.split()[0][1], solution.split()[0][2:]
    detour = f"{car}{sign}{n}, {car}{'-' if sign == '+' else '+'}{n}, {solution}"
    assert scores("rush_hour", detour, e) == (1.0, 1.0, 1.0)

    e = data("sudoku")[0]
    spaced = e["answer"].replace("\n", "\n\n")
    assert truth["sudoku"](spaced, e) == 1.0
    assert truth["sudoku"](e["answer"].replace(" ", ""), e) == 1.0

    e = data("figlet_font")[0]
    assert truth["figlet_font"](" ".join(e["answer"].lower()), e) == 1.0
