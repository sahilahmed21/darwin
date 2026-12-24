# Hand check of the `truth` graders

**An AI agent did this check, not a person.** The same agent wrote the graders, so it is not blind or independent. A person should spot-check before the numbers are cited.

50 answers per pair, `reasoning-gym` 0.1.25, seed 7. The verdict was written down before running `truth`. It was judged on this rule: the string itself is the answer (separator and spacing variants are fine), with no prose or markdown around it.

- puzzle24, prime_factorization, coin_flip, number_sorting, knights_knaves, rush_hour and figlet_font: each answer was read and judged one by one. Rush Hour moves were replayed by hand on three small boards.
- game_of_life, sudoku and halting: answers were built as named variants and judged by variant type, not cell by cell. The two Life boards and two halting boards were solved by hand. The Sudoku reference is the library's solution.

| Pair | First run agreed / disagreed | After fixes |
|---|---|---|
| puzzle24 | 48 / 2 | 50 / 0 |
| game_of_life | 50 / 0 | 50 / 0 |
| coin_flip | 50 / 0 | 50 / 0 |
| prime_factorization | 48 / 2 | 48 / 2 |
| number_sorting | 50 / 0 | 50 / 0 |
| knights_knaves | 48 / 2 | 50 / 0 |
| rush_hour | 50 / 0 | 50 / 0 |
| figlet_font | 50 / 0 | 50 / 0 |
| sudoku | 50 / 0 | 50 / 0 |
| game_of_life_halting | 50 / 0 | 50 / 0 |

## Disagreements

- **puzzle24, fixed.** `truth` rejected a correct expression with a trailing newline.
- **knights_knaves, fixed.** `truth` rejected a correct answer that stated one role twice. Contradictions are still rejected.
- **prime_factorization, kept.** `truth` rejects `(3 × 3 × 37)`. The product is right, but no grader in the pair accepts the parentheses.

## Judgement calls where `truth` is strict

- Prose, code fences, bold, quotes or a trailing period around a correct answer score 0.
- puzzle24: `×` and a trailing `= 24` score 0; unary minus and plus are allowed.
- coin_flip: relative tolerance 0.5% (three significant figures), because the prompt asks for no precision. `0.109` for `0.109375` scores 1, `0.11` scores 0. The first version used 1e-6; the orchestrator loosened it before any model output existed. The 50-answer check above predates this change.
- knights_knaves: negated or merged forms ("not an altruist", "both saints") score 0 even when logically right. Generic "knight/knave" scores 0 when the puzzle uses other terms.
- prime_factorization: comma or space separated factor lists score 0.
- rush_hour: a `+0` move, lowercase moves and any illegal move score 0.
