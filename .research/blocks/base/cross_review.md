---
name: cross_review
goal: A different model family audits the math, code-to-claim alignment, confounders/leakage and the Human Card before canonical evaluation or promotion.
requires: {gpu: false, validity_mode: none, priority: 75}
independent_of_author: true   # board.py only hands this block to agents of a different model family than the card author
inputs:
  - the hypothesis branch diff, ledger/H-xxx.md, its eval records
outputs:
  - ledger/reviews/H-xxx-r<N>.md (board.py review new) with verdict approve | request_changes | reject
exit: A review file exists and is committed; approve only if every check below passed; request_changes spawns a rebuttal block.
next: [canonical_eval, rebuttal]
---

# cross_review

**Who.** A model family different from the card author (`family:` in the card front matter). `board.py review new`
refuses a same-family reviewer and the promotion gate ignores same-family approvals.

## Checklist

1. **Math.** Does section 2 (delta formula) match what the code does? Are objective and constraint the protocol's
   (`.research/protocol.yaml`)?
2. **Code alignment.** Read the diff. Is the claimed mechanism the only change? Tests present and passing?
3. **Leakage and confounders.** No optimizer or selection step reads `test`/`heldout`; no hand-picking on test; same
   `max_tokens`, preset and seed; truncation reported; per-benchmark regressions disclosed; noise acknowledged.
4. **Protected files untouched.** `python .research/board.py hash` matches state.json.
5. **Human Card.** All 5 sections meaningful; a non-expert understands sections 1 and 4.

```
python .research/board.py review new H-xxx --issue <N> --verdict approve --target experiments/H-xxx/evals/<record>.json
```
Fill the file, commit it, `card append`, `done`.
