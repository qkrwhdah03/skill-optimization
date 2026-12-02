---
name: engineering_fix
goal: Debug instability on a promising candidate (truncation, parse failures, optimizer collapse, crashes, OOM, empty generations) with bounded retries.
requires: {gpu: true, min_vram_gb: 16, validity_mode: proxy, priority: 55, checkpointable: true}
inputs:
  - the failing branch / run dir and the critic's diagnosis
outputs:
  - fix commit(s) and a regression test in tests/
  - a re-run proxy record showing the failure is gone
exit: The failure mode is fixed and re-measured, or after at most 3 attempts the block closes (outcome engineer or bad) with the reason.
next: [critic_triage]
---

# engineering_fix

**Budget.** At most 2 `engineering_fix` blocks per hypothesis (Invariant 2) and at most 3 fix-and-rerun attempts
inside one block. If it is still broken, write why and close with `--outcome bad`, or ask a human to raise the
budget in `HUMAN_STEERING.md`.

## Procedure

1. Reproduce with the smallest command: `--mock` first, then `--limit 2` on one benchmark on GPU.
2. Fix the cause, not the symptom. Never touch protected files (`.research/protocol.yaml: protected_paths`). If the
   bug is in the evaluator or a benchmark scorer, stop and add it to "Requests to humans" in `HUMAN_STEERING.md`.
3. Add a test reproducing the bug; `python -m pytest -q` must pass.
4. Re-run the parent's proxy eval with identical settings, append evidence, spawn `critic_triage`.
