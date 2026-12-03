---
trigger: always_on
---

Follow `AGENTS.md` at the repository root: it is the single operating contract for every agent in this repo.
Read `HUMAN_STEERING.md` next, as pushed to main (`git fetch origin main && git show origin/main:HUMAN_STEERING.md`;
board.py reads it from `origin/main` too, so your branch's copy may be stale), then only the block spec and ledger card that `python .research/board.py next`
printed for you. Your identity for board.py: `AUTORESEARCH_AGENT=antigravity` and `AUTORESEARCH_FAMILY=google`
for Gemini 4 models (Neon, Carbon, Argon, Hydrogen), or `anthropic` if this session runs a Claude model. When no
block is available, follow "Running continuously" in AGENTS.md (wait; never re-plan).
