"""H-037: build data/traces-rule.jsonl.gz, a length-preserving adherence set made by rule (no LLM rewriter).

Every row of source "rule" is a correct, untruncated base cot trace of the train split (H-029 traces-v2) whose
<think> is reformatted deterministically (bullets: "- " per line; numbered: "k. " per line). Content and length are
unchanged (word ratio 1.00 / 1.02, see rule-format-b101.json). The prompt is the cot prompt with the instruction
prepended exactly as common.build_prompt does (instruction block, blank line, question block), native frame.
The cot rows are copied unchanged as the default-behaviour anchor.

Size is matched to v1 (H-027 #57: 970 instructed + 323 cot = 1293) so that, against v1, only the trace data changes.

    python experiments/H-037/build_rule_traces.py --v2 <traces-v2.jsonl.gz> [--n-instructed 970 --seed 0]
"""
from __future__ import annotations

import argparse
import collections
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from instructions import FAMILIES, TRAIN_BUDGETS, Instruction, make_rule, n_words  # noqa: E402

import gzip  # noqa: E402
import json  # noqa: E402

RULE_FAMILIES = ("bullets", "numbered")


def g_bullets(t: str) -> str:
    return "\n".join(f"- {ln}" for ln in t.splitlines() if ln.strip())


def g_numbered(t: str) -> str:
    return "\n".join(f"{k}. {ln}" for k, ln in enumerate((ln for ln in t.splitlines() if ln.strip()), 1))


G = {"bullets": g_bullets, "numbered": g_numbered}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", required=True, help="experiments/H-029/data/traces-v2.jsonl.gz (h/H-029-lora-v2)")
    ap.add_argument("--n-instructed", type=int, default=970)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "data" / "traces-rule.jsonl.gz"))
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows = [json.loads(line) for line in gzip.open(a.v2, "rt", encoding="utf-8")]
    cot = [r for r in rows if r["source"] == "cot" and r["keep"] and r["correct"] and not r["truncated"]
           and (r["think"] or "").strip()]
    if not all(not r["instruction"] and r["train_prompt"].startswith("Q:") for r in cot):
        raise SystemExit("unexpected cot prompt: instruction would not be prepended like build_prompt")
    out_rows, ratios = [], collections.defaultdict(list)
    for r in cot:
        fam = rng.choice(RULE_FAMILIES)
        ins = Instruction([make_rule(fam, rng, TRAIN_BUDGETS)], "native")
        think = G[fam](r["think"])
        ok = bool(FAMILIES[fam].check(think, FAMILIES[fam].params))
        ratios[fam].append(n_words(think) / max(1, n_words(r["think"])))
        out_rows.append({**r, "source": "rule", "instruction": ins.to_dict(), "families": [fam],
                         "train_prompt": ins.text("native", rng) + "\n\n" + r["train_prompt"], "think": think,
                         "comply": {fam: ok, "all": ok}, "ratio": ratios[fam][-1], "keep": ok})
    rng.shuffle(out_rows)
    kept = 0
    for r in out_rows:  # match v1's instructed count; the rest stay in the file with keep=False
        if r["keep"]:
            kept += 1
            r["keep"] = kept <= a.n_instructed
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(a.out, "wt", encoding="utf-8") as f:
        for r in cot + out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"cot_rows": len(cot), "rule_rows": len(out_rows), "rule_kept": sum(r["keep"] for r in out_rows),
               "by_family_kept": dict(collections.Counter(r["families"][0] for r in out_rows if r["keep"])),
               "median_word_ratio": {f: sorted(v)[len(v) // 2] for f, v in ratios.items()},
               "by_bench_kept": dict(collections.Counter(r["bench"] for r in out_rows if r["keep"]))}
    Path(a.out.replace(".jsonl.gz", ".summary.json")).write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
