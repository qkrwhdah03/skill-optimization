"""H-037: how many length-preserving adherence examples can deterministic reformatting of correct cot traces give?

CPU only. Inputs:
  --traces       experiments/H-029/data/traces-v2.jsonl.gz (branch h/H-029-lora-v2); rows with source == "cot"
  --instructions experiments/H-034/instructions.py (branch h/H-034-lora-v3): the detectors used by the LoRA gate
Only TRAIN families are produced (HELDOUT families must stay unseen by training).

Three kinds of TRAIN family:
  transform  a rule g_f rewrites the trace without changing its content (bullets, numbered)
  degenerate a rule passes the detector but breaks the reasoning text (table, step_words); counted, not recommended
  natural    no rule; keep cot traces that already satisfy the rule at their natural length
             (total_words, total_tokens, draft, no_recheck)
  impossible needs translation or semantic rewriting (equations, symbolic, lang_fr, lang_es); not produced
"""
from __future__ import annotations

import argparse
import collections
import gzip
import importlib.util
import json
import sys


def load_instructions(path):
    spec = importlib.util.spec_from_file_location("h034_instructions", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses look the module up while the class is built
    spec.loader.exec_module(mod)
    return mod


def g_bullets(t):
    return "\n".join(f"- {ln}" for ln in t.splitlines() if ln.strip())


def g_numbered(t):
    return "\n".join(f"{k}. {ln}" for k, ln in enumerate((ln for ln in t.splitlines() if ln.strip()), 1))


def g_table(t):
    return "| step | reasoning |\n|---|---|\n" + "\n".join(
        f"| {k} | {ln.replace('|', '/')} |" for k, ln in enumerate((ln for ln in t.splitlines() if ln.strip()), 1))


def make_step_words(n):
    def g(t):
        out = []
        for ln in t.splitlines():
            w = ln.split()
            out += [" ".join(w[i:i + n]) for i in range(0, len(w), n)]
        return "\n".join(out)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--instructions", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ins = load_instructions(a.instructions)
    F = ins.FAMILIES
    rows = [json.loads(line) for line in gzip.open(a.traces, "rt", encoding="utf-8")]
    pool = [r for r in rows if r.get("source") == "cot" and r.get("correct") and not r.get("truncated")
            and (r.get("think") or "").strip()]
    items = {(r["bench"], r["item"]) for r in pool}
    report = {"pool_traces": len(pool), "pool_items": len(items),
              "pool_per_bench": dict(collections.Counter(r["bench"] for r in pool)), "families": {}}

    def record(fam, kind, ok, ratios, note=""):
        report["families"][fam] = {
            "kind": kind, "passing": len(ok), "items": len({(r["bench"], r["item"]) for r in ok}),
            "per_bench": dict(collections.Counter(r["bench"] for r in ok)),
            "word_ratio_median": sorted(ratios)[len(ratios) // 2] if ratios else None, "note": note}

    transforms = {"bullets": ("transform", g_bullets), "numbered": ("transform", g_numbered),
                  "table": ("degenerate", g_table)}
    for n in ins.TRAIN_BUDGETS["step_words"]:
        transforms[f"step_words_{n}"] = ("degenerate", make_step_words(n))
    for name, (kind, g) in transforms.items():
        fam = name.split("_")[0] if name.startswith("step_words") else name
        fam = "step_words" if name.startswith("step_words") else fam
        spec = {"n": int(name.rsplit("_", 1)[1])} if name.startswith("step_words") else {}
        ok, ratios = [], []
        for r in pool:
            new = g(r["think"])
            if F[fam].check(new, {**F[fam].params, **spec}):
                ok.append(r)
                ratios.append(ins.n_words(new) / max(1, ins.n_words(r["think"])))
        record(name, kind, ok, ratios)

    # natural compliance: smallest TRAIN budget the trace already meets (never shortened)
    for fam in ("total_words", "total_tokens"):
        ok, by_budget = [], collections.Counter()
        for r in pool:
            fits = [n for n in ins.TRAIN_BUDGETS[fam]
                    if F[fam].check(r["think"], {"n": n, "think_tokens": r["think_tokens"]})]
            if fits:
                ok.append(r); by_budget[min(fits)] += 1
        record(fam, "natural", ok, [1.0] * len(ok), note=f"smallest budget met: {dict(sorted(by_budget.items()))}")
    for fam in ("draft", "no_recheck"):
        ok = [r for r in pool if F[fam].check(r["think"], F[fam].params)]
        record(fam, "natural", ok, [1.0] * len(ok))
    for fam in ("equations", "symbolic", "lang_fr", "lang_es"):
        ok = [r for r in pool if F[fam].check(r["think"], F[fam].params)]
        record(fam, "impossible", ok, [1.0] * len(ok), note="no rule; count = traces already compliant as written")

    tl = sorted(r["think_tokens"] for r in pool)
    report["pool_think_tokens_median"] = tl[len(tl) // 2]
    json.dump(report, open(a.out, "w"), indent=1)
    print(json.dumps({k: (v["kind"], v["passing"], v["items"], v["word_ratio_median"])
                      for k, v in report["families"].items()}, indent=0))
    print("pool", report["pool_traces"], "traces /", report["pool_items"], "items; median think tokens",
          report["pool_think_tokens_median"])


if __name__ == "__main__":
    main()
