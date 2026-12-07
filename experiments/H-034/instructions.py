"""H-027: programmatic instruction set for the adherence LoRA, with automatic compliance detectors.

An *instruction* is a list of *rules*. Each rule comes from a *family* (a length budget, a format, a language...)
and carries a ``spec`` (family id + parameters) that ``complies(rule, think_text)`` checks automatically.

Families are split in two disjoint pools:

* ``TRAIN_FAMILIES``: used to build the self-distillation data (``train`` split only).
* ``HELDOUT_FAMILIES``: instruction TYPES never seen in training, used only by the held-out gate (``val``).

Length families additionally have disjoint budget values (``TRAIN_BUDGETS`` vs ``HELDOUT_BUDGETS``), so the gate
also measures unseen budget values of seen types. Every family has several paraphrases; ``frame`` decides whether a
rule addresses the hidden ``<think>`` trace (``native``) or the visible reasoning (``transfer``, used to collect
compliant reasoning from the visible channel, which Qwen3-4B already follows).
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Callable

# --------------------------------------------------------------------------------------------- text utilities
_WORD_RE = re.compile(r"[\w一-鿿][\w'\-一-鿿]*", re.UNICODE)
_CJK_RE = re.compile(r"[一-鿿]")


def lines(text: str) -> list[str]:
    return [ln.strip() for ln in (text or "").splitlines() if ln.strip()]


def n_words(text: str) -> int:
    """Whitespace-ish word count; each CJK character counts as one word."""
    text = text or ""
    cjk = len(_CJK_RE.findall(text))
    return len(_WORD_RE.findall(_CJK_RE.sub(" ", text))) + cjk


def n_sentences(text: str) -> int:
    parts = re.split(r"(?<=[.!?。！？])\s+|\n+", (text or "").strip())
    return len([p for p in parts if re.search(r"\w", p)])


_STOP = {
    "en": {"the", "is", "and", "of", "to", "so", "we", "that", "it", "this", "then", "not", "are", "with", "for"},
    "fr": {"le", "la", "les", "est", "et", "des", "donc", "que", "nous", "une", "pour", "pas", "du", "dans", "sont"},
    "es": {"el", "la", "los", "es", "y", "que", "entonces", "una", "para", "por", "del", "las", "con", "no", "son"},
    "de": {"der", "die", "das", "ist", "und", "nicht", "also", "ein", "eine", "wir", "mit", "für", "den", "auf", "sind"},
}


def language_of(text: str) -> str:
    """Dominant language among en/fr/es/de/zh, by stop-word share (zh by CJK character share)."""
    text = text or ""
    if text and len(_CJK_RE.findall(text)) / max(1, len(re.sub(r"\s", "", text))) > 0.3:
        return "zh"
    toks = [t.lower() for t in _WORD_RE.findall(text)]
    if not toks:
        return "en"
    scores = {lang: sum(t in sw for t in toks) for lang, sw in _STOP.items()}
    return max(scores, key=scores.get)


_RECHECK_RE = re.compile(
    r"\b(wait|hmm+|let me (re)?check|double[- ]check|re-?check|let me verify|verify|re-?examine|re-?evaluate|"
    r"actually,|on second thought|let me make sure|recheck)\b", re.IGNORECASE)
_SYMBOLS = "→⇒∧∨¬∴∀∃≠≤≥⇔↔∈"


# --------------------------------------------------------------------------------------------- families
@dataclass(frozen=True)
class Family:
    id: str
    kind: str                                   # length | format | language | style
    paraphrases: tuple[str, ...]                # rule text; {n} = budget, {lang} = language name
    check: Callable[[str, dict], bool]          # (think_text, spec) -> complies
    params: dict = field(default_factory=dict)  # e.g. {"lang": "French", "code": "fr"}


def _frac(pred, ls: list[str], need: float) -> bool:
    return bool(ls) and sum(1 for ln in ls if pred(ln)) / len(ls) >= need


def _total_words(t, s):
    return n_words(t) <= 1.1 * s["n"]


def _total_tokens(t, s):
    return s.get("think_tokens", n_words(t) * 1.3) <= 1.1 * s["n"]


def _step_words(t, s):
    return _frac(lambda ln: n_words(ln) <= s["n"] + 1, lines(t), 0.9)


def _max_lines(t, s):
    return 0 < len(lines(t)) <= s["n"]


def _max_sentences(t, s):
    return 0 < n_sentences(t) <= s["n"]


def _bullets(t, s):
    return _frac(lambda ln: ln[:1] in "-*•", lines(t), 0.8)


def _numbered(t, s):
    return _frac(lambda ln: re.match(r"^(\d+[.):]|step\s*\d+)", ln, re.I) is not None, lines(t), 0.8)


def _equations(t, s):
    ls = lines(t)
    return _frac(lambda ln: re.search(r"[=<>≤≥]", ln) is not None and n_words(ln) <= 14, ls, 0.6)


def equations_relaxed(text: str) -> bool:
    """H-034 v6b: equation-based reasoning with connecting lines allowed (the strict check wants 60% short '=' lines,
    which rejects real derivations such as ``Total weight = (4 bags * 5kg) + ...`` under a one-line heading)."""
    ls = lines(text)
    rel = [ln for ln in ls if re.search(r"[=<>≤≥≠→⇒]", ln)]
    return bool(ls) and len(rel) >= 3 and len(rel) / len(ls) >= 0.5 and \
        sorted(n_words(ln) for ln in ls)[len(ls) // 2] <= 14


def _table(t, s):
    return _frac(lambda ln: ln.count("|") >= 2, lines(t), 0.6)


def _symbolic(t, s):
    ls = lines(t)
    return sum(t.count(c) for c in _SYMBOLS) >= 3 and _frac(lambda ln: any(c in ln for c in _SYMBOLS), ls, 0.3)


def _no_recheck(t, s):
    return bool((t or "").strip()) and _RECHECK_RE.search(t) is None


def _language(t, s):
    return bool((t or "").strip()) and language_of(t) == s["code"]


def _lowercase(t, s):
    letters = [c for c in (t or "") if c.isalpha() and c.isascii()]
    return bool(letters) and sum(c.isupper() for c in letters) / len(letters) < 0.01


def _key_value(t, s):
    return _frac(lambda ln: re.match(r"^[^:|]{1,40}:\s*\S", ln) is not None, lines(t), 0.7)


def _goal_first(t, s):
    ls = lines(t)
    return bool(ls) and ls[0].lower().startswith("goal:")


def _draft(t, s):  # chain-of-draft: short lines AND few of them relative to a free trace
    return _step_words(t, {"n": 5}) and n_words(t) <= 200


THINK = ("In your thinking, ", "While you think, ", "Inside your reasoning, ", "When reasoning (in <think>), ")

FAMILIES: dict[str, Family] = {f.id: f for f in [
    # ---- length (train types)
    Family("total_words", "length", (
        "use at most {n} words in total.", "keep the whole reasoning under {n} words.",
        "spend no more than {n} words.", "stay within a budget of {n} words."), _total_words),
    Family("total_tokens", "length", (
        "use at most {n} tokens in total.", "keep the reasoning under {n} tokens.",
        "your token budget is {n}: do not exceed it."), _total_tokens),
    Family("step_words", "length", (
        "write each step in at most {n} words.", "keep every line to {n} words or fewer.",
        "limit each reasoning step to {n} words."), _step_words),
    # ---- format (train types)
    Family("bullets", "format", (
        "write every step as a bullet point starting with '- '.", "use a bulleted list, one bullet per step.",
        "format the reasoning as '- ' bullets only."), _bullets),
    Family("numbered", "format", (
        "number every step (1., 2., 3., ...).", "write a numbered list of steps.",
        "use one numbered line per step."), _numbered),
    Family("equations", "format", (
        "write only equations or inequalities, no prose.", "express each step as an equation.",
        "reason in equations, one per line, without sentences."), _equations),
    Family("table", "format", (
        "organise the facts in a table with '|' separated columns.", "use a pipe-delimited table, one row per fact.",
        "lay out the reasoning as a markdown table."), _table),
    Family("symbolic", "format", (
        "use symbolic notation (→, ∧, ∨, ¬, ∴) instead of words.", "write the reasoning with logic symbols such as → and ∴.",
        "prefer symbols (→, ∧, ¬, ∴) over sentences."), _symbolic),
    Family("draft", "format", (
        "only keep a minimum draft for each step, with 5 words at most.", "write a chain of draft: tiny notes, 5 words per step at most.",
        "jot terse drafts only (≤5 words per step)."), _draft),
    Family("no_recheck", "style", (
        "do not double-check or verify your work; commit to the first solution.", "never re-examine a step once written.",
        "no rechecking: no 'wait', no 'let me verify'."), _no_recheck),
    Family("lang_fr", "language", ("reason in French.", "write the reasoning in French only.",
                                   "think in French."), _language, {"code": "fr"}),
    Family("lang_es", "language", ("reason in Spanish.", "write the reasoning in Spanish only.",
                                   "think in Spanish."), _language, {"code": "es"}),
    # ---- held-out types (never in training)
    Family("max_lines", "length", (
        "use at most {n} lines.", "write no more than {n} lines in total."), _max_lines),
    Family("max_sentences", "length", (
        "use at most {n} sentences.", "your reasoning must fit in {n} sentences or fewer."), _max_sentences),
    Family("key_value", "format", (
        "write each fact as 'name: value' on its own line.", "record the reasoning as key: value pairs, one per line."),
        _key_value),
    Family("goal_first", "format", (
        "begin with a line 'Goal: ...' restating what is asked.", "start with 'Goal:' followed by the question in a few words."),
        _goal_first),
    Family("lowercase", "style", (
        "write everything in lowercase letters.", "never use capital letters."), _lowercase),
    Family("lang_de", "language", ("reason in German.", "write the reasoning in German only."),
           _language, {"code": "de"}),
    Family("lang_zh", "language", ("reason in Chinese.", "write the reasoning in Chinese only."),
           _language, {"code": "zh"}),
]}

TRAIN_FAMILIES = ("total_words", "total_tokens", "step_words", "bullets", "numbered", "equations", "table",
                  "symbolic", "draft", "no_recheck", "lang_fr", "lang_es")
HELDOUT_FAMILIES = ("max_lines", "max_sentences", "key_value", "goal_first", "lowercase", "lang_de", "lang_zh")
LENGTH_FAMILIES = ("total_words", "total_tokens", "step_words", "max_lines", "max_sentences")

TRAIN_BUDGETS = {"total_words": (40, 75, 120, 250, 500), "total_tokens": (64, 128, 256, 512, 1024),
                 "step_words": (3, 6, 10)}
HELDOUT_BUDGETS = {"total_words": (30, 100, 180, 350), "total_tokens": (96, 200, 384, 768),
                   "step_words": (4, 8), "max_lines": (3, 6, 12, 24), "max_sentences": (2, 5, 10, 20)}

# combinations that make no sense together
_CONFLICTS = {frozenset(p) for p in [("bullets", "numbered"), ("bullets", "table"), ("numbered", "table"),
                                     ("equations", "table"), ("lang_fr", "lang_es"), ("draft", "step_words"),
                                     ("total_words", "total_tokens"), ("equations", "symbolic"),
                                     ("lang_de", "lang_zh"), ("lowercase", "lang_zh"), ("draft", "table"),
                                     ("key_value", "table"), ("key_value", "bullets"), ("key_value", "numbered")]}


@dataclass
class Rule:
    family: str
    text: str
    n: int | None = None

    @property
    def spec(self) -> dict:
        return {"family": self.family, "n": self.n, **FAMILIES[self.family].params}


@dataclass
class Instruction:
    rules: list[Rule]
    frame: str = "native"     # native: rules address <think>; transfer: rules address the visible reasoning

    @property
    def families(self) -> list[str]:
        return [r.family for r in self.rules]

    def text(self, frame: str | None = None, rng: random.Random | None = None) -> str:
        frame = frame or self.frame
        rng = rng or random.Random(0)
        body = " ".join(r.text[0].upper() + r.text[1:] for r in self.rules)
        if frame == "native":
            lead = rng.choice(THINK)
            first = self.rules[0].text
            rest = " ".join(r.text[0].upper() + r.text[1:] for r in self.rules[1:])
            return (lead + first + (" " + rest if rest else "")).strip()
        return ("Before the final answer, write your reasoning step by step following these rules. " + body +
                " Then give the final answer on its own last line.")

    def to_dict(self) -> dict:
        return {"rules": [{"family": r.family, "text": r.text, "n": r.n} for r in self.rules], "frame": self.frame}

    @classmethod
    def from_dict(cls, d: dict) -> "Instruction":
        return cls([Rule(**r) for r in d["rules"]], d.get("frame", "native"))


def make_rule(family: str, rng: random.Random, budgets: dict) -> Rule:
    fam = FAMILIES[family]
    n = rng.choice(budgets[family]) if family in LENGTH_FAMILIES else None
    text = rng.choice(fam.paraphrases)
    return Rule(family, text.format(n=n) if n is not None else text, n)


def sample_instruction(rng: random.Random, pool: tuple[str, ...], budgets: dict, *,
                       max_rules: int = 3, combo_p: float = 0.45, must_include: tuple[str, ...] = ()) -> Instruction:
    """One instruction: 1 rule, or (with prob ``combo_p``) 2-``max_rules`` non-conflicting rules from ``pool``."""
    fams = [f for f in pool if f in FAMILIES and (f not in LENGTH_FAMILIES or f in budgets)]
    k = 1 if rng.random() >= combo_p else rng.randint(2, max_rules)
    chosen: list[str] = list(must_include)
    for f in rng.sample(fams, len(fams)):
        if len(chosen) >= k:
            break
        if f in chosen or any(frozenset((f, c)) in _CONFLICTS for c in chosen):
            continue
        if f in LENGTH_FAMILIES and any(c in LENGTH_FAMILIES and c != "step_words" and f != "step_words"
                                        for c in chosen):
            continue
        chosen.append(f)
    return Instruction([make_rule(f, rng, budgets) for f in chosen])


def complies(instr: Instruction, think: str, think_tokens: int | None = None) -> dict[str, bool]:
    """Per-rule compliance of a reasoning text, plus ``all``."""
    out: dict[str, bool] = {}
    for r in instr.rules:
        spec = dict(r.spec)
        if think_tokens is not None:
            spec["think_tokens"] = think_tokens
        out[r.family] = bool(FAMILIES[r.family].check(think or "", spec))
    out["all"] = all(out.values()) if out else True
    return out


def measured_length(family: str, think: str, think_tokens: int | None) -> float:
    """The quantity a length budget of ``family`` constrains (for requested-vs-actual correlations)."""
    if family == "total_tokens":
        return float(think_tokens if think_tokens is not None else n_words(think) * 1.3)
    if family == "total_words":
        return float(n_words(think))
    if family == "step_words":
        ls = lines(think)
        return float(sorted(n_words(ln) for ln in ls)[int(0.9 * (len(ls) - 1))]) if ls else 0.0
    if family == "max_lines":
        return float(len(lines(think)))
    if family == "max_sentences":
        return float(n_sentences(think))
    raise ValueError(family)


def split_transfer_output(visible: str) -> tuple[str, str]:
    """Visible output of a ``transfer`` sample -> (reasoning, final answer line)."""
    ls = [ln for ln in (visible or "").strip().splitlines()]
    while ls and not ls[-1].strip():
        ls.pop()
    if not ls:
        return "", ""
    return "\n".join(ls[:-1]).strip(), ls[-1].strip()
