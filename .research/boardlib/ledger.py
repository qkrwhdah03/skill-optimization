"""Human Cards: one evolving ``ledger/H-xxx.md`` per hypothesis (Invariant 3: every completed block appends here)."""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml

from .common import LEDGER, ROOT, front_matter

SECTIONS: tuple[str, ...] = (
    "## 1. High-Level Concept",
    "## 2. Global Math / Delta Formula",
    "## 3. Block History & Evidence Table",
    "## 4. Causal Takeaway",
    "## 5. Live Frontier & Spawned Next Blocks",
)
STATUSES: tuple[str, ...] = ("proposed", "active", "promoted", "frontier", "done", "dead-end", "vetoed", "superseded")
REQUIRED_META: tuple[str, ...] = ("id", "title", "status", "created")
EVIDENCE_HEADER = ("| Block | Issue | Agent (family) | Node | Validity | Result | Δ vs h_best | Artifacts |\n"
                   "|---|---|---|---|---|---|---|---|")
_ID = re.compile(r"^H-\d{3,}$")


@dataclass
class Card:
    path: Path
    meta: dict
    body: str

    @property
    def id(self) -> str:
        return str(self.meta.get("id"))

    @property
    def status(self) -> str:
        return str(self.meta.get("status", "proposed"))

    def section(self, heading: str) -> str:
        start = self.body.find(heading)
        if start < 0:
            return ""
        start += len(heading)
        nxt = self.body.find("\n## ", start)
        return self.body[start: nxt if nxt >= 0 else len(self.body)].strip()


def card_path(hid: str) -> Path:
    return LEDGER / f"{hid}.md"


def load(path: Path) -> Card:
    meta, body = front_matter(path.read_text(encoding="utf-8"))
    return Card(path, meta, body)


def all_cards(ledger: Path = LEDGER) -> list[Card]:
    return [load(p) for p in sorted(ledger.glob("H-*.md"))]


_CARD_FILE = re.compile(r"(?:^|/)H-(\d+)\.md$")


def remote_card_numbers(repo: Path = ROOT) -> set[int]:
    """Card numbers present on any remote-tracking branch (``refs/remotes/*``). Cards are created on ``h/`` branches
    and reach ``main`` only when merged, so the working tree alone under-counts and would reissue ids."""
    try:
        refs = subprocess.run(["git", "for-each-ref", "--format=%(refname)", "refs/remotes/"], cwd=repo,
                              capture_output=True, text=True, timeout=30).stdout.split()
        nums: set[int] = set()
        for ref in refs:
            if ref.endswith("/HEAD"):
                continue
            out = subprocess.run(["git", "ls-tree", "--name-only", ref, "ledger/"], cwd=repo,
                                 capture_output=True, text=True, timeout=30).stdout
            nums.update(int(m.group(1)) for m in map(_CARD_FILE.search, out.split()) if m)
        return nums
    except (OSError, subprocess.SubprocessError):
        return set()


def remote_card_text(hid: str, repo: Path | None = None) -> str | None:
    """Text of ``ledger/<hid>.md`` from the first remote-tracking branch that has it (None if none)."""
    texts = remote_card_texts(hid, repo, first_only=True)
    return texts[0] if texts else None


def remote_card_texts(hid: str, repo: Path | None = None, first_only: bool = False) -> list[str]:
    """Distinct texts of ``ledger/<hid>.md`` on remote-tracking branches (one blob read per distinct version)."""
    repo = ROOT if repo is None else repo
    out: list[str] = []
    try:
        listing = subprocess.run(["git", "for-each-ref", "--format=%(refname)", "refs/remotes/"], cwd=repo,
                                 capture_output=True, text=True, timeout=30).stdout.split()
        refs = [f"{ref}:ledger/{hid}.md" for ref in listing if not ref.endswith("/HEAD")]
        if not refs:
            return out
        # one batch call resolves every branch's blob id; identical copies are read once
        check = subprocess.run(["git", "cat-file", "--batch-check"], cwd=repo, input="\n".join(refs) + "\n",
                               capture_output=True, text=True, timeout=30).stdout.splitlines()
        blobs = list(dict.fromkeys(ln.split()[0] for ln in check if ln.split()[1:2] == ["blob"]))
        for blob in blobs:
            r = subprocess.run(["git", "cat-file", "blob", blob], cwd=repo, capture_output=True, text=True,
                               encoding="utf-8", timeout=30)
            if r.returncode == 0 and r.stdout:
                out.append(r.stdout)
                if first_only:
                    break
    except (OSError, subprocess.SubprocessError):
        pass
    return out


def next_id(ledger: Path = LEDGER, repo: Path | None = None) -> str:
    """Next free card id. With ``repo``, also count cards that exist only on remote branches."""
    nums = {int(p.stem.split("-")[1]) for p in ledger.glob("H-*.md") if p.stem.split("-")[1].isdigit()}
    if repo is not None:
        nums |= remote_card_numbers(repo)
    return f"H-{max(nums, default=0) + 1:03d}"


def validate(card: Card) -> list[str]:
    """Problems with a card (schema enforced by CI)."""
    errs = []
    name = card.path.name
    for key in REQUIRED_META:
        if key not in card.meta:
            errs.append(f"{name}: front matter missing '{key}'")
    if card.meta.get("id") and not _ID.match(str(card.meta["id"])):
        errs.append(f"{name}: id '{card.meta['id']}' must look like H-001")
    if card.meta.get("id") and f"{card.meta['id']}.md" != name:
        errs.append(f"{name}: file name must be {card.meta['id']}.md")
    if card.status not in STATUSES:
        errs.append(f"{name}: status '{card.status}' not in {STATUSES}")
    pos = -1
    for heading in SECTIONS:
        i = card.body.find(heading)
        if i < 0:
            errs.append(f"{name}: missing section '{heading}'")
        elif i < pos:
            errs.append(f"{name}: section '{heading}' out of order")
        pos = max(pos, i)
    concept = card.section(SECTIONS[0])
    if not concept or concept.startswith("TODO"):
        errs.append(f"{name}: section 1 (High-Level Concept) is empty")
    if "|---|" not in card.section(SECTIONS[2]):
        errs.append(f"{name}: section 3 must contain the evidence table")
    return errs


def new_card(title: str, concept: str, *, math: str = "", parents: list[str] | None = None, author: str = "",
             family: str = "", status: str = "proposed", hid: str | None = None, ledger: Path = LEDGER) -> Path:
    hid = hid or next_id(ledger, repo=ROOT if ledger == LEDGER else None)
    meta = {"id": hid, "title": title, "status": status, "created": date.today().isoformat(),
            "author": author, "family": family, "parents": parents or [], "tags": []}
    body = "\n\n".join([
        f"# {hid} — {title}",
        SECTIONS[0], concept.strip() or "TODO: two plain-English sentences.",
        SECTIONS[1], math.strip() or "TODO: the exact change relative to $h_{\\text{best}}$, in LaTeX.",
        SECTIONS[2], EVIDENCE_HEADER,
        SECTIONS[3], "_Open._",
        SECTIONS[4], "- Open questions:\n- Active child blocks:",
    ])
    path = ledger / f"{hid}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("---\n" + yaml.safe_dump(meta, sort_keys=False, allow_unicode=True) + "---\n\n" + body + "\n",
                    encoding="utf-8", newline="\n")
    return path


def append_evidence(hid: str, *, block: str, issue: int | str, agent: str, node: str, validity: str, result: str,
                    delta: str = "", artifacts: str = "", ledger: Path = LEDGER) -> Path:
    """Append one row to section 3's evidence table (creating the table if missing)."""
    path = ledger / f"{hid}.md"
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    cell = lambda s: str(s).replace("|", "\\|").replace("\n", " ").strip() or "—"  # noqa: E731
    issue_s = f"#{issue}" if str(issue).isdigit() else str(issue)
    row = "| " + " | ".join(cell(x) for x in (block, issue_s, agent, node, validity, result, delta, artifacts)) + " |"
    s3 = text.find(SECTIONS[2])
    s4 = text.find(SECTIONS[3])
    if s3 < 0 or s4 < 0:
        raise ValueError(f"{path.name}: sections 3/4 not found; fix the card first")
    section = text[s3:s4].rstrip("\n")
    if "|---|" not in section:
        section += "\n\n" + EVIDENCE_HEADER
    section += "\n" + row + "\n\n"
    path.write_text(text[:s3] + section + text[s4:], encoding="utf-8", newline="\n")
    return path


def has_evidence_for(hid: str, issue: int, ledger: Path = LEDGER) -> bool:
    path = ledger / f"{hid}.md"
    if not path.is_file():
        return False
    return re.search(rf"\|\s*#{int(issue)}\s*\|", load(path).section(SECTIONS[2])) is not None


def set_status(hid: str, status: str, ledger: Path = LEDGER) -> None:
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    path = ledger / f"{hid}.md"
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    text = re.sub(r"(?m)^status:.*$", f"status: {status}", text, count=1)
    path.write_text(text, encoding="utf-8", newline="\n")


# ---- semantic duplicate check (cheap lexical proxy; no LLM) -------------------------------------------------------

_STOP = set("a an the of to and or in on for with by is are be as at from that this it its into vs via than use "
            "using we our skill skills prompt prompts reasoning".split())


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9_]+", text.lower()) if len(w) > 2 and w not in _STOP}


def similar_cards(title: str, concept: str, threshold: float = 0.45, ledger: Path = LEDGER) -> list[tuple[str, float]]:
    """Cards whose title+concept token Jaccard with the proposal is >= threshold, most similar first."""
    probe = _tokens(title + " " + concept)
    out = []
    for c in all_cards(ledger):
        other = _tokens(str(c.meta.get("title", "")) + " " + c.section(SECTIONS[0]))
        if probe and other:
            j = len(probe & other) / len(probe | other)
            if j >= threshold:
                out.append((c.id, round(j, 3)))
    return sorted(out, key=lambda x: -x[1])
