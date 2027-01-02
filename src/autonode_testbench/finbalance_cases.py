"""The cases of FinBalance: the published ones are the exam, and its generator makes the practice.

python -m autonode_testbench.finbalance_cases

It fetches one fixed version of the benchmark and writes the cases beside it, outside the history
of this repository. Names that give an answer away are taken out: a published record is called after
its contradiction, and the company's bank account number ends with a part of that name.
"""

import argparse
import json
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from hashlib import sha256
from pathlib import Path
from typing import Any

from autonode_core.environments import Case
from autonode_core.loop import CaseSets, Exams, Worked
from autonode_testbench.finbalance import CONTRADICTIONS, FINBALANCE, balance_sheet, in_order
from autonode_testbench.practice import worked_by_expert

SOURCE = "https://github.com/Devansh1105/finbalance"
COMMIT = "a1062b7b392eaf53311308c2f63cf748b68bb8cf"
HOME = Path(__file__).parents[2] / "data" / "finbalance"
# Only in the exam, so that it also shows what carries over to companies of another kind.
NEW_INDUSTRIES = ("healthcare_clinic", "property_management")
PRACTICE_SEED, VALIDATION_SEED = 2027, 2028
# The published cases were made with this one.
THEIR_SEED = 42
CONTRADICTORY = 0.25
EXAM = "published"

Record = Mapping[str, Any]


def to_case(record: Record, account_types: Mapping[str, str], split: str) -> Case:
    """A record of the benchmark as a case, under a name that says nothing."""
    name = record["record_id"]
    marked = sha256(f"{split}/{name}".encode()).hexdigest()
    number = f"1002-{int(marked[12:20], 16) % 10_000:04d}"
    about = record["metadata"]
    lines = [
        f"Company: {about['entity_name']}",
        f"Industry: {record['industry'].replace('_', ' ')}",
        f"Period: {about['period_label']}, from {record['period_start']} to {record['period_end']}",
        f"Currency of the documents: {about['currency_code']} ({about['currency_symbol']})",
        f"Functional currency: {about['functional_currency_code']}",
        f"Date format: {about['date_format']}",
        f"Indirect tax: {about['tax_regime']}",
        "",
        f"Allowed accounts: {'; '.join(record['allowed_accounts'])}",
    ]
    for document in record["documents"]:
        text = re.sub(r"\b1002-\w{4}\b", number, document["ocr_text"]).strip()
        kind = document["doc_type"].replace("_", " ")
        lines += ["", f"=== {document['doc_id']}: {document['title']} ({kind}) ===", text]
    packet = "\n".join(lines)
    if name in packet:
        raise ValueError(f"the packet names {name}")
    opening: dict[str, Any] = {}
    for section in ("assets", "liabilities", "equity"):
        opening |= record["opening_balance"][section]
    entries = [
        {
            "doc_refs": sorted(set(entry["doc_refs"])),
            "debit_account": entry["debit_account"],
            "credit_account": entry["credit_account"],
            "amount": round(float(entry["amount"]), 2),
        }
        for entry in record["expected_entries"]
    ]
    entries.sort(key=in_order)
    codes = sorted(record["expected_inconsistency_codes"])
    accounts = {name: account_types[name] for name in record["allowed_accounts"]}
    state = {"accounts": accounts, "opening": opening, "entries": [], "contradictions": []}
    case = Case(
        case_id=f"{split}-{marked[:12]}",
        family=f"{split}-{marked[:12]}",
        inputs={"packet": packet},
        initial_state=state,
        expected_state={**state, "entries": entries, "contradictions": codes},
        slices=(
            "contradiction" if codes else "reconcilable",
            f"level_{record['difficulty_level']}",
            record["industry"],
        ),
    )
    if not codes:
        _require_same_balance(case, record["expected_balance_sheet"])
    return case


def _require_same_balance(case: Case, theirs: Mapping[str, Any]) -> None:
    """Our ledger and theirs must come to the same end, or one of them is wrong."""
    ours = balance_sheet(case.expected_state)
    for section, accounts in ours.items():
        for account in accounts.keys() | theirs[section].keys():
            if abs(accounts.get(account, 0) - theirs[section].get(account, 0)) > 0.011:
                raise ValueError(f"{case.case_id}: {account} comes out differently")


def work_mark(case: Case) -> tuple[Any, ...]:
    """Equal for two cases with the same work in other words: the accounts and amounts."""
    right: Any = case.expected_state
    return *sorted(
        (e["debit_account"], e["credit_account"], e["amount"]) for e in right["entries"]
    ), *sorted(case.initial_state["opening"].items())  # type: ignore[union-attr]


def fetch(folder: Path) -> Path:
    """The benchmark at the fixed version. Git itself checks that it is exactly that one."""
    place = folder / f"source-{COMMIT[:12]}"
    if not (place / ".complete").exists():
        place.mkdir(parents=True, exist_ok=True)
        for command in (
            ["init", "--quiet"],
            ["sparse-checkout", "set", "--no-cone", "/finbalance/", "/data/main/records.jsonl"],
            ["fetch", "--quiet", "--depth=1", "--filter=blob:none", SOURCE, COMMIT],
            ["checkout", "--quiet", "FETCH_HEAD"],
        ):
            subprocess.run(["git", "-C", str(place), *command], check=True)
        (place / ".complete").touch()
    return place


def generate(seed: int, count: int) -> Iterable[dict[str, Any]]:
    """New records from the benchmark's own generator, without the industries kept for the exam."""
    from finbalance.generation.builder import DocumentBenchmarkBuilder  # type: ignore
    from finbalance.industry_schemas import INDUSTRIES  # type: ignore

    if seed == THEIR_SEED:
        raise ValueError("that seed made the published cases")
    builder, rng = DocumentBenchmarkBuilder(seed=seed), random.Random(seed)
    industries = [one for one in INDUSTRIES if one not in NEW_INDUSTRIES]
    codes = list(CONTRADICTIONS)
    made = 0
    with tempfile.TemporaryDirectory() as scratch:
        contradictory = rng.random() < CONTRADICTORY
        while made < count:
            about: dict[str, Any] = {"period_type": rng.choice(("month", "quarter", "year"))}
            industry, level = rng.choice(industries), rng.randint(1, 5)
            if contradictory:
                # Every kind as often as the others, which is not so if the generator chooses.
                about |= {"negative_control": True, "negative_control_code": rng.choice(codes)}
            try:
                record = builder.generate_record(
                    f"R{seed}{made:06d}", industry, level, scratch, **about
                )
            except ValueError:
                # Not every kind of contradiction fits every packet, so another packet is tried.
                continue
            made, contradictory = made + 1, rng.random() < CONTRADICTORY
            yield record.to_dict()


def make(folder: Path = HOME, practice: int = 3000, validation: int = 100) -> dict[str, Any]:
    """Writes practice.jsonl and the exams, and tells what is in them."""
    source = fetch(folder)
    sys.path.insert(0, str(source))
    from finbalance.accounts import ACCOUNT_TYPES  # type: ignore

    published = (source / "data/main/records.jsonl").read_text(encoding="utf-8").splitlines()
    exam = [to_case(json.loads(line), ACCOUNT_TYPES, "exam") for line in published]
    seen = {work_mark(case) for case in exam}

    def fresh(seed: int, count: int, split: str) -> list[Case]:
        found = []
        for record in generate(seed, count):
            case = to_case(record, ACCOUNT_TYPES, split)
            if work_mark(case) not in seen:
                seen.add(work_mark(case))
                found.append(case)
        return found

    chosen_on = fresh(VALIDATION_SEED, validation, "choice")
    lessons = fresh(PRACTICE_SEED, practice, "practice")
    new = [case for case in exam if set(case.slices) & set(NEW_INDUSTRIES)]
    known = [case for case in exam if case not in new]
    exams = folder / "exams"
    for name, sets, unfamiliar in (
        (Exams.VALIDATION, {"choice": tuple(chosen_on)}, ("choice",)),
        (EXAM, {"known_industries": tuple(known), "new_industries": tuple(new)}, None),
    ):
        made = CaseSets(
            written_by="finbalance",
            sets=sets,
            unfamiliar=unfamiliar or tuple(sets),
        )
        exams.mkdir(parents=True, exist_ok=True)
        (exams / f"{name}.json").write_text(made.model_dump_json(), encoding="utf-8")
    lines = "".join(f"{case.model_dump_json()}\n" for case in lessons)
    (folder / "practice.jsonl").write_text(lines, encoding="utf-8")
    groups = {"practice": lessons, "validation": chosen_on, "exam": exam}
    told = {name: _about(cases) for name, cases in groups.items()}
    (folder / "about.json").write_text(json.dumps(told, indent=2))
    return told


def _about(cases: Sequence[Case]) -> dict[str, Any]:
    sizes = sorted(len(str(case.inputs["packet"])) for case in cases)
    return {
        "cases": len(cases),
        "kinds": dict(sorted(Counter(kind for case in cases for kind in case.slices).items())),
        "characters": {"middle": sizes[len(sizes) // 2], "longest": sizes[-1]},
    }


def practice(count: int) -> list[Worked]:
    path = HOME / "practice.jsonl"
    if not path.exists():
        raise FileNotFoundError("run python -m autonode_testbench.finbalance_cases first")
    with path.open(encoding="utf-8") as lines:
        cases = [Case.model_validate_json(line) for _, line in zip(range(count), lines)]  # noqa: B905
    return worked_by_expert(FINBALANCE, cases)


def few(count: int, folder: Path) -> Path:
    """The exams with this many of the shortest cases in each set, to try everything cheaply."""
    for name in (Exams.VALIDATION, EXAM):
        sets = Exams(HOME / "exams").load(name)
        short = {
            of: tuple(sorted(cases, key=lambda case: len(str(case.inputs["packet"])))[:count])
            for of, cases in sets.sets.items()
        }
        folder.mkdir(parents=True, exist_ok=True)
        text = sets.model_copy(update={"sets": short}).model_dump_json()
        (folder / f"{name}.json").write_text(text, encoding="utf-8")
    return folder


def giveaways(cases: Sequence[Case]) -> list[str]:
    """Words that are in many contradictory packets and in hardly any other, or the other way."""
    groups: dict[bool, list[set[str]]] = {True: [], False: []}
    for case in cases:
        # Digits become one sign each, so that the form of a number shows too.
        text = re.sub(r"\d", "9", str(case.inputs["packet"]))
        groups["contradiction" in case.slices].append(set(text.split()))
    counted = {which: Counter(w for one in found for w in one) for which, found in groups.items()}
    found = []
    for word in counted[True].keys() | counted[False].keys():
        bad, good = (counted[which][word] / max(len(groups[which]), 1) for which in (True, False))
        if (bad > 0.05 and bad > 20 * good) or (good > 0.3 and good > 20 * bad):
            found.append(f"{word}: {bad:.0%} of contradictory, {good:.0%} of other packets")
    return sorted(found)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=HOME)
    parser.add_argument("--practice", type=int, default=3000)
    parser.add_argument("--validation", type=int, default=100)
    args = parser.parse_args()
    print(json.dumps(make(args.folder, args.practice, args.validation), indent=2))


if __name__ == "__main__":
    main()
