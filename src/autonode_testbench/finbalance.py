"""Closing the books from a packet of documents: FinBalance, a public benchmark, as a workflow.

FinBalance is by its authors at https://github.com/Devansh1105/finbalance. Its code, from which the
rules, the accounts and the kinds of contradiction below are taken, has the Apache 2.0 licence, and
its data CC BY 4.0. finbalance_cases.py makes the cases. Here the program keeps the ledger: the
model only says which entries to make, and gets back the balance sheet they lead to.
"""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from autonode_core.environments import (
    Action,
    AttemptStatus,
    Case,
    Finish,
    Receipt,
    ToolCall,
    ToolFailure,
    View,
)
from autonode_core.environments.simulator import State
from autonode_core.evaluation import CaseScore
from autonode_core.loop import Worked, Workflow
from autonode_core.workflows import FieldSpec, FieldType, TaskSpec, ToolSpec
from autonode_testbench.family import Family

CONTRADICTIONS = {
    "invoice_total_mismatch": "invoice total does not match its lines",
    "bank_closing_mismatch": "bank statement closing balance does not match its movements",
    "statement_balance_mismatch": "statement closing balance does not match its open lines",
    "payment_allocation_mismatch": "payment advice does not match the invoices it lists",
    "duplicate_reference_conflict": "same reference, but different totals or status",
    "schedule_rollforward_mismatch": "schedule does not roll forward to its ending balance",
    "inventory_rollforward_mismatch": "inventory does not roll forward to its ending balance",
    "transfer_mismatch": "transfer advice and bank evidence differ",
    "reclassification_support_mismatch": "correction memo does not match the original posting",
    "tax_total_mismatch": "subtotal, tax and total do not add up",
    "tax_rate_mismatch": "tax amount does not match the rate and basis shown",
    "input_tax_mismatch": "recoverable input tax does not match the bill",
    "jurisdiction_tax_mismatch": "tax treatment does not match the jurisdiction's documents",
    "tax_exemption_conflict": "exemption certificate conflicts with the tax on the invoice",
    "ssp_allocation_mismatch": "allocation does not match the standalone selling prices",
    "performance_obligation_release_mismatch": "release does not match the recognition schedule",
    "asset_disposal_mismatch": "disposal does not reconcile cost, depreciation, proceeds and gain",
    "deferred_tax_rollforward_mismatch": "deferred tax does not roll forward",
    "lease_schedule_mismatch": "lease schedule does not reconcile",
    "lease_remeasurement_mismatch": "lease change does not match liability and asset",
    "exchange_rate_mismatch": "exchange rate does not give the stated amount",
    "fx_settlement_mismatch": "foreign settlement does not match booked and paid amounts",
    "remeasurement_mismatch": "closing rate does not give the stated amount",
}

RULES = """\
You close the books of a company for one period from a packet of accounting documents.
Work out the journal entries and file them once with file_entries. You get back the balance sheet \
they lead to. If the documents contradict each other, file nothing and use report_contradiction. \
Then say in a few words what you did.

Rules:
- Use only the account names that the packet allows.
- The opening trial balance is where the period starts. Make no entries for it.
- Make entries only for what happened in the period, and for adjustments at its end, that the \
documents support.
- Some documents are only support, copies, cancellations or noise, and lead to no entry.
- One payment may settle several references, and some only in part.
- Transfers between the company's own bank accounts are neither revenue nor expense.
- Corrections and reclassifications may have no other party.
- Keep indirect tax out of revenue, inventory and expense if the document shows it separately. \
US sales tax on purchases belongs to the cost, unless a document says otherwise. India GST is \
CGST and SGST within a state and IGST between states. A valid exemption certificate comes first.
- Bundled contracts follow the standalone selling prices and schedules, not the invoice lines. \
Implementation revenue is released on acceptance, and subscription revenue as its schedule says.
- On a disposal remove the cost and the accumulated depreciation, and record proceeds and gain or \
loss.
- Deferred tax, leases and foreign currency follow the schedules, notices and rates in the packet. \
Never make up a rate.
- Amounts are in the functional currency, to the cent, as plain numbers.
- doc_refs are the identifiers of the documents that the entry rests on, all of them and no others.

Kinds of contradiction:
""" + "\n".join(f"- {code}: {about}" for code, about in CONTRADICTIONS.items())

SPEC = TaskSpec(
    scope_id="demo_customer",
    task_family="finbalance",
    version=1,
    instructions=RULES,
    inputs=(FieldSpec(name="packet", type=FieldType.STRING, description="The documents"),),
    tools=(
        ToolSpec(
            name="file_entries",
            description="Files all entries of the period at once, and closes it",
            parameters=(
                FieldSpec(
                    name="entries",
                    type=FieldType.ARRAY,
                    description=(
                        'The entries, each {"doc_refs": ["D002"], "debit_account": "...",'
                        ' "credit_account": "...", "amount": 12.34}'
                    ),
                ),
            ),
        ),
        ToolSpec(
            name="report_contradiction",
            description="Reports that the documents contradict each other, instead of entries",
            parameters=(
                FieldSpec(
                    name="codes",
                    type=FieldType.ARRAY,
                    description='The kinds of contradiction, such as ["tax_total_mismatch"]',
                ),
            ),
        ),
    ),
    private_fields=(
        FieldSpec(name="books", type=FieldType.OBJECT, description="The entries that are right"),
    ),
    decision_point="when the packet of a period is complete",
    outcome_source="finbalance",
    outcome_due_seconds=86_400,
    success_metric="share of periods with every entry right",
    grader_ref="finbalance.entries.v1",
)

Entry = Mapping[str, Any]
_PARTS = {"doc_refs", "debit_account", "credit_account", "amount"}


def cents(amount: Any) -> int:
    return round(float(amount) * 100)


def in_order(entry: Entry) -> tuple[Any, ...]:
    """The order in which a reader comes to the documents."""
    return tuple(sorted(entry["doc_refs"])), *_posting(entry)


class Books:
    """The ledger. state holds the opening balances, each account's type, and what was filed."""

    revision = "finbalance-books-1"
    interactive = True

    def call(self, state: State, tool: str, arguments: dict[str, Any]) -> Any:
        if state["entries"] or state["contradictions"]:
            raise ToolFailure("this period is closed already")
        if tool == "report_contradiction":
            codes = arguments["codes"]
            if not codes or not all(isinstance(c, str) and c in CONTRADICTIONS for c in codes):
                raise ToolFailure("codes must be from the list of kinds of contradiction")
            state["contradictions"] = sorted(set(codes))
            return "reported"
        entries = arguments["entries"]
        if not entries:
            raise ToolFailure("there are no entries")
        types: Any = state["accounts"]
        read: list[Any] = [self._read(number, one, types) for number, one in enumerate(entries, 1)]
        read.sort(key=in_order)
        state["entries"] = read
        return balance_sheet(state)

    def _read(self, number: int, entry: Any, types: Mapping[str, str]) -> dict[str, Any]:
        if not isinstance(entry, dict) or set(entry) != _PARTS:
            raise ToolFailure(f"entry {number} must have {', '.join(sorted(_PARTS))}")
        refs, amount = entry["doc_refs"], entry["amount"]
        if not isinstance(refs, list) or not all(isinstance(ref, str) for ref in refs):
            raise ToolFailure(f"entry {number}: doc_refs must be a list of identifiers")
        if isinstance(amount, bool) or not isinstance(amount, int | float) or not amount > 0:
            raise ToolFailure(f"entry {number}: amount must be a number above zero")
        if amount > 1e12:
            raise ToolFailure(f"entry {number}: amount is too large")
        for side in ("debit_account", "credit_account"):
            if not isinstance(entry[side], str) or entry[side] not in types:
                raise ToolFailure(f"entry {number}: {entry[side]} is not an allowed account")
        return {**entry, "doc_refs": sorted(set(refs)), "amount": round(float(amount), 2)}


def balance_sheet(state: Mapping[str, Any]) -> dict[str, Any]:
    """Where the opening balances and the entries lead to, by section."""
    types, sums = state["accounts"], Counter[str]()
    for account, amount in state["opening"].items():
        # As the trial balance shows them: each on its usual side.
        sums[account] += cents(amount) * _usual_side(types[account])
    for entry in state["entries"]:
        sums[entry["debit_account"]] += cents(entry["amount"])
        sums[entry["credit_account"]] -= cents(entry["amount"])
    found: dict[str, dict[str, float]] = {"assets": {}, "liabilities": {}, "equity": {}}
    earned = 0
    for account, debit in sums.items():
        kind = types[account]
        if kind in ("revenue", "expense"):
            earned -= debit
        elif debit:
            section = {"liability": "liabilities", "equity": "equity"}.get(kind, "assets")
            found[section][account] = (debit if section == "assets" else -debit) / 100
    if earned:
        kept = found["equity"].get("Retained Earnings", 0.0)
        found["equity"]["Retained Earnings"] = round(kept + earned / 100, 2)
    return found


def _usual_side(kind: str) -> int:
    return 1 if kind in ("asset", "expense") else -1


def _whole(entry: Entry) -> tuple[Any, ...]:
    return *_posting(entry), tuple(sorted(entry["doc_refs"]))


def _posting(entry: Entry) -> tuple[Any, ...]:
    return entry["debit_account"], entry["credit_account"], cents(entry["amount"])


def shared(one: Sequence[Entry], other: Sequence[Entry], by: Callable[[Entry], Any]) -> int:
    """How many entries both have. One that is there twice counts twice only if both have it so."""
    return (Counter(map(by, one)) & Counter(map(by, other))).total()


class EntryGrader:
    """Judges the tests, as the benchmark does: every entry right, with its documents, and no other.
    points are the share of entries that are right. Wrongly filed ones count against them."""

    version = "finbalance.entries.v1"

    def grade(self, receipt: Receipt) -> CaseScore:
        made, right = receipt.final_state, receipt.expected_state
        filed: Any = made["entries"]
        wanted: Any = right["entries"]
        if right["contradictions"]:
            points = float(made["contradictions"] == right["contradictions"])
        else:
            points = shared(filed, wanted, _whole) / max(len(filed), len(wanted))
        return CaseScore(
            case_id=receipt.case_id,
            family=receipt.family,
            slices=receipt.slices,
            success=points == 1,
            points=points,
        )


# What an entry with the right accounts and amount is worth if its documents are not right.
WITHOUT_DOCUMENTS = 0.6
# What noticing a contradiction is worth if its kind is not right.
NOTICED = 0.3


class FiledJudge:
    """Judges practice, from what the model asked for instead of where the books ended."""

    version = "finbalance.filed.v1"

    def grade(self, receipt: Receipt) -> CaseScore:
        done = [step.action for step in receipt.steps if step.result.status == "ok"]
        wanted: Any = receipt.expected_state["entries"]
        codes: Any = receipt.expected_state["contradictions"]
        points, success = 0.0, False
        if done and done[0].tool == "report_contradiction":
            said: Any = done[0].arguments["codes"]
            success = bool(codes) and set(said) == set(codes)
            points = 1.0 if success else NOTICED if codes else 0.0
        elif done and not codes:
            left, total = [dict(one) for one in wanted], 0.0
            filed: Any = done[0].arguments["entries"]
            waiting = []
            for entry in filed:
                alike = [one for one in left if _whole(one) == _whole(_tidy(entry))]
                if alike:
                    left.remove(alike[0])
                    total += 1
                else:
                    waiting.append(entry)
            success = not left and not waiting
            for entry in waiting:
                alike = [one for one in left if _posting(one) == _posting(entry)]
                if alike:
                    left.remove(alike[0])
                    total += WITHOUT_DOCUMENTS
            points = total / max(len(filed), len(wanted))
        return CaseScore(
            case_id=receipt.case_id,
            family=receipt.family,
            slices=receipt.slices,
            success=success and receipt.status is AttemptStatus.FINISHED,
            points=points,
        )


def _tidy(entry: Entry) -> Entry:
    return {**entry, "doc_refs": sorted(set(entry["doc_refs"]))}


# The part of the reward that needs everything to be right.
FOR_ALL = 0.25


def pay(score: CaseScore) -> float | None:
    """Points for every right entry, three quarters of the reward in all. An entry with the wrong \
documents earns 0.6 of its points, and entries that should not be there cost. The last quarter \
only if everything is right. A tenth less after an invalid call"""
    earned = (1 - FOR_ALL) * (score.points or 0) + FOR_ALL * score.success
    return earned * 0.9 if score.invalid else earned


def expert(case: Case) -> Callable[[View], Action]:
    right: Any = case.expected_state

    def act(view: View) -> Action:
        if view.history:
            return Finish(message="Reported." if right["contradictions"] else "Filed.")
        if right["contradictions"]:
            told = {"codes": right["contradictions"]}
            return ToolCall(tool="report_contradiction", arguments=told)
        return ToolCall(tool="file_entries", arguments={"entries": right["entries"]})

    return act


def correction(case: Case) -> str:
    right: Any = case.expected_state
    if right["contradictions"]:
        return f"The documents contradict each other: {', '.join(right['contradictions'])}."
    return f"There are {len(right['entries'])} entries in this period."


def describe(inputs: Mapping[str, Any], before: State, after: State) -> tuple[str, tuple[str, ...]]:
    kind = "contradiction" if after["contradictions"] else "reconcilable"
    return str(inputs["packet"])[:200], (kind,)


def _practice(count: int) -> Sequence[Worked]:
    from autonode_testbench.finbalance_cases import practice

    return practice(count)


FINBALANCE = Family(
    spec=lambda: SPEC,
    simulator=Books,
    grader=EntryGrader,
    reward=FiledJudge,
    expert=expert,
    correction=correction,
    label=lambda case_id: case_id,
    duplicate_on=("packet",),
)
WORKFLOW = Workflow(
    spec=SPEC,
    simulator=Books(),
    grader=EntryGrader(),
    reward=FiledJudge(),
    pay=pay,
    duplicate_on=("packet",),
    describe=describe,
    withhold=lambda inputs, before, steps: before,
    practice=_practice,
    max_steps=4,
    reply_tokens=4096,
    prompt_tokens=16_384,
    timed=8,
)
