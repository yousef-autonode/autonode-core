# AutoNode Core

The engine that finds where a model fails on a workflow, trains a specialised open model, and
releases it only when independent evidence supports it.

Built so far, from the engineering plan: contracts and permissions (01), the attempt recorder
(first half of 03), the environment runner (04), datasets and splits (05), and evaluation (06).
Nothing here trains a model yet.

## Set up

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Try it

```sh
cd examples/helpdesk
autonode check task-spec task_spec.json
autonode public-view task_spec.json
autonode dry-run valid/*.json --policy access_policy.json --identity capture --spec task_spec.json
```

`dry-run` checks records against a policy without storing anything.

## Layout

| Path | Holds |
| --- | --- |
| `contracts/` | The record types and upgrades from older schemas |
| `workflows/` | `TaskSpec`, which describes a workflow, its tools and its private fields |
| `policy/` | Field permissions, roles, release thresholds and the check on model requests |
| `store/` | An append-only ledger that applies the policy on every read and write |
| `environments/` | Runs an agent on a case with resets, faults and limits, and keeps a receipt |
| `capture/` | Records attempts without holding them up, and rebuilds them for training |
| `data/` | Groups related cases, assigns splits, writes datasets, traces a withdrawn task |
| `evaluation/` | Grades receipts, compares two models on matched cases, applies the thresholds |
| `examples/helpdesk/` | Definitions and sample records for a helpdesk workflow |

The first eight are in `src/autonode_core`, which contains no workflow logic. The simulated
helpdesk used to test them is separate, in `src/autonode_testbench`.

See [docs/contracts.md](docs/contracts.md) and [docs/evidence.md](docs/evidence.md) for the rules
these enforce and their known limits.
