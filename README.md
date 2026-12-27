# AutoNode Core

The engine that finds where a model fails on a workflow, trains a specialised open model, and
releases it only when independent evidence supports it.

Built so far: package 01 of the engineering plan, contracts and permissions.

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
| `contracts/` | The nine record types and upgrades from older schemas |
| `workflows/` | `TaskSpec`, which describes a workflow, its tools and its private fields |
| `policy/` | Field permissions, roles, release thresholds and the check on model requests |
| `store/` | An append-only ledger that applies the policy on every read and write |
| `examples/helpdesk/` | A sample workflow. The engine itself contains no workflow logic |

See [docs/contracts.md](docs/contracts.md) for the rules these enforce and their known limits.
